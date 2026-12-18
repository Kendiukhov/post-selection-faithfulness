"""Edge-level counterfactual patching for HuggingFace GPT-2-family models.

This module evaluates *edge circuits* of a ``transformers`` ``GPT2LMHeadModel``
by counterfactual patching, and implements edge attribution patching (EAP),
EAP with integrated gradients (EAP-IG) and differentiable edge-mask learning on
top of that.  It is written from scratch with PyTorch (no TransformerLens) and
does **not** register hooks: the forward pass is recomputed explicitly from the
model's own parameters, so the model object is never modified.

The computational graph
-----------------------
This is the standard graph of ACDC / EAP for a pre-LayerNorm GPT-2.

Source nodes (things that *write* to the residual stream), in topological
order::

    "input", "a0.h0", ..., "a0.h{H-1}", "m0", "a1.h0", ..., "m{L-1}"

* ``"input"`` is the token embedding plus the position embedding.
* ``"a{l}.h{h}"`` is attention head ``h`` of layer ``l``.  Its output is its
  slice of the per-head value-weighted vectors ``z`` (shape ``(B, T, d_head)``)
  multiplied by that head's rows of the attention output projection
  ``attn.c_proj``.  The bias of ``attn.c_proj`` is a constant that is added to
  the stream and belongs to no node.
* ``"m{l}"`` is the MLP of layer ``l`` (its output includes the bias of
  ``mlp.c_proj``; the bias is the same in the clean and in the corrupted run,
  so it cancels in every patched quantity and in every attribution).

Destinations (things that *read* from the stream)::

    "a0.h0.q", "a0.h0.k", "a0.h0.v", "a0.h1.q", ..., "m0", "a1.h0.q", ...,
    "m{L-1}", "logits"

i.e. three inputs (query, key, value) per head, one input per MLP, and
``"logits"`` (the input of the final layer norm).

An edge ``u -> d`` exists iff ``u`` is strictly upstream of ``d``: ``"input"``
feeds everything; a head of layer ``l`` feeds the q/k/v inputs of the heads of
layers ``> l``, the MLPs of layers ``>= l`` and the logits; MLP ``l`` feeds the
heads and MLPs of layers ``> l`` and the logits.  GPT-2 small has 157 sources,
445 destinations and 32,491 edges; GPT-2 medium has 231,877 edges.

Edge patching
-------------
Every prompt comes with a *corrupted* prompt of the same token length.  With a
mask ``m(u, d)`` in ``[0, 1]`` (1 = keep the edge) the residual-stream input
seen by destination ``d`` is

    ``x_d = sum over upstream u of [ m(u, d) * out_u + (1 - m(u, d)) * out_u_corrupt ]``

(plus the constant attention biases of the layers before ``d``), where
``out_u`` is the output of ``u`` in the *current* (patched) forward pass on the
clean prompt and ``out_u_corrupt`` is its output in an ordinary forward pass on
the corrupted prompt.  Each destination applies the layer norm of its block to
*its own* input (``ln_1`` for q/k/v inputs, ``ln_2`` for MLP inputs, ``ln_f``
for the logits), so the three inputs of a head may differ.  With all masks 1
this is the model on the clean prompt; with all masks 0 it is the model on the
corrupted prompt (both are checked in the tests).

Metric
------
The logit difference at the **last** token position,
``LD = logsumexp(logits[correct]) - logsumexp(logits[incorrect])``.  ``KL``
always means ``KL(clean || patched)`` between the next-token distributions at
the last position, in nats.

Data interface
--------------
A *batch* is any object (or dict) with the fields ``tokens`` ``(n, T)`` int64,
``tokens_corrupt`` ``(n, T)`` int64, ``correct`` and ``incorrect`` (lists of
``n`` lists of token ids) and ``template_index`` (int).
``psf.lmtasks.TemplateBatch`` satisfies it; this module imports neither
``psf.lmtasks`` nor ``psf.lm``.

Edge order
----------
``EdgeIndex.edges`` lists the ``(source, destination)`` index pairs in
row-major order of the ``(n_src, n_dst)`` validity matrix: sorted by source
index first, then by destination index.  All flat ``(..., E)`` vectors of this
module (masks, attributions, mask logits) use that order.

Implementation notes
--------------------
* *Centred stream.*  Every reader of the residual stream applies a layer norm
  first, and a layer norm ignores the mean of its input over the hidden
  dimension.  All source outputs are therefore stored with that mean removed
  (the output weights of the heads are centred once, embeddings and MLP outputs
  are centred when computed).  This changes no logit and no attribution (see
  :meth:`EdgePatcher.attribution`), and it lets the 3H per-head inputs of a
  layer be normalised by their root mean square only, with the layer-norm gain
  and bias folded into the q/k/v projections.
* *One contraction per layer.*  The patched run keeps a buffer with
  ``delta_u = out_u - out_u_corrupt`` for all sources computed so far (the
  delta of a head is ``(z - z_corrupt) @ W_O`` because a head output is linear
  in its ``z``).  The inputs of all 3H head destinations of a layer are formed
  by one batched matrix product of the mask block with that buffer,
  ``x_d = resid_corrupt + sum_u m(u, d) * delta_u``, which is the patching rule
  above (``resid_corrupt`` is the corrupted residual stream at the read point).
  The same product yields the part of the MLP input that comes from earlier
  layers; the logits are contracted at the last position only.
* *Several circuits per pass.*  ``R`` circuits are evaluated on ``B`` prompts
  in one pass ("tiling"); the corrupted activations are stored once and
  broadcast.  Per-row masks (one mask per prompt) use the same code with
  ``B`` groups of one prompt.
* *Gradients.*  For gradients with respect to the mask the contraction is a
  custom autograd function that reads the buffer in place and accumulates the
  gradients of the sources in a second buffer (:class:`_Contract`,
  :class:`_Publish`).  Edge attributions (EAP) need the gradient with respect
  to every destination input in an *unpatched* pass; it is obtained from one
  ordinary backward pass, see :meth:`EdgePatcher.attribution`.
* *Memory.*  The buffer has ``rows * T * (n_src + 1) * n_embd`` floats and the
  per-head inputs ``rows * T * (3H + 1) * n_embd`` per layer; the number of
  rows per pass is chosen from ``max_bytes`` / ``max_grad_bytes``.
* The weights are read when the patcher is created; call
  :meth:`EdgePatcher.refresh` if the model's parameters change afterwards.
"""

from __future__ import annotations

import math
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable

__all__ = [
    "HC_TEMPERATURE",
    "HC_LOW",
    "HC_HIGH",
    "EdgeIndex",
    "EdgePatcher",
    "hard_concrete_gate",
    "mask_from_logits",
    "evaluate_circuits",
    "attribution_scores",
    "top_k_masks",
    "nodes_to_edge_mask",
    "faithfulness_summary",
]

# hard-concrete distribution of Louizos, Welling and Kingma (2018)
HC_TEMPERATURE = 2.0 / 3.0  #: temperature beta
HC_LOW = -0.1  #: lower stretch limit gamma
HC_HIGH = 1.1  #: upper stretch limit zeta


# ---------------------------------------------------------------------------
# edge indexing
# ---------------------------------------------------------------------------


class EdgeIndex:
    """Sources, destinations and edges of a GPT-2-family model.

    Parameters
    ----------
    config
        ``model.config`` (anything with ``n_layer``, ``n_head`` and ``n_embd``).

    Attributes
    ----------
    L, H, n_embd, d_head
        Number of layers, heads per layer, hidden size and head dimension.
    sources, n_src
        Names of the source nodes in topological order (``"input"``,
        ``"a0.h0"``, ..., ``"m0"``, ``"a1.h0"``, ...) and their number,
        ``1 + L * (H + 1)``.
    dests, n_dst
        Names of the destinations (``"a0.h0.q"``, ``"a0.h0.k"``,
        ``"a0.h0.v"``, ..., ``"m0"``, ..., ``"logits"``) and their number,
        ``L * (3 * H + 1) + 1``.
    n_up
        int64 array ``(n_dst,)``: the number of sources upstream of each
        destination.  The sources are topologically ordered and the upstream
        set of a destination is a *prefix* of that order, so source ``u`` feeds
        destination ``d`` iff ``u < n_up[d]``.
    valid
        bool array ``(n_src, n_dst)``, true where the edge exists.
    E
        Number of edges (32,491 for GPT-2 small).
    edges
        int64 array ``(E, 2)`` of ``(source index, destination index)`` pairs
        in **row-major order of** ``valid``: sorted by source, then by
        destination.  This is the order of every flat ``(..., E)`` vector.
    edge_id
        int64 array ``(n_src, n_dst)``: the flat index of each edge, ``-1``
        where there is none.
    dest_node
        int64 array ``(n_dst,)``: the source index of the node a destination
        belongs to (the head of a q/k/v input, the MLP of an MLP input), ``-1``
        for ``"logits"``.
    groups
        The destinations grouped as the forward pass reads them: a list of
        tuples ``(kind, layer, first destination, number of destinations,
        number of upstream sources)`` with ``kind`` in ``("attn", "mlp",
        "logits")``.
    """

    def __init__(self, config):
        self.L = int(config.n_layer)
        self.H = int(config.n_head)
        self.n_embd = int(config.n_embd)
        if self.n_embd % self.H:
            raise ValueError("n_embd is not a multiple of n_head")
        self.d_head = self.n_embd // self.H
        L, H = self.L, self.H

        self.sources: List[str] = ["input"]
        for l in range(L):
            self.sources += [f"a{l}.h{h}" for h in range(H)]
            self.sources.append(f"m{l}")
        self.dests: List[str] = []
        for l in range(L):
            for h in range(H):
                self.dests += [f"a{l}.h{h}.{c}" for c in "qkv"]
            self.dests.append(f"m{l}")
        self.dests.append("logits")
        self.n_src = len(self.sources)
        self.n_dst = len(self.dests)
        self._src_lookup = {name: i for i, name in enumerate(self.sources)}
        self._dst_lookup = {name: i for i, name in enumerate(self.dests)}

        n_up = np.empty(self.n_dst, dtype=np.int64)
        dest_node = np.full(self.n_dst, -1, dtype=np.int64)
        self.groups: List[Tuple[str, int, int, int, int]] = []
        for l in range(L):
            d0 = l * (3 * H + 1)
            first = 1 + l * (H + 1)  # sources before the heads of layer l
            n_up[d0 : d0 + 3 * H] = first
            dest_node[d0 : d0 + 3 * H] = first + np.repeat(np.arange(H), 3)
            n_up[d0 + 3 * H] = first + H
            dest_node[d0 + 3 * H] = first + H
            self.groups.append(("attn", l, d0, 3 * H, first))
            self.groups.append(("mlp", l, d0 + 3 * H, 1, first + H))
        n_up[-1] = self.n_src
        self.groups.append(("logits", L, self.n_dst - 1, 1, self.n_src))
        self.n_up = n_up
        self.dest_node = dest_node

        self.valid = np.arange(self.n_src)[:, None] < n_up[None, :]
        self.edges = np.argwhere(self.valid).astype(np.int64)  # row-major order
        self.E = int(self.edges.shape[0])
        self.edge_id = np.full((self.n_src, self.n_dst), -1, dtype=np.int64)
        self.edge_id[self.valid] = np.arange(self.E)

    def __repr__(self) -> str:
        return (
            f"EdgeIndex(L={self.L}, H={self.H}, n_src={self.n_src}, n_dst={self.n_dst}, "
            f"E={self.E})"
        )

    def __len__(self) -> int:
        return self.E

    # -- lookups -----------------------------------------------------------------

    def source(self, key) -> int:
        """Index of a source given its name (``"a5.h9"``) or index."""
        if isinstance(key, str):
            try:
                return self._src_lookup[key]
            except KeyError:
                raise KeyError(f"unknown source node {key!r}") from None
        i = int(key)
        if not 0 <= i < self.n_src:
            raise IndexError(f"source index {i} out of range [0, {self.n_src})")
        return i

    def dest(self, key) -> int:
        """Index of a destination given its name (``"a9.h9.q"``) or index."""
        if isinstance(key, str):
            try:
                return self._dst_lookup[key]
            except KeyError:
                raise KeyError(f"unknown destination {key!r}") from None
        i = int(key)
        if not 0 <= i < self.n_dst:
            raise IndexError(f"destination index {i} out of range [0, {self.n_dst})")
        return i

    def head_source(self, l: int, h: int) -> int:
        """Source index of head ``h`` of layer ``l``."""
        return self.source(f"a{int(l)}.h{int(h)}")

    def mlp_source(self, l: int) -> int:
        """Source index of the MLP of layer ``l``."""
        return self.source(f"m{int(l)}")

    def edge(self, src, dst) -> int:
        """Flat index of the edge ``src -> dst`` (names or indices)."""
        u, d = self.source(src), self.dest(dst)
        e = int(self.edge_id[u, d])
        if e < 0:
            raise KeyError(f"there is no edge {self.sources[u]}->{self.dests[d]}")
        return e

    def names(self) -> List[str]:
        """The ``E`` edge names, e.g. ``"a5.h9->a9.h9.q"``, in flat order."""
        return [f"{self.sources[u]}->{self.dests[d]}" for u, d in self.edges]

    # -- masks -------------------------------------------------------------------

    def full(self) -> np.ndarray:
        """The full circuit: a bool vector ``(E,)`` of ones."""
        return np.ones(self.E, dtype=bool)

    def empty(self) -> np.ndarray:
        """The empty circuit: a bool vector ``(E,)`` of zeros."""
        return np.zeros(self.E, dtype=bool)

    def to_dense(self, flat):
        """Flat ``(..., E)`` -> dense ``(..., n_src, n_dst)``.

        Works for numpy arrays and torch tensors (dtype and device are kept);
        entries without an edge are zero (``False``)."""
        if flat.shape[-1] != self.E:
            raise ValueError(f"last axis has length {flat.shape[-1]}, expected {self.E}")
        lead = tuple(flat.shape[:-1])
        if isinstance(flat, torch.Tensor):
            out = flat.new_zeros(lead + (self.n_src * self.n_dst,))
            pos = torch.from_numpy(np.flatnonzero(self.valid.reshape(-1))).to(flat.device)
            out[..., pos] = flat
            return out.reshape(lead + (self.n_src, self.n_dst))
        flat = np.asarray(flat)
        out = np.zeros(lead + (self.n_src, self.n_dst), dtype=flat.dtype)
        out[..., self.valid] = flat
        return out

    def to_flat(self, dense):
        """Dense ``(..., n_src, n_dst)`` -> flat ``(..., E)`` (the entries at
        existing edges, in flat order).  Inverse of :meth:`to_dense`."""
        if tuple(dense.shape[-2:]) != (self.n_src, self.n_dst):
            raise ValueError(
                f"last two axes have shape {tuple(dense.shape[-2:])}, expected "
                f"({self.n_src}, {self.n_dst})"
            )
        lead = tuple(dense.shape[:-2])
        if isinstance(dense, torch.Tensor):
            pos = torch.from_numpy(np.flatnonzero(self.valid.reshape(-1))).to(dense.device)
            return dense.reshape(lead + (self.n_src * self.n_dst,))[..., pos]
        return np.asarray(dense)[..., self.valid]


# ---------------------------------------------------------------------------
# batches and answer sets
# ---------------------------------------------------------------------------


def _field(batch: Any, name: str):
    if isinstance(batch, dict):
        return batch[name]
    return getattr(batch, name)


def _token_array(x) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu().numpy()
    x = np.asarray(x)
    if x.ndim != 2:
        raise ValueError(f"token array must be 2-D (n, T), got shape {x.shape}")
    if x.dtype.kind not in "iu":
        raise ValueError(f"token array must be integer, got dtype {x.dtype}")
    return np.ascontiguousarray(x, dtype=np.int64)


class _Rows:
    """The fields of the data interface, validated; supports row selection."""

    __slots__ = ("tokens", "tokens_corrupt", "correct", "incorrect", "template_index")

    def __init__(self, tokens, tokens_corrupt, correct, incorrect, template_index=-1):
        self.tokens = tokens
        self.tokens_corrupt = tokens_corrupt
        self.correct = correct
        self.incorrect = incorrect
        self.template_index = template_index

    @property
    def n(self) -> int:
        return int(self.tokens.shape[0])

    @property
    def T(self) -> int:
        return int(self.tokens.shape[1])

    def take(self, idx) -> "_Rows":
        """Rows ``idx`` (a slice or an integer array)."""
        if isinstance(idx, slice):
            cor, inc = self.correct[idx], self.incorrect[idx]
        else:
            idx = np.asarray(idx)
            cor = [self.correct[int(i)] for i in idx]
            inc = [self.incorrect[int(i)] for i in idx]
        return _Rows(self.tokens[idx], self.tokens_corrupt[idx], cor, inc, self.template_index)


def _as_rows(batch: Any) -> _Rows:
    if isinstance(batch, _Rows):
        return batch
    tokens = _token_array(_field(batch, "tokens"))
    tokens_corrupt = _token_array(_field(batch, "tokens_corrupt"))
    if tokens.shape != tokens_corrupt.shape:
        raise ValueError(
            f"tokens {tokens.shape} and tokens_corrupt {tokens_corrupt.shape} must have the "
            "same shape (a corrupted prompt has the token length of its clean prompt)"
        )
    correct = [list(map(int, c)) for c in _field(batch, "correct")]
    incorrect = [list(map(int, c)) for c in _field(batch, "incorrect")]
    n = tokens.shape[0]
    if len(correct) != n or len(incorrect) != n:
        raise ValueError(
            f"{n} prompts but {len(correct)} correct and {len(incorrect)} incorrect answer sets"
        )
    if any(len(c) == 0 for c in correct) or any(len(c) == 0 for c in incorrect):
        raise ValueError("every answer set must be non-empty")
    if isinstance(batch, dict):
        tid = batch.get("template_index", -1)
    else:
        tid = getattr(batch, "template_index", -1)
    return _Rows(tokens, tokens_corrupt, correct, incorrect, int(tid))


def _as_batch_list(batches: Any) -> List[_Rows]:
    """A single batch or a sequence of batches -> list of validated batches."""
    if isinstance(batches, _Rows) or hasattr(batches, "tokens") or (
        isinstance(batches, dict) and "tokens" in batches
    ):
        batches = [batches]
    return [_as_rows(b) for b in batches]


def _pad_ids(sets: Sequence[Sequence[int]]) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Token-id lists -> ``(ids (n, C), pad (n, C) or None)``; ``pad`` is true
    at padding entries and ``None`` if no list needed padding."""
    n = len(sets)
    width = max((len(s) for s in sets), default=0)
    if width == 0 or any(len(s) == 0 for s in sets):
        raise ValueError("every answer set must be non-empty")
    ids = np.zeros((n, width), dtype=np.int64)
    pad = np.ones((n, width), dtype=bool)
    for i, s in enumerate(sets):
        ids[i, : len(s)] = np.asarray(s, dtype=np.int64)
        pad[i, : len(s)] = False
    return ids, (pad if pad.any() else None)


class _AnswerSets:
    """Padded correct / incorrect token-id sets of a batch, on a device."""

    def __init__(self, correct, incorrect, device):
        ci, cp = _pad_ids(correct)
        ii, ip = _pad_ids(incorrect)
        self.n = ci.shape[0]
        if ii.shape[0] != self.n:
            raise ValueError("correct and incorrect must have one entry per prompt")
        self.ci = torch.from_numpy(ci).to(device)
        self.cp = None if cp is None else torch.from_numpy(cp).to(device)
        self.ii = torch.from_numpy(ii).to(device)
        self.ip = None if ip is None else torch.from_numpy(ip).to(device)

    @staticmethod
    def _lse(logits, ids, pad):
        g = torch.gather(logits, -1, ids.expand(logits.shape[:-1] + (ids.shape[-1],)))
        if ids.shape[-1] == 1:
            return g[..., 0]
        if pad is not None:
            g = g.masked_fill(pad, float("-inf"))
        return torch.logsumexp(g, dim=-1)

    def logit_diff(self, logits: torch.Tensor) -> torch.Tensor:
        """``logits`` ``(..., n, V)`` -> LD ``(..., n)``."""
        if logits.shape[-2] != self.n:
            raise ValueError(f"logits have {logits.shape[-2]} rows, expected {self.n}")
        return self._lse(logits, self.ci, self.cp) - self._lse(logits, self.ii, self.ip)


def _bool_masks(masks, E: int) -> np.ndarray:
    """Validate circuits: ``(K, E)`` (or ``(E,)``) -> boolean ``(K, E)``."""
    if isinstance(masks, torch.Tensor):
        masks = masks.detach().cpu().numpy()
    masks = np.asarray(masks)
    if masks.ndim == 1:
        masks = masks[None, :]
    if masks.ndim != 2 or masks.shape[1] != E:
        raise ValueError(f"masks must have shape (K, {E}), got {masks.shape}")
    if masks.dtype != np.bool_:
        if not np.isin(masks, (0, 1)).all():
            raise ValueError("circuit masks must be boolean (or contain only 0 and 1)")
        masks = masks.astype(bool)
    return masks


def _chunks(n: int, size: int) -> List[slice]:
    """Split ``range(n)`` into ``ceil(n / size)`` consecutive slices of nearly
    equal length (so that no pass is much larger than the others)."""
    k = max(1, -(-int(n) // max(1, int(size))))
    bounds = [(i * int(n)) // k for i in range(k + 1)]
    return [slice(a, b) for a, b in zip(bounds[:-1], bounds[1:]) if b > a]


def _minibatches(sizes: Sequence[int], batch_size: int, rng: np.random.Generator) -> list:
    """One epoch of mini-batches ``(batch index, row indices)`` in random order.
    Batch ``b`` with ``n`` rows is split into ``ceil(n / batch_size)`` nearly
    equal random parts."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    items = []
    for bi, n in enumerate(sizes):
        if n == 0:
            continue
        perm = rng.permutation(n)
        for part in np.array_split(perm, int(math.ceil(n / batch_size))):
            items.append((bi, np.sort(part)))
    order = rng.permutation(len(items))
    return [items[i] for i in order]


# ---------------------------------------------------------------------------
# hard-concrete gates
# ---------------------------------------------------------------------------


def hard_concrete_gate(logits) -> np.ndarray:
    """Deterministic test-time gate of the hard-concrete distribution,

        ``clip(sigmoid(logit) * (HC_HIGH - HC_LOW) + HC_LOW, 0, 1)``,

    as a float64 array of the shape of ``logits``."""
    x = np.asarray(logits, dtype=np.float64)
    half = 0.5 * np.tanh(0.5 * x)  # sigmoid(x) - 1/2, exact sign and exact zero
    gate = 0.5 + (HC_HIGH - HC_LOW) * half + 0.5 * (HC_HIGH + HC_LOW - 1.0)
    return np.clip(gate, 0.0, 1.0)


def mask_from_logits(logits) -> np.ndarray:
    """The circuit encoded by learned mask logits: edge ``e`` is kept iff its
    deterministic test-time gate (:func:`hard_concrete_gate`) exceeds 0.5.
    With the symmetric stretch limits used here this is ``logit > 0``.

    Returns a boolean array of the shape of ``logits`` (``(E,)``)."""
    return hard_concrete_gate(logits) > 0.5


# ---------------------------------------------------------------------------
# the mask contraction with gradients
# ---------------------------------------------------------------------------


class _Buffers:
    """The source buffer of one patched pass and, when gradients are tracked,
    the buffer in which the gradients with respect to the sources accumulate.

    ``buf`` ``(G, 1 + n_src, X)``: slot 0 holds the corrupted residual stream
    of the current read point, slot ``1 + u`` holds ``delta_u = out_u -
    out_u_corrupt``.  ``gbuf`` ``(G, n_src, X)`` or ``None``.
    """

    __slots__ = ("buf", "gbuf")

    def __init__(self, buf, gbuf=None):
        self.buf = buf
        self.gbuf = gbuf


class _Contract(torch.autograd.Function):
    """``Y = M @ buf[:, :1 + n]``, differentiable in ``M`` and in the sources.

    ``M`` is ``(G, n_d, 1 + n)``; its first column (the weights of slot 0) is
    treated as a constant.  The sources are read from the buffer of ``state``
    (a plain tensor outside the autograd graph), which keeps a single copy of
    the source activations for the whole pass; concatenating them per read
    would keep one copy per read.

    The gradient with respect to the sources is not returned to autograd read
    by read (that would be one addition per read and source block, on strided
    slices).  It is accumulated in ``state.gbuf``, and each source block
    collects its total from there through its :class:`_Publish` node.  The
    ``tickets`` (the outputs of those nodes) are passed in only to tell
    autograd that this read depends on the blocks, so that a block's node
    runs after every read that used the block.

    The buffer must not be overwritten in slots ``1 .. n`` between the forward
    and the backward call; slot 0 may be (the backward pass does not read
    it).  The patched forward pass allocates fresh buffers per call and only
    ever writes slots it has not read yet, so this holds by construction.
    """

    @staticmethod
    def forward(ctx, M, state, *tickets):
        n = M.shape[2] - 1
        ctx.state = state
        ctx.n_tickets = len(tickets)
        ctx.save_for_backward(M)
        return torch.bmm(M, state.buf[:, : 1 + n])

    @staticmethod
    @once_differentiable
    def backward(ctx, gY):
        (M,) = ctx.saved_tensors
        st = ctx.state
        n = M.shape[2] - 1
        gM = None
        if ctx.needs_input_grad[0]:
            # (gY @ S^T) computed as (S @ gY^T)^T so that the large factor S is
            # used as stored; no gradient for the slot-0 column
            g = torch.bmm(st.buf[:, 1 : 1 + n], gY.transpose(1, 2)).transpose(1, 2)
            gM = torch.cat([g.new_zeros(g.shape[0], g.shape[1], 1), g], dim=2)
        if ctx.n_tickets:
            st.gbuf[:, :n].add_(torch.bmm(M[:, :, 1:].transpose(1, 2), gY))
        return (gM, None) + (gY.new_zeros(()),) * ctx.n_tickets


class _Publish(torch.autograd.Function):
    """The autograd node of a block of ``n_c`` sources ``(G, n_c, ...)``, the
    sources ``a .. a + n_c`` (slots ``1 + a ..`` of ``buf``, rows ``a ..`` of
    ``gbuf``).  Forward returns a zero-dim "ticket" for :class:`_Contract`;
    backward returns the gradient that the reads accumulated for this block
    and clears it (so that a second backward pass starts from zero)."""

    @staticmethod
    def forward(ctx, block, state, a):
        ctx.state = state
        ctx.a = int(a)
        ctx.shape = tuple(block.shape)
        return block.new_zeros(())

    @staticmethod
    @once_differentiable
    def backward(ctx, g_ticket):
        part = ctx.state.gbuf[:, ctx.a : ctx.a + ctx.shape[1]]
        g = part.reshape(ctx.shape).clone()
        part.zero_()
        return g, None, None


class _Cache:
    """Corrupted-run activations of the current batch of ``B`` prompts.

    ``emb`` ``(B, T, e)`` the (centred) output of ``"input"``; ``z[l]`` ``(H,
    B, T, d_head)`` the per-head value-weighted vectors of layer ``l`` (a head
    output is linear in them); ``mlp[l]`` ``(B, T, e)`` the centred MLP
    outputs; ``pre[l]`` / ``mid[l]`` ``(B, T, e)`` the corrupted residual
    stream read by the heads / by the MLP of layer ``l``; ``final`` ``(B, T,
    e)`` the stream read by ``ln_f``.
    """

    __slots__ = ("emb", "z", "mlp", "pre", "mid", "final", "B", "T")

    def __init__(self, emb, z, mlp, pre, mid, final):
        self.emb = emb
        self.z = z
        self.mlp = mlp
        self.pre = pre
        self.mid = mid
        self.final = final
        self.B = int(emb.shape[0])
        self.T = int(emb.shape[1])

    def take(self, sl: slice) -> "_Cache":
        """The cache of the rows ``sl``."""
        return _Cache(
            self.emb[sl],
            [x[:, sl] for x in self.z],
            [x[sl] for x in self.mlp],
            [x[sl] for x in self.pre],
            [x[sl] for x in self.mid],
            self.final[sl],
        )


def _prompt_groups(B: int, R: int, target: int = 4) -> int:
    """Number of groups (a divisor of ``B``) into which the ``B`` prompts of a
    pass are split so that the mask contraction has at least ``target``
    batches (``R`` masks times the number of prompt groups).  A batched matrix
    product with a single very wide matrix is several times slower per flop on
    Apple GPUs than the same product split into a few batches."""
    if R >= target or B <= 1:
        return 1
    need = -(-target // R)
    for g in range(need, B + 1):
        if B % g == 0:
            return g
    return B


# ---------------------------------------------------------------------------
# the patcher
# ---------------------------------------------------------------------------


class EdgePatcher:
    """Edge-level counterfactual patching on a ``GPT2LMHeadModel``.

    See the module docstring for the graph, the patching rule and the metric.

    Parameters
    ----------
    model
        A ``GPT2LMHeadModel`` in eval mode.  All sizes are read from
        ``model.config`` and from the weights.  The model is never modified
        and no hooks are registered: the patcher computes with (detached views
        or centred copies of) the model's parameters.
    max_bytes
        Memory budget of a gradient-free patched pass (default 3.0e9).  The
        number of (row, token) positions per pass is ``max_bytes`` divided by
        the estimated bytes per position, see :attr:`forward_positions`.
    max_grad_bytes
        The same for passes that keep the autograd graph (attribution and mask
        learning), default 2.5e9.  Both budgets are estimates of the live
        tensors of a pass; the memory held by the accelerator's allocator is
        larger (measured peaks of the MPS driver allocation for GPT-2 small,
        including the model, at the default budgets: about 3.8 GB for patched
        passes, 4.2 GB for attribution and 3.5 GB for mask learning).

    Attributes
    ----------
    index
        The :class:`EdgeIndex` of the model.
    forward_positions, grad_positions, learn_positions, reference_positions
        Maximal number of (row, token) positions per gradient-free pass, per
        attribution pass, per mask-learning pass and per reference-attribution
        pass.  They may be overwritten.

    Use :meth:`close` (or a ``with`` block) to drop cached activations and the
    derived weights when done.
    """

    def __init__(self, model, *, max_bytes: float = 3.0e9, max_grad_bytes: float = 2.5e9):
        if model.training:
            raise ValueError("the model must be in eval mode (model.eval())")
        cfg = model.config
        if getattr(cfg, "add_cross_attention", False):
            raise NotImplementedError("models with cross-attention are not supported")
        self.model = model
        self.index = EdgeIndex(cfg)
        I = self.index
        tr = model.transformer
        self._blocks = list(tr.h)
        if len(self._blocks) != I.L:
            raise ValueError("config.n_layer does not match the number of blocks")
        w = tr.wte.weight
        self.device = w.device
        self.dtype = w.dtype
        self.vocab = int(model.lm_head.weight.shape[0])
        self.n_positions = int(tr.wpe.weight.shape[0])
        self.d_mlp = int(self._blocks[0].mlp.c_fc.weight.shape[1])
        self._act_name = str(getattr(cfg, "activation_function", "gelu_new"))
        self._closed = False
        self._cache: Optional[_Cache] = None
        self._last_shape: Optional[tuple] = None
        try:  # fused attention kernel with an explicit scale (torch >= 2.1)
            t = torch.zeros(1, 1, 2, 2, device=self.device, dtype=self.dtype)
            F.scaled_dot_product_attention(t, t, t, is_causal=True, scale=1.0)
            self._sdpa = True
        except (AttributeError, TypeError, RuntimeError):  # pragma: no cover
            self._sdpa = False

        e, H = I.n_embd, I.H
        item = torch.empty((), dtype=self.dtype).element_size()
        # bytes per (row, token) position: the source buffer, about three
        # tensors of the size of the per-head inputs, and the MLP hidden state
        per_pos = item * e * (I.n_src + 1 + 3 * 3 * H + 8) + item * 4 * self.d_mlp
        self.forward_positions = max(1, int(max_bytes // per_pos))
        # attribution keeps the graph of an ordinary pass (about four hidden
        # MLP states and a dozen residual-stream-sized tensors per layer), two
        # copies of the source differences, and a few tensors of the size of
        # the per-head inputs of one layer
        per_pos_grad = (
            item * e * (12 * I.L + 2 * I.n_src + 4 * 3 * H) + item * 4 * self.d_mlp * I.L
        )
        self.grad_positions = max(1, int(max_grad_bytes // per_pos_grad))
        # the reference attribution keeps the per-head inputs of every layer
        # and their gradients as well
        per_pos_ref = (
            item * e * (3 * I.L * (3 * H + 1) + 3 * I.n_src) + item * 4 * self.d_mlp * I.L
        )
        self.reference_positions = max(1, int(max_grad_bytes // per_pos_ref))
        # mask learning keeps the source buffer, its gradient, and the per-head
        # inputs of every layer
        per_pos_learn = (
            item * e * (4 * I.n_src + 3 * I.L * (3 * H + 1)) + item * 4 * self.d_mlp * I.L
        )
        self.learn_positions = max(1, int(max_grad_bytes // per_pos_learn))
        self.clean_rows = max(1, 64_000_000 // self.vocab)
        self._by_group_bytes = 1 << 23  # see _forward_masked

        gather = I.edge_id.reshape(-1).copy()
        gather[gather < 0] = I.E  # the padding slot (a zero) of the flat mask
        self._dense_gather = torch.from_numpy(gather).to(self.device)
        read_order = np.concatenate(
            [I.edge_id[:n_up, d0 : d0 + n_d].reshape(-1) for _, _, d0, n_d, n_up in I.groups]
        )
        if not np.array_equal(np.sort(read_order), np.arange(I.E)):
            raise AssertionError("the read groups do not cover every edge exactly once")
        self._read_perm = torch.from_numpy(np.argsort(read_order, kind="stable")).to(self.device)
        self.refresh()

    # -- life cycle --------------------------------------------------------------

    def refresh(self) -> None:
        """(Re-)read the model's weights.  Call this if the parameters of the
        model were changed after the patcher was created."""
        if self._closed:
            raise RuntimeError("this EdgePatcher has been closed")
        I = self.index
        H, e, f = I.H, I.n_embd, I.d_head
        tr = self.model.transformer
        cfg = self.model.config
        with torch.no_grad():
            self._wte = tr.wte.weight.detach()
            self._wpe = tr.wpe.weight.detach()
            self._Wqkv, self._cqkv, self._cfull, self._Wo, self._bo = [], [], [], [], []
            self._scale, self._eps1 = [], []
            for l, blk in enumerate(self._blocks):
                ca_w = blk.attn.c_attn.weight.detach()  # Conv1D: (n_in, n_out) = (e, 3e)
                ca_b = blk.attn.c_attn.bias.detach()
                cp_w = blk.attn.c_proj.weight.detach()  # (e, e); rows are split into heads
                cp_b = blk.attn.c_proj.bias.detach()
                if tuple(ca_w.shape) != (e, 3 * e) or tuple(cp_w.shape) != (e, e):
                    raise ValueError(f"unexpected attention weight shapes in block {l}")
                g = blk.ln_1.weight.detach()
                b = blk.ln_1.bias.detach()
                # column j*e + h*f + i of c_attn is coordinate i of input j
                # (0 = query, 1 = key, 2 = value) of head h; destination 3h + j
                # (one more, all-zero, block is appended: the patched pass
                # contracts the MLP row together with the 3H head rows)
                W = (g[:, None] * ca_w).view(e, 3, H, f).permute(2, 1, 0, 3)
                Wp = ca_w.new_zeros(3 * H + 1, e, f)
                Wp[: 3 * H] = W.reshape(3 * H, e, f)
                self._Wqkv.append(Wp)
                c = b @ ca_w + ca_b  # (3e,): what ln_1's bias and c_attn's bias add
                self._cfull.append(c)
                c = c.view(3, H, f).permute(1, 0, 2).reshape(3 * H, 1, f)
                self._cqkv.append(c.contiguous())
                # head h reads rows h*f .. (h+1)*f of c_proj; centred writers
                Wo = cp_w.view(H, f, e)
                self._Wo.append((Wo - Wo.mean(dim=-1, keepdim=True)).contiguous())
                self._bo.append(cp_b - cp_b.mean())
                s = 1.0
                if getattr(cfg, "scale_attn_weights", True):
                    s /= math.sqrt(f)
                if getattr(cfg, "scale_attn_by_inverse_layer_idx", False):
                    s /= float(l + 1)
                self._scale.append(s)
                eps = torch.tensor(float(blk.ln_1.eps), device=self.device, dtype=self.dtype)
                self._eps1.append(eps)
            self._causal = torch.ones(
                self.n_positions, self.n_positions, dtype=torch.bool, device=self.device
            ).tril_()

    def close(self) -> None:
        """Drop the cached activations and the derived weights.  Idempotent.
        The model itself was never modified, so there is nothing to undo."""
        self.clear_cache()
        self._Wqkv = self._cqkv = self._cfull = self._Wo = self._bo = self._eps1 = None
        self._closed = True
        self._release()

    def __enter__(self) -> "EdgePatcher":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __repr__(self) -> str:
        state = "closed" if self._closed else "open"
        return f"EdgePatcher({self.index!r}, device={self.device}, {state})"

    def clear_cache(self) -> None:
        """Drop the corrupted activations stored by :meth:`cache_corrupt`."""
        self._cache = None

    def _release(self) -> None:
        """Return unused accelerator memory to the system."""
        if self.device.type == "mps":
            torch.mps.empty_cache()
        elif self.device.type == "cuda":  # pragma: no cover
            torch.cuda.empty_cache()

    def _pass_shape(self, shape: tuple) -> None:
        """Called at the start of a pass with a key for the shapes of its large
        buffers.  When the key changes, the buffers of the previous passes
        cannot be reused; the allocator's free pool is returned first, so that
        buffers of several shapes do not pile up."""
        if self._last_shape is not None and self._last_shape != shape:
            self._release()
        self._last_shape = shape

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("this EdgePatcher has been closed")
        if self.model.training:
            raise RuntimeError("the model was switched to training mode; call model.eval()")

    # -- building blocks of the forward pass ---------------------------------------

    def _tokens(self, tokens) -> torch.Tensor:
        if isinstance(tokens, torch.Tensor):
            t = tokens.to(device=self.device, dtype=torch.long)
        else:
            t = torch.from_numpy(_token_array(tokens)).to(self.device)
        if t.dim() != 2:
            raise ValueError(f"tokens must be (B, T), got shape {tuple(t.shape)}")
        if t.shape[1] > self.n_positions:
            raise ValueError(
                f"prompts of {t.shape[1]} tokens exceed n_positions={self.n_positions}"
            )
        return t

    def _embed(self, tok: torch.Tensor) -> torch.Tensor:
        """Centred output of the ``"input"`` node, ``(B, T, e)``."""
        x = self._wte[tok] + self._wpe[: tok.shape[1]]
        return x - x.mean(dim=-1, keepdim=True)

    def _inv_rms(self, X: torch.Tensor, l: int) -> torch.Tensor:
        """``1 / sqrt(mean(X^2) + eps)`` over the last dimension (kept), with
        the ``eps`` of ``ln_1`` of layer ``l``."""
        nrm = torch.linalg.vector_norm(X, dim=-1, keepdim=True)
        return torch.rsqrt(torch.addcmul(self._eps1[l], nrm, nrm, value=1.0 / X.shape[-1]))

    def _project(self, Y: torch.Tensor, l: int, track: bool) -> torch.Tensor:
        """Layer norm ``ln_1`` and q/k/v projection of per-destination inputs.

        ``Y`` ``(G, n, N, e)`` with ``n >= 3H``: row ``3h + j`` is the
        (centred) residual-stream input of destination ``3h + j``; further
        rows are ignored.  Returns ``(G, 3H, N, d_head)``.  Because the inputs
        are centred, ``ln_1(x) @ W + b = (x @ (g * W)) / rms(x) + (b_ln @ W +
        b)``.
        """
        W, c = self._Wqkv[l], self._cqkv[l]  # (3H + 1, e, f) zero-padded, (3H, 1, f)
        nd = c.shape[0]
        G, n, N, e = Y.shape
        if G == 1:
            Xd = Y[0, :nd]
            return torch.addcmul(c, torch.bmm(Xd, W[:nd]), self._inv_rms(Xd, l)).unsqueeze(0)
        if not track and N > W.shape[2] and n <= nd + 1:
            # broadcasting copies the weights once per group, which is cheaper
            # than transposing Y when a group has many positions
            if n == nd:
                return torch.addcmul(c, torch.matmul(Y, W[:nd]), self._inv_rms(Y, l))
            return torch.addcmul(c, torch.matmul(Y, W)[:, :nd], self._inv_rms(Y, l)[:, :nd])
        Xd = Y[:, :nd].transpose(0, 1).reshape(nd, G * N, e)
        q = torch.addcmul(c, torch.bmm(Xd, W[:nd]), self._inv_rms(Xd, l))
        return q.view(nd, G, N, W.shape[2]).transpose(0, 1)

    def _attend(self, l: int, qkv: torch.Tensor, P: int, T: int) -> torch.Tensor:
        """Causal attention of layer ``l``: ``qkv`` ``(G, 3H, P * T, d_head)``
        (destination ``3h + j``; rows are ``P`` prompts of ``T`` tokens) ->
        the per-head value-weighted vectors ``z`` ``(G, H, P, T, d_head)``."""
        I = self.index
        H, f = I.H, I.d_head
        G = qkv.shape[0]
        x = qkv.reshape(G, H, 3, P, T, f)
        if not x.is_contiguous():
            # (the fused attention kernel of the MPS backend needs slices of a
            # tensor that is contiguous in this dimension order)
            x = x.contiguous()
        q, k, v = x[:, :, 0], x[:, :, 1], x[:, :, 2]
        if self._sdpa:
            return F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=self._scale[l])
        att = torch.matmul(q, k.transpose(-1, -2)) * self._scale[l]  # (G, H, P, T, T)
        att = att.masked_fill(~self._causal[:T, :T], torch.finfo(att.dtype).min)
        return torch.matmul(torch.softmax(att, dim=-1), v)

    def _activation(self, l: int, h: torch.Tensor) -> torch.Tensor:
        if self._act_name in ("gelu_new", "gelu_pytorch_tanh"):
            # the tanh approximation of GELU, 0.5 x (1 + tanh(sqrt(2/pi) (x +
            # 0.044715 x^3))): the same function as transformers'
            # NewGELUActivation, in one fused operation
            return F.gelu(h, approximate="tanh")
        return self._blocks[l].mlp.act(h)

    def _mlp(self, l: int, x: torch.Tensor) -> torch.Tensor:
        """Centred output of MLP ``l`` (with the ``c_proj`` bias) for its
        residual-stream input ``x`` ``(N, e)``."""
        blk = self._blocks[l]
        ln, mlp = blk.ln_2, blk.mlp
        h = F.layer_norm(x, (x.shape[-1],), ln.weight.detach(), ln.bias.detach(), ln.eps)
        h = torch.addmm(mlp.c_fc.bias.detach(), h, mlp.c_fc.weight.detach())
        h = self._activation(l, h)
        m = torch.addmm(mlp.c_proj.bias.detach(), h, mlp.c_proj.weight.detach())
        return m - m.mean(dim=-1, keepdim=True)

    def _unembed(self, x: torch.Tensor) -> torch.Tensor:
        """Final layer norm and unembedding: ``(n, e)`` -> logits ``(n, V)``."""
        ln = self.model.transformer.ln_f
        head = self.model.lm_head
        h = F.layer_norm(x, (x.shape[-1],), ln.weight.detach(), ln.bias.detach(), ln.eps)
        bias = None if head.bias is None else head.bias.detach()
        return F.linear(h, head.weight.detach(), bias)

    # -- the unpatched pass ----------------------------------------------------------

    def _forward_pure(
        self, emb: torch.Tensor, *, mode: str = "plain", keep: bool = False
    ):
        """Unpatched forward pass from the (centred) input embeddings ``emb``
        ``(B, T, e)``, computed with the building blocks above.

        ``mode``

        * ``"plain"``: the ordinary computation (one layer norm per block).
        * ``"nodes"``: the ordinary computation; the record gets ``"nodes"``,
          the graph nodes needed for the gradient with respect to every
          destination input, in the order of ``index.groups``: for the heads
          of a layer the q/k/v vectors ``(B*T, 3e)`` (the output of
          ``c_attn``), for an MLP a copy of its residual-stream input ``(B*T,
          e)``, for the logits a copy of the last-position stream ``(B, e)``;
          and ``"resid"``, the (detached) residual stream ``(B*T, e)`` read by
          the heads of each layer.  See :meth:`_head_input_grads`.
        * ``"expand"``: every destination gets its own copy of the residual
          stream; the record gets ``"inputs"``, those copies in the order of
          ``index.groups``: ``(3H, B*T, e)`` for the heads of a layer, ``(B*T,
          e)`` for an MLP, ``(B, e)`` -- last position -- for the logits.

        ``keep=True`` adds the fields of :class:`_Cache` to the record.

        Returns ``(logits_last (B, V), record)``.
        """
        I = self.index
        L, H, e, f = I.L, I.H, I.n_embd, I.d_head
        B, T = int(emb.shape[0]), int(emb.shape[1])
        N = B * T
        if mode not in ("plain", "nodes", "expand"):
            raise ValueError(f"unknown mode {mode!r}")
        expand, nodes = mode == "expand", mode == "nodes"
        R = emb.reshape(N, e)
        rec: dict = {}
        if keep:
            rec.update(emb=emb.detach(), z=[], mlp=[], pre=[], mid=[])
        inputs: list = []
        resid: list = []
        for l in range(L):
            blk = self._blocks[l]
            if keep:
                rec["pre"].append(R.detach().view(B, T, e))
            if expand:
                X = R.unsqueeze(0).expand(3 * H, N, e).contiguous()
                inputs.append(X)
                qkv = self._project(X.unsqueeze(0), l, True)
            else:
                ln = blk.ln_1
                h = F.layer_norm(R, (e,), ln.weight.detach(), ln.bias.detach(), ln.eps)
                h = torch.addmm(blk.attn.c_attn.bias.detach(), h, blk.attn.c_attn.weight.detach())
                if nodes:
                    inputs.append(h)
                    resid.append(R.detach())
                qkv = h.view(N, 3, H, f).permute(2, 1, 0, 3).reshape(1, 3 * H, N, f)
            z = self._attend(l, qkv, B, T)  # (1, H, B, T, f)
            if keep:
                rec["z"].append(z.detach()[0])
            heads = torch.bmm(z.reshape(H, N, f), self._Wo[l])  # (H, N, e)
            R = R + heads.sum(dim=0) + self._bo[l]
            if keep:
                rec["mid"].append(R.detach().view(B, T, e))
            if expand or nodes:
                Xm = R.clone()
                inputs.append(Xm)
            else:
                Xm = R
            m = self._mlp(l, Xm)
            if keep:
                rec["mlp"].append(m.detach().view(B, T, e))
            R = R + m
        last = R.view(B, T, e)[:, -1]
        if keep:
            rec["final"] = R.detach().view(B, T, e)
        if expand or nodes:
            last = last.clone()
            inputs.append(last)
            rec["inputs" if expand else "nodes"] = inputs
            if nodes:
                rec["resid"] = resid
        return self._unembed(last), rec

    def _head_input_grads(self, l: int, g: torch.Tensor, h: torch.Tensor, R: torch.Tensor):
        """Gradient with respect to the 3H per-head inputs of layer ``l``.

        In the unpatched pass all 3H destinations of a layer read the same
        residual stream ``R`` ``(N, e)``, and destination ``d`` computes ``h_d
        = ln_1(x_d) @ W_d + b_d`` with ``x_d = R``.  Given ``g`` ``(N, 3e)``,
        the gradient of the output with respect to the q/k/v vectors ``h``
        ``(N, 3e)``, the gradient with respect to ``x_d`` follows from the
        Jacobian of the layer norm, ``J = (P - y y^T / e) / sigma`` (``y`` the
        normalised input, ``P`` the centring projection; ``J`` is symmetric):

            ``dOut/dx_d = (w_d - y (y . w_d) / e) / sigma``,  ``w_d = (gain * W_d) g_d``,

        up to the centring ``P``, which is dropped because the result is only
        ever contracted with centred source outputs.  ``y . w_d`` is obtained
        from the small tensors as ``(h_d - bias_d) . g_d``.  Returns ``(3H, N,
        e)``.  (Equivalent to back-propagating through 3H separate copies of
        the stream, :meth:`_forward_pure` with ``mode="expand"``, at a fraction
        of the memory; the two are compared in the tests.)
        """
        I = self.index
        H, f = I.H, I.d_head
        N, e = R.shape
        eps = float(self._blocks[l].ln_1.eps)
        xc = R - R.mean(dim=-1, keepdim=True)
        s = torch.rsqrt(xc.square().mean(dim=-1, keepdim=True) + eps)  # 1 / sigma, (N, 1)
        coef = ((h - self._cfull[l]) * g).view(N, 3, H, f).sum(dim=-1) / e  # (y . w_d) / e
        coef = coef.permute(2, 1, 0).reshape(3 * H, N, 1)
        gs = (g * s).view(N, 3, H, f).permute(2, 1, 0, 3).reshape(3 * H, N, f)
        G = torch.bmm(gs, self._Wqkv[l][: 3 * H].transpose(1, 2))  # w_d / sigma, (3H, N, e)
        G.addcmul_((xc * (s * s)).unsqueeze(0), coef, value=-1.0)  # - y (y . w_d) / (e sigma)
        return G

    def _source_diff(self, rec_c: dict, rec: dict) -> torch.Tensor:
        """``out_u_corrupt - out_u_clean`` for every source, ``(B, n_src, T *
        e)``, from the records (``keep=True``) of a corrupted and a clean
        unpatched pass.  A head output is linear in its ``z``."""
        I = self.index
        L, H, e, f = I.L, I.H, I.n_embd, I.d_head
        B, T = int(rec["emb"].shape[0]), int(rec["emb"].shape[1])
        diff = torch.empty(B, I.n_src, T * e, device=rec["emb"].device, dtype=rec["emb"].dtype)
        d4 = diff.view(B, I.n_src, T, e)
        d4[:, 0] = rec_c["emb"] - rec["emb"]
        for l in range(L):
            a = 1 + l * (H + 1)
            dz = (rec_c["z"][l] - rec["z"][l]).reshape(H, B * T, f)
            d4[:, a : a + H] = torch.bmm(dz, self._Wo[l]).view(H, B, T, e).transpose(0, 1)
            d4[:, a + H] = rec_c["mlp"][l] - rec["mlp"][l]
        return diff

    # -- the patched pass --------------------------------------------------------------

    def _forward_masked(self, emb: torch.Tensor, M: torch.Tensor, per_row: bool) -> torch.Tensor:
        """Edge-patched forward pass on the cached batch of ``B`` prompts.

        ``emb`` ``(B, T, e)``: centred clean input embeddings.  ``M``: float
        masks, ``(R, E)`` with ``per_row=False`` (each of the ``R`` masks is
        applied to all ``B`` prompts; the result has ``R * B`` rows in
        mask-major order, row ``r * B + b``) or ``(B, E)`` with
        ``per_row=True`` (mask ``b`` is applied to prompt ``b``).  Returns
        last-position logits.  The pass is differentiable with respect to
        ``M`` if gradients are enabled and ``M`` requires them.

        Internally the rows are arranged in ``G = R * Gc`` groups of ``P``
        prompts with one mask per group: the ``B = Gc * P`` cached prompts are
        split into ``Gc`` groups (``Gc = B`` for per-row masks; otherwise see
        :func:`_prompt_groups`) and group ``r * Gc + c`` evaluates prompt
        group ``c`` under mask ``r``.

        Per layer there is one large contraction of the mask with the source
        buffer.  It yields the inputs of the 3H head destinations and, as an
        extra row, the part of the MLP input that comes from the sources
        before this layer; the contribution of this layer's own heads to the
        MLP input is added from the block just computed.  The logits only
        need the last position, which is contracted separately at the end.
        """
        I = self.index
        L, H, e, f = I.L, I.H, I.n_embd, I.d_head
        nd = 3 * H
        cache = self._cache
        B, T = cache.B, cache.T
        track = bool(torch.is_grad_enabled() and M.requires_grad)

        # dense masks (number of masks, n_src, n_dst); zero where there is no edge
        pad = torch.cat([M, M.new_zeros(M.shape[0], 1)], dim=1)
        dense = pad.index_select(1, self._dense_gather).view(M.shape[0], I.n_src, I.n_dst)
        if per_row:
            R, Gc = 1, B
        else:
            R = int(M.shape[0])
            Gc = _prompt_groups(B, R)
            if Gc > 1:
                dense = dense.repeat_interleave(Gc, dim=0)
        P = B // Gc
        G = R * Gc
        PT = P * T
        self._pass_shape(("masked", G, PT, track))

        # slot 0: corrupted residual stream of the current read point;
        # slot 1 + u: delta_u = out_u - out_u_corrupt of source u
        buf = torch.empty(G, 1 + I.n_src, PT * e, device=emb.device, dtype=emb.dtype)
        buf4 = buf.view(G, 1 + I.n_src, PT, e)
        buf5 = buf.view(R, Gc, 1 + I.n_src, PT, e)
        gbuf = None
        if track:
            gbuf = torch.zeros(G, I.n_src, PT * e, device=emb.device, dtype=emb.dtype)
        state = _Buffers(buf, gbuf)
        # The H head slots of one group are contiguous in memory.  With few,
        # large groups it is fastest to let the output projection write them
        # group by group, directly into the buffer.
        block_bytes = H * PT * e * buf.element_size()
        by_group = (not track) and G <= 8 and block_bytes >= self._by_group_bytes
        col0 = emb.new_ones(G, nd + 1, 1)  # weight of slot 0: 1 for heads, 0 for the MLP row
        col0[:, nd] = 0
        blocks: list = []  # when tracking: the deltas as graph nodes ...
        tickets: list = []  # ... and their tickets for the buffered contraction

        def set_slot(slot: int, x: torch.Tensor, shared: bool) -> None:
            # x: (Gc, PT, e) repeated for every mask if shared, else (G, PT, e)
            with torch.no_grad():
                if shared:
                    buf5[:, :, slot] = x
                else:
                    buf4[:, slot] = x

        d = (emb - cache.emb).reshape(Gc, PT, e)  # a constant: no ticket
        set_slot(1, d, True)
        if track:
            blocks.append(d.view(1, Gc, 1, PT, e).expand(R, Gc, 1, PT, e).reshape(G, 1, PT, e))
        for l in range(L):
            a = 1 + l * (H + 1)  # sources before the heads of this layer
            d0 = l * (nd + 1)  # first destination of this layer
            set_slot(0, cache.pre[l].reshape(Gc, PT, e), True)
            Mb = torch.cat([col0, dense[:, :a, d0 : d0 + nd + 1].transpose(1, 2)], dim=2)
            if track:
                Y = _Contract.apply(Mb, state, *tickets)
            else:
                Y = torch.bmm(Mb, buf[:, : 1 + a])
            Y = Y.view(G, nd + 1, PT, e)
            z = self._attend(l, self._project(Y, l, track), P, T)  # (G, H, P, T, f)
            # a head output is linear in z, so delta = (z - z_corrupt) @ W_O
            zc = cache.z[l].reshape(H, Gc, P, T, f).transpose(0, 1)
            dz = (z.reshape(R, Gc, H, P, T, f) - zc).reshape(G, H, PT, f)
            Wo = self._Wo[l]
            Mh = dense[:, a : a + H, d0 + nd].unsqueeze(1)  # MLP input <- this layer's heads
            if track:
                if G > 1:  # head-major product: no per-group copy of W_O is kept
                    dh = torch.bmm(dz.transpose(0, 1).reshape(H, G * PT, f), Wo)
                    dh = dh.view(H, G, PT, e).transpose(0, 1)
                else:
                    dh = torch.matmul(dz, Wo)
                with torch.no_grad():
                    buf4[:, 1 + a : 1 + a + H].copy_(dh)
                blocks.append(dh)
                tickets.append(_Publish.apply(dh, state, a))
                part = torch.bmm(Mh, dh.reshape(G, H, PT * e))
                del dh
            else:
                if by_group:
                    for g in range(G):
                        torch.bmm(dz[g], Wo, out=buf4[g, 1 + a : 1 + a + H])
                else:
                    buf4[:, 1 + a : 1 + a + H].copy_(torch.matmul(dz, Wo))
                part = torch.bmm(Mh, buf[:, 1 + a : 1 + a + H])
            Xm = (Y[:, nd] + part.view(G, PT, e)).reshape(R, Gc, PT, e)
            Xm = Xm + cache.mid[l].reshape(Gc, PT, e)
            del Y, z, dz, part
            m = self._mlp(l, Xm.reshape(G * PT, e))
            d = (m.view(R, Gc, PT, e) - cache.mlp[l].reshape(Gc, PT, e)).reshape(G, PT, e)
            set_slot(1 + a + H, d, False)
            if track:
                d = d.unsqueeze(1)
                blocks.append(d)
                tickets.append(_Publish.apply(d, state, a + H))
            del Xm, m
        # logits: last position only
        Mf = dense[:, :, I.n_dst - 1].unsqueeze(1)  # (G, 1, n_src)
        if track:
            tail = torch.cat(
                [blk.reshape(G, blk.shape[1], P, T, e)[:, :, :, -1] for blk in blocks], dim=1
            )
            acc = torch.bmm(Mf, tail.reshape(G, I.n_src, P * e))
        else:
            tail = buf.view(G, 1 + I.n_src, P, T, e)[:, 1:, :, -1].reshape(G, I.n_src, P * e)
            acc = torch.bmm(Mf, tail)
        last = acc.view(R, Gc, P, e) + cache.final.reshape(Gc, P, T, e)[:, :, -1]
        return self._unembed(last.reshape(G * P, e))

    # -- public forward passes -----------------------------------------------------------

    def _run_model(self, tok: torch.Tensor) -> torch.Tensor:
        """Last-position logits of the ordinary model (its own forward)."""
        outs = []
        for s0 in range(0, tok.shape[0], self.clean_rows):
            part = tok[s0 : s0 + self.clean_rows]
            hidden = self.model.transformer(input_ids=part, use_cache=False)[0]
            outs.append(self.model.lm_head(hidden[:, -1, :]))
        return outs[0] if len(outs) == 1 else torch.cat(outs, dim=0)

    def run_clean(self, tokens) -> torch.Tensor:
        """Last-position logits ``(B, vocab)`` of the ordinary, unpatched model
        (``model(tokens).logits[:, -1]``), without gradients."""
        self._check_open()
        tok = self._tokens(tokens)
        with torch.no_grad():
            return self._run_model(tok)

    def cache_corrupt(self, tokens_corrupt) -> torch.Tensor:
        """Run the corrupted prompts once and keep every source node's output.

        The cache replaces any previous one and is used by :meth:`run_masked`
        for the *same batch rows*: row ``b`` of the clean tokens passed to
        ``run_masked`` is patched with row ``b`` of ``tokens_corrupt``.

        Returns the last-position logits ``(B, vocab)`` of the corrupted run,
        computed by this module's own forward pass (they equal
        ``model(tokens_corrupt).logits[:, -1]`` up to rounding).
        """
        self._check_open()
        tok = self._tokens(tokens_corrupt)
        self.clear_cache()
        with torch.no_grad():
            logits, rec = self._forward_pure(self._embed(tok), keep=True)
        self._cache = _Cache(rec["emb"], rec["z"], rec["mlp"], rec["pre"], rec["mid"], rec["final"])
        return logits

    def _mask_tensor(self, mask, B: int) -> torch.Tensor:
        """User mask ``(E,)`` or ``(B, E)`` -> float tensor ``(1 or B, E)``."""
        E = self.index.E
        if not isinstance(mask, torch.Tensor):
            mask = torch.as_tensor(np.asarray(mask))
        if mask.dim() == 1:
            mask = mask.unsqueeze(0)
        if mask.dim() != 2 or mask.shape[1] != E or mask.shape[0] not in (1, B):
            raise ValueError(f"mask must have shape ({E},) or ({B}, {E}), got {tuple(mask.shape)}")
        return mask.to(device=self.device, dtype=self.dtype)

    def run_masked(self, tokens, mask, grad: bool = False) -> torch.Tensor:
        """Last-position logits ``(B, vocab)`` of the edge-patched model.

        Parameters
        ----------
        tokens
            Clean prompts ``(B, T)``; :meth:`cache_corrupt` must have been
            called with their ``B`` corrupted prompts.
        mask
            Tensor or array of shape ``(E,)`` (one mask for all rows) or ``(B,
            E)`` (one mask per row), boolean or float.  1 / ``True`` keeps the
            edge.  Float masks are expected in ``[0, 1]`` (the range is not
            checked; values outside it extrapolate linearly).
        grad
            If true the pass is differentiable with respect to ``mask`` (pass a
            float tensor that requires grad, on any device).  Without
            gradients, batches larger than the memory budget are evaluated in
            several passes.
        """
        self._check_open()
        tok = self._tokens(tokens)
        B, T = int(tok.shape[0]), int(tok.shape[1])
        cache = self._cache
        if cache is None or (cache.B, cache.T) != (B, T):
            raise RuntimeError(
                "no corrupted activations cached for these rows: call cache_corrupt() with "
                "the corrupted prompts of the same batch first"
            )
        m = self._mask_tensor(mask, B)
        per_row = m.shape[0] != 1
        if grad:
            with torch.enable_grad():
                return self._forward_masked(self._embed(tok), m, per_row)
        rows = max(1, self.forward_positions // max(T, 1))
        with torch.no_grad():
            emb = self._embed(tok)
            if B <= rows:
                return self._forward_masked(emb, m, per_row)
            outs = []
            try:
                for sl in _chunks(B, rows):
                    self._cache = cache.take(sl)
                    outs.append(self._forward_masked(emb[sl], m[sl] if per_row else m, per_row))
            finally:
                self._cache = cache
            return torch.cat(outs, dim=0)

    # -- planning ----------------------------------------------------------------

    def _plan(self, n: int, T: int, K: int, chunk: Optional[int]) -> Tuple[int, int]:
        """``(prompts per pass, circuits per pass)`` within the memory budget."""
        rows = max(1, self.forward_positions // max(T, 1))
        if chunk is None:
            P = max(1, min(n, rows))
            G = max(1, min(max(K, 1), rows // P))
        else:
            G = max(1, min(int(chunk), max(K, 1)))
            P = max(1, min(n, rows // G))
        return P, G

    # -- circuit evaluation ------------------------------------------------------

    @staticmethod
    def _kl_rows(logp: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        """``KL(clean || patched)`` per row.  ``logp`` ``(B, V)`` are the clean
        log-probabilities, ``logits`` ``(..., B, V)`` the patched logits; the
        result has shape ``(..., B)`` (clamped at 0 when no gradient is
        needed)."""
        logq = F.log_softmax(logits, dim=-1)
        kl = (logp.exp() * (logp - logq)).sum(-1)
        return kl if kl.requires_grad else kl.clamp_(min=0.0)

    def score_circuits(self, batch, masks, chunk: Optional[int] = None) -> dict:
        """Per-instance scores of ``K`` edge circuits on the ``n`` prompts of a
        batch.

        Parameters
        ----------
        batch
            A batch object (see the module docstring).
        masks
            Boolean array ``(K, E)`` (``True`` = edge in the circuit); a single
            mask ``(E,)`` is treated as ``K = 1``.
        chunk
            Number of circuits per forward pass.  ``None`` chooses it (and the
            number of prompts per pass) from the memory budget
            ``forward_positions``; an explicit value is honoured and the number
            of prompts per pass is reduced to fit the budget.

        Returns
        -------
        dict of numpy arrays
            ``"ld"`` ``(n, K)`` float32 -- LD of the patched model;
            ``"agree"`` ``(n, K)`` bool -- ``sign(LD) == sign(LD of the clean
            model)``;
            ``"top1"`` ``(n, K)`` bool -- the arg-max over the whole vocabulary
            equals the clean model's arg-max;
            ``"kl"`` ``(n, K)`` float32 -- ``KL(clean || patched)`` in nats;
            ``"ld_full"`` ``(n,)`` float32 -- LD of the clean model (the
            ordinary model, :meth:`run_clean`);
            ``"ld_empty"`` ``(n,)`` float32 -- LD with all edges removed.  With
            every edge removed the patched model *is* the model on the
            corrupted prompt, so this is the LD of the corrupted run (for the
            answer sets of the clean prompt); it is taken from the corrupted
            pass and costs no patched pass.
        """
        self._check_open()
        I = self.index
        rows = _as_rows(batch)
        masks = _bool_masks(masks, I.E)
        n, T, K = rows.n, rows.T, masks.shape[0]
        P, G = self._plan(n, T, K, chunk)
        ld = np.empty((n, K), dtype=np.float32)
        kl = np.empty((n, K), dtype=np.float32)
        top1 = np.empty((n, K), dtype=bool)
        ld_full = np.empty(n, dtype=np.float32)
        ld_empty = np.empty(n, dtype=np.float32)
        try:
            with torch.no_grad():
                for sl in _chunks(n, P):
                    s0, s1 = sl.start, sl.stop
                    sub = rows.take(sl)
                    tok = self._tokens(sub.tokens)
                    sets = _AnswerSets(sub.correct, sub.incorrect, self.device)
                    clean = self._run_model(tok)
                    logp = F.log_softmax(clean, dim=-1)
                    top = clean.argmax(dim=-1)
                    ld_full[s0:s1] = sets.logit_diff(clean).cpu().numpy()
                    del clean
                    corrupt = self.cache_corrupt(sub.tokens_corrupt)
                    ld_empty[s0:s1] = sets.logit_diff(corrupt).cpu().numpy()
                    del corrupt
                    emb = self._embed(tok)
                    for c0 in range(0, K, G):  # equal passes reuse their buffers
                        c1 = min(K, c0 + G)
                        m = torch.from_numpy(masks[c0:c1]).to(device=self.device, dtype=self.dtype)
                        out = self._forward_masked(emb, m, False).view(c1 - c0, s1 - s0, -1)
                        ld[s0:s1, c0:c1] = sets.logit_diff(out).T.cpu().numpy()
                        top1[s0:s1, c0:c1] = (out.argmax(dim=-1) == top).T.cpu().numpy()
                        kl[s0:s1, c0:c1] = self._kl_rows(logp, out).T.cpu().numpy()
                        del out, m
                    del logp, top, emb
        finally:
            self.clear_cache()
            self._release()
        return {
            "ld": ld,
            "agree": np.sign(ld) == np.sign(ld_full)[:, None],
            "top1": top1,
            "kl": kl,
            "ld_full": ld_full,
            "ld_empty": ld_empty,
        }

    # -- attribution -------------------------------------------------------------

    def attribution(
        self, batch, method: str = "eap", steps: int = 5, *, reference: bool = False
    ) -> np.ndarray:
        """Per-instance attribution of every edge, an ``(n, E)`` float32 array.

        ``"eap"`` (edge attribution patching)
            ``score[i, (u -> d)] = sum over token positions and hidden
            dimensions of (out_u_corrupt - out_u_clean) * dLD_i / d(input of
            d)``, with the gradient taken in the clean forward pass with all
            edges present.  This equals *minus* the derivative of ``LD_i`` with
            respect to the mask entry ``m(u, d)`` at ``m = 1``, i.e. it is the
            first-order estimate of the change of ``LD_i`` when the edge alone
            is removed: a *negative* score marks an edge whose removal lowers
            the logit difference.

        ``"eap-ig"`` (EAP with integrated gradients, input interpolation)
            the same product with the gradient averaged over ``steps`` forward
            passes whose *input embeddings* are ``(1 - alpha) * clean + alpha *
            corrupt`` for ``alpha = k / steps``, ``k = 0..steps-1`` (``alpha =
            0`` is the clean prompt; all edges present).  The factor
            ``(out_u_corrupt - out_u_clean)`` is always the difference between
            the pure corrupted and pure clean runs.  ``steps=1`` equals
            ``"eap"``.

        For the ``"logits"`` destination only the last position contributes.
        Source outputs are stored with their mean over the hidden dimension
        removed (see the module docstring); every destination reads through a
        layer norm, whose gradient is orthogonal to that mean, so the scores
        are those of the uncentred definition.

        The gradients with respect to the MLP and logits inputs are taken by
        autograd directly.  The gradient with respect to the 3H per-head
        inputs of a layer is derived from the autograd gradient with respect
        to the q/k/v vectors through the Jacobian of the layer norm
        (:meth:`_head_input_grads`), which avoids 3H copies of the residual
        stream in the graph.  ``reference=True`` uses the slower, memory-hungry
        implementation in which every destination has its own copy of the
        stream and autograd does everything; the two agree to rounding.
        """
        self._check_open()
        if method == "eap":
            n_steps = 1
        elif method == "eap-ig":
            n_steps = int(steps)
            if n_steps < 1:
                raise ValueError("steps must be at least 1")
        else:
            raise ValueError(f"unknown attribution method {method!r} (use 'eap' or 'eap-ig')")
        rows = _as_rows(batch)
        n, T = rows.n, rows.T
        out = np.empty((n, self.index.E), dtype=np.float32)
        budget = self.reference_positions if reference else self.grad_positions
        try:
            for sl in _chunks(n, max(1, budget // max(T, 1))):
                scores = self._attribution_rows(rows.take(sl), n_steps, bool(reference))
                out[sl] = scores.cpu().numpy()
                del scores
        finally:
            self.clear_cache()
            self._release()
        return out

    def _attribution_rows(self, sub: _Rows, n_steps: int, reference: bool) -> torch.Tensor:
        I = self.index
        e = I.n_embd
        tok = self._tokens(sub.tokens)
        B, T = int(tok.shape[0]), int(tok.shape[1])
        self._pass_shape(("attribution", B, T, reference))
        sets = _AnswerSets(sub.correct, sub.incorrect, self.device)
        with torch.no_grad():
            e_clean = self._embed(tok)
            e_corrupt = self._embed(self._tokens(sub.tokens_corrupt))
            _, rec_c = self._forward_pure(e_corrupt, keep=True)
        mode = "expand" if reference else "nodes"
        key = "inputs" if reference else "nodes"
        diff = None
        scores = None
        for s in range(n_steps):
            emb = e_clean if s == 0 else torch.lerp(e_clean, e_corrupt, s / n_steps)
            with torch.enable_grad():
                emb = emb.detach().requires_grad_(True)  # anchors the graph
                logits, rec = self._forward_pure(emb, mode=mode, keep=(s == 0))
                ld = sets.logit_diff(logits)
                grads = torch.autograd.grad(ld.sum(), rec[key])
            with torch.no_grad():
                if s == 0:  # alpha = 0: these are the clean source outputs
                    diff = self._source_diff(rec_c, rec)  # (B, n_src, T*e)
                    del rec_c
                # score[b, u, d] = sum over positions and dimensions of
                # diff[b, u] * grad[d, b]; the parts are collected in the order
                # of index.groups with the edges of a group in (u, d) order
                parts = []
                for l in range(I.L):
                    kind, _, _, n_d, a = I.groups[2 * l]  # heads: a sources upstream
                    g = grads[2 * l]
                    if not reference:  # (B*T, 3e) -> (3H, B*T, e)
                        g = self._head_input_grads(l, g, rec[key][2 * l].detach(), rec["resid"][l])
                    gm = grads[2 * l + 1].view(B, T * e, 1)  # MLP input
                    # one contraction with the sources before this layer for
                    # the 3H head inputs and for the MLP input ...
                    gt = torch.cat([g.view(n_d, B, T * e).permute(1, 2, 0), gm], dim=2)
                    block = torch.bmm(diff[:, :a], gt)  # (B, a, 3H + 1)
                    parts.append(block[:, :, :n_d].reshape(B, a * n_d))
                    # ... and the edges from this layer's heads into the MLP
                    heads = torch.bmm(diff[:, a : a + I.H], gm)  # (B, H, 1)
                    parts.append(torch.cat([block[:, :, n_d], heads[:, :, 0]], dim=1))
                    del g, gm, gt, block, heads
                # logits: (B, e), last position only
                tail = diff.view(B, I.n_src, T, e)[:, :, -1]
                parts.append(torch.bmm(tail, grads[-1].view(B, e, 1)).reshape(B, I.n_src))
                step_scores = torch.cat(parts, dim=1)
                scores = step_scores if scores is None else scores + step_scores
            del rec, logits, ld, grads, parts, step_scores
        scores = scores.index_select(1, self._read_perm)
        if n_steps > 1:
            scores = scores / n_steps
        return scores

    # -- mask learning -----------------------------------------------------------

    def learn_mask(
        self,
        batches,
        lam: float,
        steps: int = 300,
        lr: float = 0.1,
        batch_size: int = 32,
        seed: int = 0,
        init_logit: float = 3.0,
        history: Optional[list] = None,
    ) -> np.ndarray:
        """Learn an edge circuit by differentiable masking (edge-pruning style)
        and return the final mask logits ``(E,)`` float32.

        Each edge ``e`` has a logit ``log_alpha_e``.  A training step draws a
        mini-batch of prompts and, independently for every prompt and edge, a
        hard-concrete gate (Louizos et al., 2018; temperature
        ``HC_TEMPERATURE = 2/3``, stretch limits ``HC_LOW = -0.1`` and
        ``HC_HIGH = 1.1``)

            ``s = sigmoid((log u - log(1 - u) + log_alpha) / beta)``,
            ``m = clip(s * (HC_HIGH - HC_LOW) + HC_LOW, 0, 1)``,  ``u ~ U(0, 1)``,

        runs the model edge-patched with ``m`` and minimises

            ``mean KL(clean || masked) + lam * mean_e P(m_e != 0)``,

        where ``P(m_e != 0) = sigmoid(log_alpha_e - beta * log(-HC_LOW /
        HC_HIGH))`` is the expected fraction of edges kept (the relaxed L0
        penalty), with Adam on the logits only.  The model is frozen.

        An edge is in the learned circuit iff its deterministic test-time gate
        exceeds 0.5: apply :func:`mask_from_logits` to the returned logits.

        Parameters
        ----------
        batches
            A batch or a list of batches.  A mini-batch never mixes batches
            (prompt lengths may differ): each epoch splits every batch into
            ``ceil(n / batch_size)`` nearly equal random parts and visits all
            parts in random order.
        lam
            Weight of the sparsity penalty.
        steps, lr, batch_size, init_logit
            Number of Adam steps, learning rate, mini-batch size, and initial
            value of every logit.
        seed
            Seeds the mini-batch order and the gate noise; the result is a
            deterministic function of the arguments.
        history
            Optional list; one dict per step with ``step``, ``loss``, ``kl``
            and ``kept`` (the penalty term without ``lam``) is appended.

        A mini-batch that exceeds the memory budget ``learn_positions`` is
        processed in several passes whose gradients are accumulated; this does
        not change the result beyond rounding.
        """
        self._check_open()
        E = self.index.E
        data = _as_batch_list(batches)
        if not data or sum(r.n for r in data) == 0:
            raise ValueError("learn_mask needs at least one prompt")
        rng = np.random.default_rng(seed)
        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(seed))
        log_alpha = torch.full(
            (E,), float(init_logit), device=self.device, dtype=self.dtype, requires_grad=True
        )
        opt = torch.optim.Adam([log_alpha], lr=lr)
        shift = HC_TEMPERATURE * math.log(-HC_LOW / HC_HIGH)
        queue: list = []
        try:
            for step in range(int(steps)):
                if not queue:
                    queue = _minibatches([r.n for r in data], int(batch_size), rng)
                bi, idx = queue.pop()
                sub = data[bi].take(idx)
                nb, T = sub.n, sub.T
                u = torch.rand((nb, E), generator=gen, dtype=torch.float32)
                u = u.clamp_(1e-6, 1.0 - 1e-6)
                noise = (torch.log(u) - torch.log1p(-u)).to(device=self.device, dtype=self.dtype)
                rows = max(1, self.learn_positions // max(T, 1))
                grad = torch.zeros_like(log_alpha)
                kl_sum = 0.0
                for sl in _chunks(nb, rows):
                    part = sub.take(sl)
                    tok = self._tokens(part.tokens)
                    with torch.no_grad():
                        logp = F.log_softmax(self._run_model(tok), dim=-1)
                        self.cache_corrupt(part.tokens_corrupt)
                        emb = self._embed(tok)
                    with torch.enable_grad():
                        s = torch.sigmoid((noise[sl] + log_alpha) / HC_TEMPERATURE)
                        m = (s * (HC_HIGH - HC_LOW) + HC_LOW).clamp(0.0, 1.0)
                        logits = self._forward_masked(emb, m, True)
                        kl = self._kl_rows(logp, logits).sum()
                        (g,) = torch.autograd.grad(kl, log_alpha)
                    grad += g
                    kl_sum += float(kl.detach())
                    del logits, kl, g, m, s, logp, emb
                    self.clear_cache()
                with torch.enable_grad():
                    kept = torch.sigmoid(log_alpha - shift).mean()
                    (g_kept,) = torch.autograd.grad(kept, log_alpha)
                log_alpha.grad = grad / nb + float(lam) * g_kept
                opt.step()
                if history is not None:
                    kl_mean = kl_sum / nb
                    kept_value = float(kept.detach())
                    history.append(
                        {
                            "step": step,
                            "loss": kl_mean + float(lam) * kept_value,
                            "kl": kl_mean,
                            "kept": kept_value,
                        }
                    )
                del noise, grad
        finally:
            self.clear_cache()
            self._release()
        return log_alpha.detach().cpu().numpy().astype(np.float32)

    mask_from_logits = staticmethod(mask_from_logits)


# ---------------------------------------------------------------------------
# module-level helpers
# ---------------------------------------------------------------------------


def evaluate_circuits(patcher: EdgePatcher, batches, masks, batch_size: int = 32) -> dict:
    """Score ``K`` edge circuits on every prompt of several batches.

    Calls :meth:`EdgePatcher.score_circuits` on at most ``batch_size`` prompts
    at a time and concatenates the results over all batches, in order.  Returns
    the keys of ``score_circuits`` (``"ld"``, ``"agree"``, ``"top1"``, ``"kl"``
    of shape ``(n, K)``; ``"ld_full"``, ``"ld_empty"`` of shape ``(n,)``) plus
    ``"template_index"`` ``(n,)`` int64, the ``template_index`` of the batch
    each prompt came from.
    """
    masks = _bool_masks(masks, patcher.index.E)
    K = masks.shape[0]
    keys = ("ld", "agree", "top1", "kl", "ld_full", "ld_empty")
    parts: dict = {key: [] for key in keys}
    template = []
    for rows in _as_batch_list(batches):
        for s0 in range(0, rows.n, int(batch_size)):
            res = patcher.score_circuits(rows.take(slice(s0, s0 + int(batch_size))), masks)
            for key in keys:
                parts[key].append(res[key])
        template.append(np.full(rows.n, rows.template_index, dtype=np.int64))
    if not parts["ld"]:
        out = {
            "ld": np.zeros((0, K), np.float32),
            "agree": np.zeros((0, K), bool),
            "top1": np.zeros((0, K), bool),
            "kl": np.zeros((0, K), np.float32),
            "ld_full": np.zeros(0, np.float32),
            "ld_empty": np.zeros(0, np.float32),
        }
    else:
        out = {key: np.concatenate(parts[key], axis=0) for key in keys}
    out["template_index"] = (
        np.concatenate(template) if template else np.zeros(0, dtype=np.int64)
    )
    return out


def attribution_scores(
    patcher: EdgePatcher, batches, method: str = "eap", steps: int = 5, batch_size: int = 32
) -> np.ndarray:
    """Per-instance edge attributions ``(n, E)`` float32 of all prompts of
    several batches, concatenated in order (see
    :meth:`EdgePatcher.attribution`)."""
    parts = []
    for rows in _as_batch_list(batches):
        for s0 in range(0, rows.n, int(batch_size)):
            parts.append(
                patcher.attribution(rows.take(slice(s0, s0 + int(batch_size))), method, steps)
            )
    if not parts:
        return np.zeros((0, patcher.index.E), dtype=np.float32)
    return np.concatenate(parts, axis=0)


def top_k_masks(scores, ks) -> np.ndarray:
    """Circuits made of the highest-attribution edges.

    ``scores`` is ``(n, E)`` (per-instance attributions; their mean over
    instances is used) or ``(E,)``.  For each ``k`` in ``ks`` the circuit
    contains the ``k`` edges with the largest *absolute mean* attribution (ties
    are broken in favour of the smaller edge index, so the circuits are
    nested).  Returns a boolean array ``(len(ks), E)``.
    """
    s = np.asarray(scores, dtype=np.float64)
    if s.ndim == 2:
        s = s.mean(axis=0)
    elif s.ndim != 1:
        raise ValueError(f"scores must be (n, E) or (E,), got shape {s.shape}")
    E = s.shape[0]
    order = np.argsort(-np.abs(s), kind="stable")
    ks = np.atleast_1d(np.asarray(ks))
    out = np.zeros((ks.shape[0], E), dtype=bool)
    for i, k in enumerate(ks):
        k = int(k)
        if k < 0:
            raise ValueError("k must be non-negative")
        out[i, order[: min(k, E)]] = True
    return out


def nodes_to_edge_mask(index: EdgeIndex, keep_sources) -> np.ndarray:
    """The edge circuit that keeps exactly the edges whose *source* node is in
    ``keep_sources``.

    ``keep_sources`` is an iterable of source names (``"input"``, ``"a5.h9"``,
    ``"m3"``) or source indices, or a boolean array ``(n_src,)``.  Returns a
    bool vector ``(E,)``.  Removing all outgoing edges of a set of heads and
    MLPs (and keeping ``"input"``) is the node-level patching of
    :class:`psf.lm.LMPatcher` with those units removed.
    """
    keep = np.zeros(index.n_src, dtype=bool)
    if isinstance(keep_sources, np.ndarray) and keep_sources.dtype == np.bool_:
        if keep_sources.shape != (index.n_src,):
            raise ValueError(f"boolean keep_sources must have shape ({index.n_src},)")
        keep = keep_sources.copy()
    else:
        if isinstance(keep_sources, (str, int, np.integer)):
            keep_sources = [keep_sources]
        for s in keep_sources:
            keep[index.source(s)] = True
    return keep[index.edges[:, 0]]


def faithfulness_summary(res: dict) -> dict:
    """Per-circuit summary of a result of :func:`evaluate_circuits` (or of
    :meth:`EdgePatcher.score_circuits`).

    Returns a dict of float64 arrays of shape ``(K,)``:

    ``"nld"``
        normalised logit difference ``(mean LD - mean LD_empty) / (mean LD_full
        - mean LD_empty)``, means over prompts (1 for the full circuit, 0 for
        the empty one);
    ``"agree"``, ``"top1"``, ``"kl"``
        means over prompts of the corresponding per-instance scores.
    """
    ld = np.asarray(res["ld"], dtype=np.float64)
    full = float(np.mean(np.asarray(res["ld_full"], dtype=np.float64)))
    empty = float(np.mean(np.asarray(res["ld_empty"], dtype=np.float64)))
    with np.errstate(divide="ignore", invalid="ignore"):
        nld = (ld.mean(axis=0) - empty) / (full - empty)
    return {
        "nld": nld,
        "agree": np.asarray(res["agree"], dtype=np.float64).mean(axis=0),
        "top1": np.asarray(res["top1"], dtype=np.float64).mean(axis=0),
        "kl": np.asarray(res["kl"], dtype=np.float64).mean(axis=0),
    }
