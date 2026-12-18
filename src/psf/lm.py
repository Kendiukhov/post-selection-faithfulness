"""Counterfactual activation patching for HuggingFace GPT-2-family models.

This module is the engine behind the language-model experiments: it evaluates
*circuits* (subsets of model components) by counterfactual activation patching
and implements three standard circuit-discovery methods on top of that
(attribution patching, differentiable mask learning, and node-level ACDC).
There is no TransformerLens here: the engine works directly on a
``transformers`` ``GPT2LMHeadModel``, whose forward pass it runs block by block
with the model's own sub-modules so that it can act on the activations in
between.

Definitions (the contract of this module)
-----------------------------------------
Unit
    Either an attention head or an MLP unit.

    * A **head** ``(l, h)`` is slice ``h`` of the input ``z`` of
      ``transformer.h[l].attn.c_proj``.  ``z`` has shape ``(B, T, n_embd)`` and
      is the concatenation of the per-head attention outputs, so viewing it as
      ``(B, T, n_heads, d_head)`` gives one slice per head.  The unit is that
      slice at *all* token positions.
    * An **MLP unit** is a set of post-activation neurons, i.e. of coordinates
      of the input of ``transformer.h[l].mlp.c_proj`` (shape
      ``(B, T, d_mlp)``, ``d_mlp = 4 * n_embd``), again at all token positions.
      With granularity ``"layer"`` there is one MLP unit per layer (all
      ``d_mlp`` neurons together); with granularity ``"neuron"`` every neuron is
      its own unit.

    Flat unit index: heads first, ``l * n_heads + h``; then MLP units,
    ``L * n_heads + l * M + j`` with ``M = 1`` (``"layer"``) or ``M = d_mlp``
    (``"neuron"``).  ``N = L * n_heads + L * M`` (156 or 37,008 for GPT-2
    small).  See :class:`UnitIndex`.

Circuit
    A subset of units, given as a boolean vector of length ``N`` (``True`` = in
    the circuit).

Counterfactual patching
    Every prompt comes with a *corrupted* prompt of exactly the same token
    length.  A circuit is evaluated on a prompt by running the model on the
    clean prompt while the activation of every unit *outside* the circuit is
    replaced, at every token position, by the activation of the same unit in
    the run on the corrupted prompt.  With a real-valued mask ``m`` in
    ``[0, 1]^N`` the rule is ``activation <- m * clean + (1 - m) * corrupt``
    where "clean" is the activation computed in the patched run itself (so
    upstream patches propagate).  Embeddings and layer norms are never patched.
    The replacement value comes from the paired corrupted prompt only, so the
    score of an instance depends on one (clean, corrupted) pair and on nothing
    else in the data set: per-instance scores of different prompts are
    functions of different pairs (no data-set-mean ablation).

Metric
    The logit difference at the **last** token position,
    ``LD = logsumexp(logits[correct]) - logsumexp(logits[incorrect])`` for the
    prompt's "correct" and "incorrect" token-id sets; for singleton sets this
    is the ordinary logit difference.  ``KL`` always means
    ``KL(clean || patched)`` between the next-token distributions at the last
    position, in nats.

Data interface
--------------
A *batch* is any object with the fields ``tokens`` ``(n, T)`` int64 array,
``tokens_corrupt`` ``(n, T)`` int64 array, ``correct`` and ``incorrect`` (lists
of ``n`` lists of token ids) and ``template_index`` (int); a dict with these
keys works too.  All prompts of one batch share the length ``T``; different
batches may have different ``T``.  ``psf.lmtasks.TemplateBatch`` satisfies the
interface, but this module does not import it.

Typical use
-----------
::

    from psf import lm

    model, tokenizer = lm.load_model("gpt2", "mps")
    with lm.LMPatcher(model, "layer") as patcher:           # or "neuron"
        scores = lm.attribution_scores(patcher, batches, "atp")      # (n, N)
        masks = lm.top_k_masks(scores, [8, 16, 32, 64])              # (4, N) bool
        res = lm.evaluate_circuits(patcher, batches, masks)          # per instance
        summary = lm.faithfulness_summary(res)                       # per circuit
        learned = lm.mask_from_logits(patcher.learn_mask(batches, lam=3.0))
        kept = patcher.acdc_sweep(batches, tau=0.05)                 # "layer" only

The low-level pair ``cache_corrupt`` / ``run_masked`` gives the patched logits
of one batch directly; ``score_circuits``, ``learn_mask`` and ``acdc_sweep``
manage the cache of corrupted activations themselves and drop it when they
return.

Implementation notes
--------------------
* No hooks are registered and the model is never modified.  The forward pass
  is ``wte + wpe``, then per block ``h += c_proj(z(ln_1(h)))`` and ``h +=
  c_proj(neurons(ln_2(h)))``, then ``ln_f`` and ``lm_head`` on the last
  position only, using the model's own ``ln_*``, ``c_attn``, ``c_fc``,
  ``c_proj`` modules.  ``z`` is computed with
  ``torch.nn.functional.scaled_dot_product_attention`` and GPT-2's activation
  with ``F.gelu(approximate="tanh")`` (the same function as ``gelu_new``, as a
  single kernel).  The result agrees with ``model(tokens).logits[:, -1]`` up to
  float32 rounding (about 2e-4 on logits of size 100, the same as the model's
  own batch-to-batch rounding differences on MPS); this is verified on a probe
  input whenever a patcher is constructed, and in the tests.
* In the last block only the last position is kept after the attention, since
  no other position can influence the last-position logits there; the MLP of
  the last block is evaluated at that single position.
* Heads are patched in ``z``, the input of ``attn.c_proj``.  With granularity
  ``"neuron"`` the MLP is patched at the input of ``mlp.c_proj``.  With
  granularity ``"layer"`` the whole MLP is patched at its *output* instead:
  ``c_proj`` is affine and the two mask weights sum to one, so ``c_proj(m a +
  (1 - m) a') = m c_proj(a) + (1 - m) c_proj(a')``, i.e. the result is the same
  as patching all neurons, at a quarter of the memory.  The same identity makes
  the attribution of an MLP layer (a sum over neurons) equal to the sum over
  the output coordinates.
* Several circuits are evaluated per forward pass by tiling the batch: ``k``
  copies of the ``B`` prompts with one mask per copy.  The corrupted
  activations are stored once and broadcast.
* Sites that a circuit does not use are not computed: if a circuit contains no
  head of a layer, the attention of that layer contributes exactly its
  corrupted output (``c_proj`` of the corrupted ``z``), which is cached; the
  same holds for an MLP none of whose units is in the circuit.  In a tiled
  pass a site is evaluated only for the circuits that need it (when they are
  at most three quarters of the pass).  This is exact, and it makes sparse
  circuits cheaper than dense ones.
"""

from __future__ import annotations

import math
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

__all__ = [
    "HC_TEMPERATURE",
    "HC_LOW",
    "HC_HIGH",
    "load_model",
    "UnitIndex",
    "LMPatcher",
    "logit_diff",
    "hard_concrete_gate",
    "mask_from_logits",
    "evaluate_circuits",
    "attribution_scores",
    "top_k_masks",
    "faithfulness_summary",
]

# hard-concrete distribution of Louizos, Welling and Kingma (2018)
HC_TEMPERATURE = 2.0 / 3.0  #: temperature beta
HC_LOW = -0.1  #: lower stretch limit gamma
HC_HIGH = 1.1  #: upper stretch limit zeta

_ATTN, _MLP = 0, 1  # the two sites of a block
_ALL, _NONE, _SUBSET = 0, 1, 2  # which rows of a tiled pass evaluate a site
_SUBSET_FRACTION = 0.75  # evaluate a site for a subset of the circuits up to this share


# ---------------------------------------------------------------------------
# model loading
# ---------------------------------------------------------------------------


def load_model(name: str = "gpt2", device: str = "mps"):
    """Load a GPT-2-family model and its tokenizer from the local HF cache.

    Nothing is downloaded (``local_files_only=True``).  The model is returned
    in eval mode, in float32, on ``device``, with every parameter frozen
    (``requires_grad == False``).

    Returns ``(model, tokenizer)``; ``model`` is a ``GPT2LMHeadModel``.
    """
    from transformers import GPT2LMHeadModel, GPT2TokenizerFast

    tokenizer = GPT2TokenizerFast.from_pretrained(name, local_files_only=True)
    model = GPT2LMHeadModel.from_pretrained(name, local_files_only=True)
    model = model.to(device=torch.device(device), dtype=torch.float32).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tokenizer


# ---------------------------------------------------------------------------
# unit indexing
# ---------------------------------------------------------------------------


class UnitIndex:
    """Flat indexing of the units of a GPT-2-family model.

    Parameters
    ----------
    config
        ``model.config`` (anything with ``n_layer``, ``n_head``, ``n_embd`` and
        optionally ``n_inner``).
    granularity
        ``"layer"``: one MLP unit per layer; ``"neuron"``: one per MLP neuron.

    Attributes
    ----------
    L, H, d_head
        Number of layers, heads per layer, and head dimension.
    d_mlp
        Number of MLP neurons per layer (``4 * n_embd`` unless ``n_inner``).
    M
        MLP units per layer: 1 (``"layer"``) or ``d_mlp`` (``"neuron"``).
    N
        Total number of units, ``L * H + L * M``.
    n_head_units, n_mlp_units
        ``L * H`` and ``L * M``; heads occupy ``[0, L * H)``, MLP units
        ``[L * H, N)``.
    """

    def __init__(self, config, granularity: str = "layer"):
        if granularity not in ("layer", "neuron"):
            raise ValueError(f"granularity must be 'layer' or 'neuron', got {granularity!r}")
        self.granularity = granularity
        self.L = int(config.n_layer)
        self.H = int(config.n_head)
        self.n_embd = int(config.n_embd)
        if self.n_embd % self.H:
            raise ValueError("n_embd is not a multiple of n_head")
        self.d_head = self.n_embd // self.H
        n_inner = getattr(config, "n_inner", None)
        self.d_mlp = int(n_inner) if n_inner is not None else 4 * self.n_embd
        self.M = 1 if granularity == "layer" else self.d_mlp
        self.n_head_units = self.L * self.H
        self.n_mlp_units = self.L * self.M
        self.N = self.n_head_units + self.n_mlp_units

    def __repr__(self) -> str:
        return (
            f"UnitIndex(L={self.L}, H={self.H}, d_head={self.d_head}, M={self.M}, "
            f"N={self.N}, granularity={self.granularity!r})"
        )

    def __len__(self) -> int:
        return self.N

    # -- index arithmetic ------------------------------------------------------

    def head(self, l: int, h: int) -> int:
        """Flat index of attention head ``h`` of layer ``l``."""
        l, h = int(l), int(h)
        if not (0 <= l < self.L and 0 <= h < self.H):
            raise IndexError(f"no head ({l}, {h})")
        return l * self.H + h

    def mlp(self, l: int, j: int = 0) -> int:
        """Flat index of MLP unit ``j`` of layer ``l`` (``j`` is the neuron
        for granularity ``"neuron"`` and must be 0 for ``"layer"``)."""
        l, j = int(l), int(j)
        if not (0 <= l < self.L and 0 <= j < self.M):
            raise IndexError(f"no MLP unit ({l}, {j}) at granularity {self.granularity!r}")
        return self.n_head_units + l * self.M + j

    def describe(self, i: int) -> Tuple[str, int, int]:
        """``("head", l, h)`` or ``("mlp", l, j)`` for flat index ``i``."""
        i = int(i)
        if not 0 <= i < self.N:
            raise IndexError(f"unit index {i} out of range [0, {self.N})")
        if i < self.n_head_units:
            return ("head", i // self.H, i % self.H)
        r = i - self.n_head_units
        return ("mlp", r // self.M, r % self.M)

    def names(self) -> List[str]:
        """``N`` names: ``"a5.h9"`` for heads, ``"m3"`` (``"layer"``) or
        ``"m3.n1024"`` (``"neuron"``) for MLP units."""
        out = [f"a{l}.h{h}" for l in range(self.L) for h in range(self.H)]
        if self.M == 1:
            out += [f"m{l}" for l in range(self.L)]
        else:
            out += [f"m{l}.n{j}" for l in range(self.L) for j in range(self.M)]
        return out

    def layer_of(self) -> np.ndarray:
        """Layer of every unit, an int64 array of shape ``(N,)``."""
        layers = np.arange(self.L, dtype=np.int64)
        return np.concatenate([np.repeat(layers, self.H), np.repeat(layers, self.M)])

    def is_head(self) -> np.ndarray:
        """Boolean array ``(N,)``: true for attention heads."""
        out = np.zeros(self.N, dtype=bool)
        out[: self.n_head_units] = True
        return out

    # -- mask helpers ----------------------------------------------------------

    def full(self) -> np.ndarray:
        """The full circuit (all ``True``)."""
        return np.ones(self.N, dtype=bool)

    def empty(self) -> np.ndarray:
        """The empty circuit (all ``False``)."""
        return np.zeros(self.N, dtype=bool)

    def mask(self, heads: Sequence = (), mlps: Sequence = ()) -> np.ndarray:
        """Circuit containing the given heads ``(l, h)`` and MLP units.

        An entry of ``mlps`` is either a layer ``l`` (the whole MLP of that
        layer: one unit for ``"layer"``, all neurons for ``"neuron"``) or a
        pair ``(l, j)``.
        """
        out = self.empty()
        for l, h in heads:
            out[self.head(l, h)] = True
        for item in mlps:
            if isinstance(item, (int, np.integer)):
                start = self.mlp(int(item), 0)
                out[start : start + self.M] = True
            else:
                out[self.mlp(item[0], item[1])] = True
        return out

    def split(self, x):
        """Split the last axis of ``x`` (length ``N``) into the head part,
        shape ``(..., L, H)``, and the MLP part, shape ``(..., L, M)``."""
        if x.shape[-1] != self.N:
            raise ValueError(f"last axis has length {x.shape[-1]}, expected {self.N}")
        lead = tuple(x.shape[:-1])
        heads = x[..., : self.n_head_units].reshape(lead + (self.L, self.H))
        mlps = x[..., self.n_head_units :].reshape(lead + (self.L, self.M))
        return heads, mlps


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
    if (
        isinstance(batches, _Rows)
        or hasattr(batches, "tokens")
        or (isinstance(batches, dict) and "tokens" in batches)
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


def _set_logsumexp(logits: torch.Tensor, ids: torch.Tensor, pad: Optional[torch.Tensor]):
    """``logsumexp`` of ``logits[..., b, ids[b]]`` over the set of row ``b``.

    ``logits`` has shape ``(..., B, V)``; ``ids`` ``(B, C)``; result ``(..., B)``.
    """
    index = ids.expand(logits.shape[:-1] + (ids.shape[-1],))
    g = torch.gather(logits, -1, index)
    if ids.shape[-1] == 1:
        return g[..., 0]
    if pad is not None:
        g = g.masked_fill(pad, float("-inf"))
    return torch.logsumexp(g, dim=-1)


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

    def logit_diff(self, logits: torch.Tensor) -> torch.Tensor:
        """``logits`` ``(..., n, V)`` -> LD ``(..., n)``."""
        if logits.shape[-2] != self.n:
            raise ValueError(f"logits have {logits.shape[-2]} rows, expected {self.n}")
        return _set_logsumexp(logits, self.ci, self.cp) - _set_logsumexp(logits, self.ii, self.ip)


def logit_diff(logits_last: torch.Tensor, correct, incorrect=None) -> torch.Tensor:
    """Per-prompt logit difference from last-position logits.

    ``LD_i = logsumexp(logits_last[i, correct_i]) - logsumexp(logits_last[i,
    incorrect_i])``; for singleton sets this is ``logits_last[i, c] -
    logits_last[i, w]`` exactly.  Ids are used as given (a repeated id counts
    repeatedly, as in ``psf.lmtasks.logit_diff_torch``).

    Parameters
    ----------
    logits_last
        Tensor ``(n, vocab)`` on any device.
    correct, incorrect
        Lists of ``n`` lists of token ids.  Alternatively pass a batch object
        (with fields ``correct`` and ``incorrect``) as ``correct`` and leave
        ``incorrect`` as ``None``.

    Returns a tensor ``(n,)`` on the same device, differentiable with respect
    to ``logits_last``.
    """
    if incorrect is None:
        correct, incorrect = _field(correct, "correct"), _field(correct, "incorrect")
    if logits_last.dim() != 2:
        raise ValueError(f"logits_last must be (n, vocab), got {tuple(logits_last.shape)}")
    return _AnswerSets(correct, incorrect, logits_last.device).logit_diff(logits_last)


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
    """The circuit encoded by learned mask logits: unit ``i`` is in the circuit
    iff its deterministic test-time gate (:func:`hard_concrete_gate`) exceeds
    0.5.  With the symmetric stretch limits used here this is ``logit > 0``.

    Returns a boolean array of the shape of ``logits`` (``(N,)``)."""
    return hard_concrete_gate(logits) > 0.5


# ---------------------------------------------------------------------------
# the patcher
# ---------------------------------------------------------------------------


class _Cache:
    """Activations recorded in one unpatched run of ``B`` prompts.

    ``acts[kind][l]`` is the activation of the unit site (``kind`` 0: the head
    outputs ``z``, 1: the MLP neurons or, at granularity ``"layer"``, the MLP
    output); ``outs[kind][l]`` is what the site adds to the residual stream
    (output of ``attn.c_proj`` / of ``mlp.c_proj``).  In the last block the
    MLP entries cover the last position only.
    """

    __slots__ = ("acts", "outs", "shape")

    def __init__(self, L: int, shape=None):
        self.acts = ([None] * L, [None] * L)
        self.outs = ([None] * L, [None] * L)
        self.shape = shape  # (B, T) of the prompts

    def take(self, idx: torch.Tensor) -> "_Cache":
        """The unit activations of rows ``idx`` (``outs`` are not copied)."""
        L = len(self.acts[0])
        out = _Cache(L, (int(idx.numel()), self.shape[1]))
        for kind in (_ATTN, _MLP):
            for l in range(L):
                out.acts[kind][l] = self.acts[kind][l].index_select(0, idx)
        return out

    @staticmethod
    def cat(parts: Sequence["_Cache"]) -> "_Cache":
        """Concatenate the unit activations of several runs along the rows."""
        L = len(parts[0].acts[0])
        out = _Cache(L, (sum(p.shape[0] for p in parts), parts[0].shape[1]))
        for kind in (_ATTN, _MLP):
            for l in range(L):
                out.acts[kind][l] = torch.cat([p.acts[kind][l] for p in parts], dim=0)
        return out


class _Plan:
    """The masks of one patched pass and what each site has to do for them.

    ``k`` masks per prompt; ``masks = (heads, mlp)`` with shapes ``(k, Bm, 1,
    L, n_embd)`` and ``(k, Bm, 1, L, M)``, ``Bm`` in ``{1, B}``, boolean or
    float.  For every site ``(kind, l)``:

    ``mode``
        ``_ALL``: evaluate the site for all rows; ``_NONE``: no circuit
        contains a unit of the site, so every row receives its cached
        corrupted output; ``_SUBSET``: evaluate it for the circuits ``sel``
        only, the others receive the corrupted output.
    ``patch``
        whether any evaluated row lacks a unit of the site (otherwise the mask
        need not be applied).
    ``subset``
        for ``_SUBSET``: ``(sel, gather, flag)`` -- indices of the evaluated
        circuits, for every circuit the position of its block among the
        evaluated ones (0 for the others), and the ``(k, 1, 1, 1)`` boolean
        "was evaluated".
    """

    __slots__ = ("k", "is_bool", "masks", "mode", "patch", "subset")

    def __init__(self, k: int, L: int, is_bool: bool, masks):
        self.k = k
        self.is_bool = is_bool
        self.masks = masks
        self.mode = ([_ALL] * L, [_ALL] * L)
        self.patch = ([True] * L, [True] * L)
        self.subset = ([None] * L, [None] * L)


class _Prepared:
    """A chunk of prompts on the device, with what :meth:`LMPatcher._mean_kl`
    keeps between evaluations."""

    __slots__ = ("tok", "tok_corrupt", "logp", "cache", "hidden", "hidden_layer")

    def __init__(self, tok, tok_corrupt):
        self.tok = tok
        self.tok_corrupt = tok_corrupt
        self.logp = None  # (B, V) clean log-probabilities
        self.cache = None  # corrupted activations
        self.hidden = None  # clean residual stream entering block `hidden_layer`
        self.hidden_layer = -1


def _as_leaf(x: torch.Tensor) -> torch.Tensor:
    """``x`` as a node of an autograd graph: itself if it already carries a
    gradient, else a new leaf with the same values."""
    return x if x.requires_grad else x.detach().requires_grad_(True)


class LMPatcher:
    """Counterfactual activation patching on a ``GPT2LMHeadModel``.

    See the module docstring for the exact definitions of unit, circuit,
    patching rule and metric.

    Parameters
    ----------
    model
        A ``GPT2LMHeadModel`` in eval mode (see :func:`load_model`).  All sizes
        are read from ``model.config``.
    granularity
        ``"layer"`` or ``"neuron"`` (how MLPs are split into units).
    forward_positions
        Memory budget of a gradient-free forward pass: the maximal number of
        (row, token) positions per pass.  Default ``2.5e7 // d_mlp`` (about
        8,100 for GPT-2 small, i.e. ~500 rows of 16 tokens; 6,100 for GPT-2
        medium).
    grad_positions
        The same for passes that keep the autograd graph (attribution).
        Default ``6e7 // (d_mlp * L)`` for granularity "layer" (about 1,630 for
        GPT-2 small, i.e. ~100 rows of 16 tokens; 610 for GPT-2 medium) and
        ``4e7 // (d_mlp * L)`` for "neuron", whose recorded activations are
        four times larger.
    retain_bytes
        Budget for the clean log-probabilities and corrupted activations that
        :meth:`acdc_sweep` and :meth:`learn_mask` keep on the device between
        evaluations of the same prompts (default 0.75 GB, about 400 prompts of
        16 tokens for GPT-2 small at granularity "layer").  Prompt sets that
        need more are handled by recomputing them every time (same results,
        slower).

    With the defaults the peak accelerator memory (MPS driver allocation, model
    and allocator pool included) stayed below about 3 GB for GPT-2 small and
    4.5 GB for GPT-2 medium in our measurements with prompts of 16 tokens.

    The patcher does not modify the model and registers no hooks on it: it
    runs the forward pass itself, block by block, with the model's own
    sub-modules, and acts on the unit activations in between (see the module
    docstring).  On construction it verifies on a probe input that this
    forward pass reproduces ``model(tokens).logits[:, -1]`` and raises
    otherwise.  :meth:`close` (or leaving the ``with`` block) drops the cached
    activations and makes further calls an error.  Any number of patchers can
    share a model.
    """

    def __init__(
        self,
        model,
        granularity: str = "layer",
        *,
        forward_positions: Optional[int] = None,
        grad_positions: Optional[int] = None,
        retain_bytes: int = 750_000_000,
    ):
        if model.training:
            raise ValueError("the model must be in eval mode (model.eval())")
        self.model = model
        self.units = UnitIndex(model.config, granularity)
        U = self.units
        self._blocks = list(model.transformer.h)
        if len(self._blocks) != U.L:
            raise ValueError("config.n_layer does not match the number of blocks")
        w = self._blocks[0].mlp.c_proj.weight  # Conv1D weight: (n_in, n_out)
        if tuple(w.shape) != (U.d_mlp, U.n_embd):
            raise ValueError(f"unexpected mlp.c_proj weight shape {tuple(w.shape)}")
        self.device = w.device
        self.dtype = w.dtype
        self.vocab = int(model.lm_head.weight.shape[0])
        # "neuron": MLP units are the inputs of mlp.c_proj; "layer": the whole
        # MLP is one unit, patched at the output of mlp.c_proj.
        self._neuron_units = granularity == "neuron"
        # GPT-2's activation ("gelu_new") is the tanh approximation of GELU;
        # the built-in kernel is much faster than the module's composite one.
        self._tanh_gelu = getattr(model.config, "activation_function", None) == "gelu_new"
        self._causal: dict = {}  # T -> (T, T) boolean lower-triangular mask

        self.forward_positions = int(forward_positions or max(1, 25_000_000 // U.d_mlp))
        grad_budget = 40_000_000 if self._neuron_units else 60_000_000
        self.grad_positions = int(grad_positions or max(1, grad_budget // (U.d_mlp * U.L)))
        self.forward_rows = max(1, 64_000_000 // self.vocab)  # rows of (rows, vocab) tensors
        self.retain_bytes = int(retain_bytes)

        self._cache: Optional[_Cache] = None  # corrupted activations of the current batch
        self._closed = False
        self._self_check()

    # -- life cycle --------------------------------------------------------------

    def _self_check(self) -> None:
        """The block-by-block forward pass must reproduce the model."""
        probe = (torch.arange(12, device=self.device) * 7919 + 13) % self.vocab
        probe = probe.reshape(2, 6)
        with torch.no_grad():
            ref = self.model(probe).logits[:, -1]
            out = self._forward(probe)
        err = float((out - ref).abs().max())
        tol = 1e-4 * max(100.0, float(ref.abs().max()))
        if not err <= tol:
            raise RuntimeError(
                "LMPatcher's block-by-block forward pass does not reproduce model(tokens) "
                f"(max abs logit difference {err:.3g} on a probe input, tolerance {tol:.3g}); "
                "this architecture / configuration is not supported"
            )

    def close(self) -> None:
        """Drop the cached activations and disable the patcher.  Idempotent.
        (No hooks are registered on the model, so there is nothing to remove
        from it.)"""
        self._closed = True
        self.clear_cache()
        self._release()

    def __enter__(self) -> "LMPatcher":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __repr__(self) -> str:
        state = "closed" if self._closed else "open"
        return f"LMPatcher({self.units!r}, device={self.device}, {state})"

    def clear_cache(self) -> None:
        """Drop the corrupted activations stored by :meth:`cache_corrupt`."""
        self._cache = None

    def _release(self) -> None:
        """Return unused accelerator memory to the system."""
        if self.device.type == "mps":
            torch.mps.empty_cache()
        elif self.device.type == "cuda":  # pragma: no cover
            torch.cuda.empty_cache()

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("this LMPatcher has been closed")
        if self.model.training:
            raise RuntimeError("the model was switched to training mode; call model.eval()")

    # -- the forward pass, piece by piece ----------------------------------------

    def _tokens(self, tokens) -> torch.Tensor:
        if isinstance(tokens, torch.Tensor):
            t = tokens.to(device=self.device, dtype=torch.long)
        else:
            t = torch.from_numpy(_token_array(tokens)).to(self.device)
        if t.dim() != 2:
            raise ValueError(f"tokens must be (B, T), got shape {tuple(t.shape)}")
        return t

    def _embed(self, tok: Optional[torch.Tensor] = None, wte: Optional[torch.Tensor] = None):
        """Residual stream entering block 0: token plus position embeddings."""
        tr = self.model.transformer
        if wte is None:
            wte = tr.wte(tok)
        pos = torch.arange(wte.shape[1], device=wte.device)
        return wte + tr.wpe(pos).unsqueeze(0)

    def _heads_z(self, blk, x: torch.Tensor) -> torch.Tensor:
        """Concatenated per-head attention outputs ``z`` ``(rows, T, n_embd)``
        -- the input of ``attn.c_proj`` -- for the normalised residual ``x``."""
        U = self.units
        R, T, D = x.shape
        mask = self._causal.get(T)
        if mask is None:
            mask = torch.ones(T, T, dtype=torch.bool, device=x.device).tril()
            self._causal[T] = mask
        q, k, v = blk.attn.c_attn(x).split(D, dim=2)
        shape = (R, T, U.H, U.d_head)
        z = F.scaled_dot_product_attention(
            q.view(shape).transpose(1, 2),
            k.view(shape).transpose(1, 2),
            v.view(shape).transpose(1, 2),
            attn_mask=mask,
        )
        return z.transpose(1, 2).reshape(R, T, D)

    def _neurons(self, blk, x: torch.Tensor) -> torch.Tensor:
        """Post-activation MLP neurons ``(rows, T, d_mlp)`` -- the input of
        ``mlp.c_proj`` -- for the normalised residual ``x``."""
        pre = blk.mlp.c_fc(x)
        if self._tanh_gelu:
            return F.gelu(pre, approximate="tanh")
        return blk.mlp.act(pre)

    def _run_blocks(
        self,
        hidden: torch.Tensor,
        start: int = 0,
        stop: Optional[int] = None,
        record: Optional[_Cache] = None,
        grad: bool = False,
    ) -> torch.Tensor:
        """Unpatched blocks ``start .. stop-1`` applied to the residual stream
        ``hidden`` ``(rows, T, n_embd)``.

        A block is ``h += c_proj(z(ln_1(h)));  h += c_proj(neurons(ln_2(h)))``.
        In the last block only the last position is kept after the attention,
        because nothing else can reach the last-position logits; its MLP is
        therefore evaluated at one position and the result has shape ``(rows,
        1, n_embd)``.

        ``record``: store the activation of every unit site (and, unless
        ``grad``, the output of every site) in this cache.  ``grad``: the
        recorded activations are nodes of the autograd graph.
        """
        L = self.units.L
        stop = L if stop is None else stop
        for l in range(start, stop):
            blk = self._blocks[l]
            z = self._heads_z(blk, blk.ln_1(hidden))
            if record is not None:
                if grad:
                    z = _as_leaf(z)
                record.acts[_ATTN][l] = z
            a = blk.attn.c_proj(z)
            if record is not None and not grad:
                record.outs[_ATTN][l] = a
            hidden = hidden + a
            if l == L - 1:
                hidden = hidden[:, -1:, :]
            n = self._neurons(blk, blk.ln_2(hidden))
            if record is not None and self._neuron_units:
                if grad:
                    n = _as_leaf(n)
                record.acts[_MLP][l] = n
            m = blk.mlp.c_proj(n)
            if record is not None:
                if not self._neuron_units:
                    if grad:
                        m = _as_leaf(m)
                    record.acts[_MLP][l] = m
                if not grad:
                    record.outs[_MLP][l] = m
            hidden = hidden + m
        return hidden

    def _unembed_last(self, hidden: torch.Tensor) -> torch.Tensor:
        """Final layer norm and unembedding of the last position: ``(rows, V)``."""
        return self.model.lm_head(self.model.transformer.ln_f(hidden[:, -1, :]))

    def _forward(self, tok: Optional[torch.Tensor] = None, wte: Optional[torch.Tensor] = None):
        return self._unembed_last(self._run_blocks(self._embed(tok, wte)))

    def run_clean(self, tokens) -> torch.Tensor:
        """Last-position logits ``(B, vocab)`` of the unpatched model (no grad)."""
        self._check_open()
        tok = self._tokens(tokens)
        with torch.no_grad():
            return self._forward(tok)

    def cache_corrupt(self, tokens_corrupt) -> torch.Tensor:
        """Run the corrupted prompts once and keep their unit activations.

        The cache replaces any previous one and is used by :meth:`run_masked`
        for the *same batch rows*: row ``b`` of the clean tokens passed to
        ``run_masked`` is patched with row ``b`` of ``tokens_corrupt``.

        Returns the last-position logits ``(B, vocab)`` of the corrupted run.
        """
        self._check_open()
        tok = self._tokens(tokens_corrupt)
        self.clear_cache()
        self._cache, logits = self._capture_run(tok)
        return logits

    def _capture_run(self, tok: torch.Tensor) -> Tuple[_Cache, torch.Tensor]:
        """Unpatched run that records the activation and output of every site."""
        store = _Cache(self.units.L, (int(tok.shape[0]), int(tok.shape[1])))
        with torch.no_grad():
            logits = self._unembed_last(self._run_blocks(self._embed(tok), record=store))
        return store, logits

    # -- patched forward passes --------------------------------------------------

    def _split_masks(self, mask: torch.Tensor):
        """``(k, Bm, N)`` -> per-site masks ``(k, Bm, 1, L, n_embd)`` (each head
        repeated over its ``d_head`` coordinates) and ``(k, Bm, 1, L, M)``."""
        U = self.units
        k, Bm, _ = mask.shape
        nh = U.n_head_units
        heads = (
            mask[:, :, :nh]
            .reshape(k, Bm, 1, U.L, U.H, 1)
            .expand(k, Bm, 1, U.L, U.H, U.d_head)
            .reshape(k, Bm, 1, U.L, U.n_embd)
        )
        return heads, mask[:, :, nh:].reshape(k, Bm, 1, U.L, U.M)

    def _plan_tensor(self, mask: torch.Tensor) -> _Plan:
        """Plan for one mask per row or a float mask, ``(1 or B, N)`` on the
        device: every site is evaluated and patched for every row."""
        return _Plan(1, self.units.L, mask.dtype == torch.bool, self._split_masks(mask[None]))

    def _plan_circuits(self, masks: np.ndarray) -> _Plan:
        """Plan for ``k`` boolean circuits ``(k, N)`` (numpy) that are shared by
        all prompts of a tiled pass, with the site-level shortcuts."""
        U = self.units
        k, L = masks.shape[0], U.L
        device_masks = torch.from_numpy(np.ascontiguousarray(masks)).to(self.device)
        plan = _Plan(k, L, True, self._split_masks(device_masks[:, None, :]))
        sel = np.zeros((2, L, k), dtype=np.int64)
        gather = np.zeros((2, L, k), dtype=np.int64)
        flag = np.zeros((2, L, k), dtype=bool)
        counts = {}
        for kind, part in zip((_ATTN, _MLP), U.split(masks)):  # (k, L, units per site)
            any_in = part.any(axis=2)
            all_in = part.all(axis=2)
            for l in range(L):
                act = np.flatnonzero(any_in[:, l])
                if act.size == 0:
                    plan.mode[kind][l] = _NONE
                elif act.size <= _SUBSET_FRACTION * k:
                    plan.mode[kind][l] = _SUBSET
                    plan.patch[kind][l] = not bool(all_in[act, l].all())
                    sel[kind, l, : act.size] = act
                    gather[kind, l, act] = np.arange(act.size)
                    flag[kind, l] = any_in[:, l]
                    counts[(kind, l)] = act.size
                else:
                    plan.patch[kind][l] = not bool(all_in[:, l].all())
        if counts:  # one transfer for all sites
            sel_t = torch.from_numpy(sel).to(self.device)
            gather_t = torch.from_numpy(gather).to(self.device)
            flag_t = torch.from_numpy(flag).to(self.device)
            for (kind, l), c in counts.items():
                plan.subset[kind][l] = (
                    sel_t[kind, l, :c],
                    gather_t[kind, l],
                    flag_t[kind, l].view(k, 1, 1, 1),
                )
        return plan

    def _mix(self, plan: _Plan, kind: int, l: int, x: torch.Tensor, B: int, cur) -> torch.Tensor:
        """``m * x + (1 - m) * corrupt`` for the site activation ``x`` of shape
        ``(rows, T, width)``; rows are (circuit, prompt) pairs, circuit-major,
        of the circuits ``cur`` (``None``: all)."""
        m = plan.masks[kind][:, :, :, l, :]  # (k, 1 or B, 1, 1 or width)
        if cur is not None:
            m = m.index_select(0, cur)
        c = self._cache.acts[kind][l]  # (B, T, width)
        shape = x.shape
        xs = x.reshape(m.shape[0], B, shape[1], shape[2])
        if plan.is_bool:
            new = torch.where(m, xs, c)
        else:
            new = xs * m + c * (1.0 - m)
        return new.reshape(shape)

    def _site(self, plan: _Plan, kind: int, l: int, h: torch.Tensor, B: int, cur) -> torch.Tensor:
        """Output of one site for the residual stream ``h``, with the units
        that the rows' circuits lack replaced by their corrupted activations."""
        blk = self._blocks[l]
        patch = plan.patch[kind][l]
        if kind == _ATTN:
            z = self._heads_z(blk, blk.ln_1(h))
            if patch:
                z = self._mix(plan, kind, l, z, B, cur)
            return blk.attn.c_proj(z)
        n = self._neurons(blk, blk.ln_2(h))
        if self._neuron_units:
            if patch:
                n = self._mix(plan, kind, l, n, B, cur)
            return blk.mlp.c_proj(n)
        m = blk.mlp.c_proj(n)
        if patch:  # the whole MLP is one unit, patched at its output
            m = self._mix(plan, kind, l, m, B, cur)
        return m

    def _add_site(self, plan: _Plan, kind: int, l: int, h: torch.Tensor, B: int) -> torch.Tensor:
        """``h + (patched output of site (kind, l))`` for the tiled rows of ``h``."""
        mode = plan.mode[kind][l]
        if mode == _ALL:
            return h + self._site(plan, kind, l, h, B, None)
        # Circuits without any unit of this site receive exactly its corrupted
        # output, which is cached; the site is not evaluated for them.
        k = plan.k
        T, D = h.shape[1], h.shape[2]
        base = self._cache.outs[kind][l]  # (B, T, n_embd)
        hv = h.reshape(k, B, T, D)
        if mode == _NONE:
            return (hv + base).reshape(k * B, T, D)
        sel, gather, flag = plan.subset[kind][l]
        sub = hv.index_select(0, sel).reshape(-1, T, D)
        out = self._site(plan, kind, l, sub, B, sel).reshape(sel.numel(), B, T, D)
        out = torch.where(flag, out.index_select(0, gather), base)
        return (hv + out).reshape(k * B, T, D)

    def _run_patched(
        self,
        tok: torch.Tensor,
        plan: _Plan,
        start: int = 0,
        hidden: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Patched forward pass of ``B`` prompts under the ``k`` masks of
        ``plan``; the corrupted activations of the prompts must be in the
        cache.  Returns last-position logits ``(k * B, V)`` in mask-major
        order (row ``c * B + b`` is prompt ``b`` under mask ``c``).  Runs under
        the caller's grad mode.

        ``start``/``hidden``: begin at block ``start`` from the residual stream
        ``hidden`` ``(B, T, n_embd)`` entering it (valid only if no unit of an
        earlier block is patched).
        """
        L = self.units.L
        B = int(tok.shape[0])
        if self._cache is None or self._cache.shape != (B, int(tok.shape[1])):
            raise RuntimeError(
                "no corrupted activations cached for these rows: call cache_corrupt() with "
                "the corrupted prompts of the same batch first"
            )
        if hidden is None:
            hidden = self._embed(tok)
            start = 0
        if plan.k > 1:
            hidden = hidden.repeat(plan.k, 1, 1)
        for l in range(start, L):
            hidden = self._add_site(plan, _ATTN, l, hidden, B)
            if l == L - 1:
                hidden = hidden[:, -1:, :]
            hidden = self._add_site(plan, _MLP, l, hidden, B)
        return self._unembed_last(hidden)

    def run_masked(self, tokens, mask, grad: bool = False) -> torch.Tensor:
        """Last-position logits ``(B, vocab)`` of the patched model.

        Every unit activation is replaced by ``m * clean + (1 - m) * corrupt``
        at every token position, where ``corrupt`` is the activation cached by
        :meth:`cache_corrupt` for the same batch row.

        Parameters
        ----------
        tokens
            Clean prompts ``(B, T)``; ``cache_corrupt`` must have been called
            with their ``B`` corrupted prompts.
        mask
            Tensor (or array) of shape ``(N,)`` (one mask for all rows) or
            ``(B, N)`` (one per row).  Boolean masks select exactly; float
            masks are expected in ``[0, 1]`` (the range is not checked; values
            outside it extrapolate linearly).
        grad
            If true the pass is differentiable with respect to a float
            ``mask``.
        """
        self._check_open()
        tok = self._tokens(tokens)
        B, N = int(tok.shape[0]), self.units.N
        if not isinstance(mask, torch.Tensor):
            mask = torch.as_tensor(np.asarray(mask))
        if mask.dim() == 1:
            mask = mask.unsqueeze(0)
        if mask.dim() != 2 or mask.shape[1] != N or mask.shape[0] not in (1, B):
            raise ValueError(f"mask must have shape ({N},) or ({B}, {N}), got {tuple(mask.shape)}")
        if mask.dtype == torch.bool and mask.shape[0] == 1:
            plan = self._plan_circuits(mask.cpu().numpy())
        elif mask.dtype == torch.bool:
            plan = self._plan_tensor(mask.to(self.device))
        else:
            plan = self._plan_tensor(mask.to(device=self.device, dtype=self.dtype))
        with torch.set_grad_enabled(bool(grad)):
            return self._run_patched(tok, plan)

    # -- budgets -----------------------------------------------------------------

    def _forward_rows_for(self, T: int) -> int:
        """Maximal number of rows of a gradient-free pass over ``T`` tokens."""
        return max(1, min(self.forward_positions // max(T, 1), self.forward_rows))

    def _plan_chunks(self, n: int, T: int, K: int, chunk: Optional[int]) -> Tuple[int, int]:
        """``(prompts per pass, circuits per pass)`` within the memory budget."""
        rows = self._forward_rows_for(T)
        if chunk is None:
            B = max(1, min(n, rows))
            k = max(1, min(K, rows // B))
        else:
            k = max(1, min(int(chunk), max(K, 1)))
            B = max(1, min(n, rows // k))
        return B, k

    def _cache_bytes(self, T: int, with_outs: bool) -> int:
        """Device memory per prompt of the corrupted activations, the clean
        log-probabilities and one residual stream."""
        U = self.units
        per_position = U.n_embd + (U.d_mlp if self._neuron_units else U.n_embd)
        if with_outs:
            per_position += U.n_embd * (2 if self._neuron_units else 1)
        return 4 * (T * U.L * per_position + self.vocab + T * U.n_embd)

    # -- circuit evaluation ------------------------------------------------------

    @staticmethod
    def _kl_rows(logp: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        """``KL(clean || patched)`` per row.  ``logp`` ``(B, V)`` are the clean
        log-probabilities, ``logits`` ``(..., B, V)`` the patched logits (not
        modified); the result has shape ``(..., B)``.  Without grad it is
        clamped at 0 (rounding can give -1e-9)."""
        logq = F.log_softmax(logits, dim=-1)
        if logq.requires_grad:
            return (logp.exp() * (logp - logq)).sum(-1)
        logq.neg_().add_(logp).mul_(logp.exp())  # p * (log p - log q), in place
        return logq.sum(-1).clamp_(min=0.0)

    def score_circuits(self, batch, masks, chunk: Optional[int] = None) -> dict:
        """Per-instance scores of ``K`` circuits on the ``n`` prompts of a batch.

        Parameters
        ----------
        batch
            A batch object (see the module docstring).
        masks
            Boolean array ``(K, N)`` (``True`` = unit in the circuit); a single
            mask ``(N,)`` is treated as ``K = 1``.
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
            ``"ld_full"`` ``(n,)`` float32 -- LD of the clean (unpatched) model;
            ``"ld_empty"`` ``(n,)`` float32 -- LD with every unit patched (mask
            of all zeros).

        Each prompt needs one clean run, one corrupted run and one patched run
        per circuit (plus one for the empty circuit); patched runs of ``k``
        circuits share a forward pass of ``k * B`` rows.
        """
        self._check_open()
        U = self.units
        rows = _as_rows(batch)
        masks = _bool_masks(masks, U.N)
        n, T, K = rows.n, rows.T, masks.shape[0]
        ext = np.concatenate([masks, np.zeros((1, U.N), dtype=bool)], axis=0)  # + empty
        B, k = self._plan_chunks(n, T, K + 1, chunk)
        ld = np.empty((n, K + 1), dtype=np.float32)
        kl = np.empty((n, K + 1), dtype=np.float32)
        top1 = np.empty((n, K + 1), dtype=bool)
        ld_full = np.empty(n, dtype=np.float32)
        chunks = [(c0, min(K + 1, c0 + k)) for c0 in range(0, K + 1, k)]
        # plans (the masks on the device) are reused across the prompt
        # sub-batches unless that would hold much memory
        plans = {} if (K + 1) * (U.N + U.L * U.n_embd) <= 64_000_000 else None
        try:
            with torch.no_grad():
                for s0 in range(0, n, B):
                    s1 = min(n, s0 + B)
                    sub = rows.take(slice(s0, s1))
                    tok = self._tokens(sub.tokens)
                    sets = _AnswerSets(sub.correct, sub.incorrect, self.device)
                    clean = self._forward(tok)
                    logp = F.log_softmax(clean, dim=-1)
                    top = clean.argmax(dim=-1)
                    full = sets.logit_diff(clean)
                    del clean
                    self.cache_corrupt(sub.tokens_corrupt)
                    for c0, c1 in chunks:
                        plan = plans.get(c0) if plans is not None else None
                        if plan is None:
                            plan = self._plan_circuits(ext[c0:c1])
                            if plans is not None:
                                plans[c0] = plan
                        out = self._run_patched(tok, plan).view(c1 - c0, s1 - s0, -1)
                        # one transfer per pass: (3, circuits, prompts)
                        stats = torch.stack(
                            [
                                sets.logit_diff(out),
                                self._kl_rows(logp, out),
                                (out.argmax(dim=-1) == top).to(out.dtype),
                            ]
                        )
                        stats = stats.cpu().numpy()
                        ld[s0:s1, c0:c1] = stats[0].T
                        kl[s0:s1, c0:c1] = stats[1].T
                        top1[s0:s1, c0:c1] = stats[2].T > 0.5
                        del out, plan
                    ld_full[s0:s1] = full.cpu().numpy()
                    del logp, top, full
        finally:
            del plans
            self.clear_cache()
            self._release()
        ld_k = ld[:, :K]
        return {
            "ld": np.ascontiguousarray(ld_k),
            "agree": np.sign(ld_k) == np.sign(ld_full)[:, None],
            "top1": np.ascontiguousarray(top1[:, :K]),
            "kl": np.ascontiguousarray(kl[:, :K]),
            "ld_full": ld_full,
            "ld_empty": np.ascontiguousarray(ld[:, K]),
        }

    # -- attribution -------------------------------------------------------------

    def attribution(self, batch, method: str = "atp", steps: int = 5) -> np.ndarray:
        """Per-instance attribution of every unit, an ``(n, N)`` float32 array.

        ``"atp"`` (attribution patching)
            ``score[i, u] = sum over token positions and hidden dimensions of
            (corrupt - clean) * dLD_i / d(activation of u)``, with the gradient
            taken in the ordinary clean forward pass (nothing patched).  This is
            the first-order estimate of the change of ``LD_i`` when unit ``u``
            alone is patched, so a *negative* score marks a unit whose removal
            lowers the logit difference.

        ``"ig"`` (integrated gradients, as in edge attribution patching with
        integrated gradients)
            the same product, but with the gradient averaged over ``steps``
            forward passes whose *input embeddings* are ``(1 - alpha) * clean +
            alpha * corrupt`` for ``alpha = k / steps``, ``k = 0..steps-1``
            (``alpha = 0`` is the clean prompt; nothing else is patched).  The
            factor ``(corrupt - clean)`` is always the difference between the
            pure corrupted and pure clean runs.  ``steps=1`` equals ``"atp"``.

        The activation of an MLP-layer unit is the vector of all its neurons;
        its score is computed on the MLP output, which gives the same sum.
        """
        self._check_open()
        if method == "atp":
            n_steps = 1
        elif method == "ig":
            n_steps = int(steps)
            if n_steps < 1:
                raise ValueError("steps must be at least 1")
        else:
            raise ValueError(f"unknown attribution method {method!r} (use 'atp' or 'ig')")
        rows = _as_rows(batch)
        n, T = rows.n, rows.T
        out = np.empty((n, self.units.N), dtype=np.float32)
        B = max(1, min(n, self.grad_positions // max(T, 1)))
        try:
            for s0 in range(0, n, B):
                sub = rows.take(slice(s0, min(n, s0 + B)))
                out[s0 : s0 + sub.n] = self._attribution_rows(sub, n_steps).cpu().numpy()
        finally:
            self._release()
        return out

    def _attribution_rows(self, sub: _Rows, n_steps: int) -> torch.Tensor:
        U = self.units
        L, H, M = U.L, U.H, U.M
        tok = self._tokens(sub.tokens)
        tok_corrupt = self._tokens(sub.tokens_corrupt)
        B = tok.shape[0]
        sets = _AnswerSets(sub.correct, sub.incorrect, self.device)
        corrupt, _ = self._capture_run(tok_corrupt)
        wte = self.model.transformer.wte
        with torch.no_grad():
            e_clean = wte(tok)
            e_delta = wte(tok_corrupt) - e_clean if n_steps > 1 else None
        heads = torch.zeros(B, L, H, device=self.device, dtype=self.dtype)
        mlps = torch.zeros(B, L, M, device=self.device, dtype=self.dtype)
        diff = None
        for s in range(n_steps):
            emb = e_clean if s == 0 else e_clean + (s / n_steps) * e_delta
            store = _Cache(L)
            with torch.enable_grad():  # unpatched run; site activations are graph nodes
                hidden = self._run_blocks(self._embed(wte=emb), record=store, grad=True)
                ld = sets.logit_diff(self._unembed_last(hidden))
                grads = torch.autograd.grad(ld.sum(), store.acts[_ATTN] + store.acts[_MLP])
            with torch.no_grad():
                if s == 0:  # alpha = 0: these are the clean activations
                    diff = tuple(
                        [corrupt.acts[kind][l] - store.acts[kind][l].detach() for l in range(L)]
                        for kind in (_ATTN, _MLP)
                    )
                for l in range(L):
                    prod = diff[_ATTN][l] * grads[l]  # (B, T, n_embd)
                    heads[:, l] += prod.view(B, -1, H, U.d_head).sum(dim=(1, 3))
                    prod = diff[_MLP][l] * grads[L + l]  # (B, T or 1, width)
                    if M == 1:
                        mlps[:, l, 0] += prod.sum(dim=(1, 2))
                    else:
                        mlps[:, l] += prod.sum(dim=1)
            del store, hidden, grads, ld, prod
        scores = torch.cat([heads.reshape(B, -1), mlps.reshape(B, -1)], dim=1)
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
        """Learn a circuit by differentiable masking (subnetwork probing /
        edge-pruning style) and return the final mask logits ``(N,)`` float32.

        Each unit ``u`` has a logit ``log_alpha_u``.  A training step draws a
        mini-batch of prompts and, independently for every prompt and unit, a
        hard-concrete gate (Louizos et al., 2018; temperature
        ``HC_TEMPERATURE = 2/3``, stretch limits ``HC_LOW = -0.1`` and
        ``HC_HIGH = 1.1``)

            ``s = sigmoid((log u - log(1 - u) + log_alpha) / beta)``,
            ``m = clip(s * (HC_HIGH - HC_LOW) + HC_LOW, 0, 1)``,  ``u ~ U(0, 1)``,

        runs the model patched with ``m`` (``activation <- m * clean + (1 - m)
        * corrupt``) and minimises

            ``mean KL(clean || masked) + lam * mean_u P(m_u != 0)``,

        where ``P(m_u != 0) = sigmoid(log_alpha_u - beta * log(-HC_LOW /
        HC_HIGH))`` is the expected fraction of units kept (the relaxed L0
        penalty), with Adam on the logits only.  The model is frozen.

        A unit is in the learned circuit iff its deterministic test-time gate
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

        If the prompts fit into ``retain_bytes`` their clean log-probabilities
        and corrupted activations are computed once and reused in every epoch;
        otherwise they are recomputed for every mini-batch.
        """
        self._check_open()
        U = self.units
        data = _as_batch_list(batches)
        if not data or sum(r.n for r in data) == 0:
            raise ValueError("learn_mask needs at least one prompt")
        rng = np.random.default_rng(seed)
        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(seed))
        log_alpha = torch.full(
            (U.N,), float(init_logit), device=self.device, dtype=self.dtype, requires_grad=True
        )
        opt = torch.optim.Adam([log_alpha], lr=lr)
        shift = HC_TEMPERATURE * math.log(-HC_LOW / HC_HIGH)
        retain = sum(self._cache_bytes(r.T, False) * r.n for r in data) <= self.retain_bytes
        stores: list = [None] * len(data)  # per batch: (tokens, clean log-probs, cache)
        queue: list = []
        try:
            for step in range(int(steps)):
                if not queue:
                    queue = _minibatches([r.n for r in data], int(batch_size), rng)
                bi, idx = queue.pop()
                if retain:
                    if stores[bi] is None:
                        stores[bi] = self._reference_runs(data[bi])
                    tok_all, logp_all, cache_all = stores[bi]
                    rows_idx = torch.from_numpy(idx).to(self.device)
                    tok = tok_all.index_select(0, rows_idx)
                    logp = logp_all.index_select(0, rows_idx)
                    self._cache = cache_all.take(rows_idx)
                else:
                    sub = data[bi].take(idx)
                    tok = self._tokens(sub.tokens)
                    with torch.no_grad():
                        logp = F.log_softmax(self._forward(tok), dim=-1)
                    self.cache_corrupt(sub.tokens_corrupt)
                u = torch.rand((tok.shape[0], U.N), generator=gen, dtype=torch.float32)
                u = u.clamp_(1e-6, 1.0 - 1e-6)
                noise = (torch.log(u) - torch.log1p(-u)).to(device=self.device, dtype=self.dtype)
                with torch.enable_grad():
                    s = torch.sigmoid((noise + log_alpha) / HC_TEMPERATURE)
                    m = (s * (HC_HIGH - HC_LOW) + HC_LOW).clamp(0.0, 1.0)
                    logits = self._run_patched(tok, self._plan_tensor(m))
                    kl = self._kl_rows(logp, logits).mean()
                    kept = torch.sigmoid(log_alpha - shift).mean()
                    loss = kl + lam * kept
                    (grad,) = torch.autograd.grad(loss, log_alpha)
                log_alpha.grad = grad
                opt.step()
                if history is not None:
                    history.append(
                        {
                            "step": step,
                            "loss": float(loss.detach()),
                            "kl": float(kl.detach()),
                            "kept": float(kept.detach()),
                        }
                    )
                del logits, kl, kept, loss, grad, m, s, noise, logp
        finally:
            del stores
            self.clear_cache()
            self._release()
        return log_alpha.detach().cpu().numpy().astype(np.float32)

    mask_from_logits = staticmethod(mask_from_logits)

    def _reference_runs(self, rows: _Rows):
        """Clean log-probabilities ``(n, V)`` and corrupted unit activations of
        all prompts of a batch, computed in budget-sized chunks."""
        tok = self._tokens(rows.tokens)
        tok_corrupt = self._tokens(rows.tokens_corrupt)
        B = self._forward_rows_for(rows.T)
        logps, caches = [], []
        with torch.no_grad():
            for s0 in range(0, rows.n, B):
                logps.append(F.log_softmax(self._forward(tok[s0 : s0 + B]), dim=-1))
                caches.append(self._capture_run(tok_corrupt[s0 : s0 + B])[0])
        return tok, torch.cat(logps, dim=0), _Cache.cat(caches)

    # -- ACDC --------------------------------------------------------------------

    def _prepare(self, data: List[_Rows]) -> Tuple[List[_Prepared], bool]:
        """Split the prompts into forward-pass chunks on the device and decide
        whether their clean log-probabilities and corrupted activations can be
        kept between evaluations (``retain_bytes``)."""
        chunks: List[_Prepared] = []
        total = 0
        for rows in data:
            if rows.n == 0:
                continue
            total += self._cache_bytes(rows.T, True) * rows.n
            B = self._forward_rows_for(rows.T)
            for s0 in range(0, rows.n, B):
                sub = rows.take(slice(s0, s0 + B))
                chunks.append(_Prepared(self._tokens(sub.tokens), self._tokens(sub.tokens_corrupt)))
        return chunks, total <= self.retain_bytes

    def _mean_kl(self, chunks: List[_Prepared], retain: bool, mask: np.ndarray) -> float:
        """Mean over all prepared prompts of ``KL(clean || patched)`` for one
        boolean circuit ``mask`` ``(N,)``.

        Blocks before the first one that contains a removed unit are not
        re-run: their output is the clean residual stream, which is kept (or
        recomputed) per chunk.
        """
        U = self.units
        removed_layers = U.layer_of()[~mask]
        start = int(removed_layers.min()) if removed_layers.size else U.L - 1
        plan = self._plan_circuits(mask[None, :])
        per_row = []
        with torch.no_grad():
            for ch in chunks:
                if ch.logp is None or ch.hidden_layer != start:
                    hidden = self._run_blocks(self._embed(ch.tok), 0, start)
                    if ch.logp is None:
                        logits = self._unembed_last(self._run_blocks(hidden, start))
                        ch.logp = F.log_softmax(logits, dim=-1)
                    ch.hidden, ch.hidden_layer = hidden, start
                if ch.cache is None:
                    ch.cache, _ = self._capture_run(ch.tok_corrupt)
                self._cache = ch.cache
                out = self._run_patched(ch.tok, plan, start=start, hidden=ch.hidden)
                per_row.append(self._kl_rows(ch.logp, out))
                self.clear_cache()
                if not retain:
                    ch.logp = ch.cache = ch.hidden = None
                    ch.hidden_layer = -1
            # one transfer per evaluation; the mean is taken in float64
            kl = torch.cat(per_row).cpu().double()
        return float(kl.mean())

    def acdc_order(self, order="reverse") -> np.ndarray:
        """The sequence of unit indices visited by :meth:`acdc_sweep`.

        ``"reverse"``: from the last layer to the first; within a layer the MLP
        unit(s) first (they are computed after the attention heads), then the
        heads from ``H - 1`` down to 0 -- the exact reverse of the order in
        which the units are computed.  ``"forward"``: the opposite.  An integer
        array is used as given (it need not cover all units).
        """
        U = self.units
        if isinstance(order, str):
            if order not in ("reverse", "forward"):
                raise ValueError(f"unknown order {order!r}")
            seq = []
            for l in range(U.L):
                seq.extend(U.head(l, h) for h in range(U.H))
                seq.extend(U.mlp(l, j) for j in range(U.M))
            seq = np.asarray(seq, dtype=np.int64)
            return seq[::-1].copy() if order == "reverse" else seq
        seq = np.asarray(order, dtype=np.int64).reshape(-1)
        if seq.size and (seq.min() < 0 or seq.max() >= U.N):
            raise ValueError("unit index out of range in order")
        return seq

    def acdc_sweep(
        self, batches, tau: float, order="reverse", trace: Optional[list] = None
    ) -> np.ndarray:
        """Node-level ACDC; returns the boolean vector ``(N,)`` of kept units.

        Start from the full circuit (all units).  Visit the units in ``order``
        (default: from the last layer to the first, see :meth:`acdc_order`).
        For each unit, tentatively remove it and compute the mean over all
        given prompts of ``KL(clean || patched)``; the removal is kept iff the
        KL increased by less than ``tau`` relative to the current circuit
        (``KL_new - KL_current < tau``), in which case ``KL_current`` becomes
        ``KL_new``; otherwise the unit is put back.

        Only available for granularity ``"layer"`` (one evaluation of the whole
        prompt set per unit).

        ``trace``: optional list; one dict per visited unit with ``unit``,
        ``kl`` (mean KL with the unit removed), ``increase`` (``kl`` minus the
        KL of the current circuit) and ``removed`` is appended.
        """
        self._check_open()
        U = self.units
        if U.granularity != "layer":
            raise ValueError(
                "acdc_sweep needs one evaluation of the prompt set per unit and is only "
                "available for granularity 'layer'"
            )
        seq = self.acdc_order(order)
        data = _as_batch_list(batches)
        chunks, retain = self._prepare(data)
        if not chunks:
            raise ValueError("acdc_sweep needs at least one prompt")
        keep = np.ones(U.N, dtype=bool)
        try:
            current = self._mean_kl(chunks, retain, keep)
            for u in seq:
                if not keep[u]:
                    continue
                keep[u] = False
                new = self._mean_kl(chunks, retain, keep)
                removed = bool(new - current < tau)
                if trace is not None:
                    trace.append(
                        {"unit": int(u), "kl": new, "increase": new - current, "removed": removed}
                    )
                if removed:
                    current = new
                else:
                    keep[u] = True
        finally:
            del chunks
            self.clear_cache()
            self._release()
        return keep


# ---------------------------------------------------------------------------
# module-level helpers
# ---------------------------------------------------------------------------


def _bool_masks(masks, N: int) -> np.ndarray:
    """Validate circuits: ``(K, N)`` (or ``(N,)``) -> boolean ``(K, N)``."""
    if isinstance(masks, torch.Tensor):
        masks = masks.detach().cpu().numpy()
    masks = np.asarray(masks)
    if masks.ndim == 1:
        masks = masks[None, :]
    if masks.ndim != 2 or masks.shape[1] != N:
        raise ValueError(f"masks must have shape (K, {N}), got {masks.shape}")
    if masks.dtype != np.bool_:
        if not np.isin(masks, (0, 1)).all():
            raise ValueError("circuit masks must be boolean (or contain only 0 and 1)")
        masks = masks.astype(bool)
    return masks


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


def evaluate_circuits(patcher: LMPatcher, batches, masks, batch_size: int = 64) -> dict:
    """Score ``K`` circuits on every prompt of several batches.

    Calls :meth:`LMPatcher.score_circuits` on at most ``batch_size`` prompts at
    a time and concatenates the results over all batches, in order.  Returns
    the keys of ``score_circuits`` (``"ld"``, ``"agree"``, ``"top1"``, ``"kl"``
    of shape ``(n, K)``; ``"ld_full"``, ``"ld_empty"`` of shape ``(n,)``) plus
    ``"template_index"`` ``(n,)`` int64, the ``template_index`` of the batch
    each prompt came from.
    """
    masks = _bool_masks(masks, patcher.units.N)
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
    out["template_index"] = np.concatenate(template) if template else np.zeros(0, dtype=np.int64)
    return out


def attribution_scores(
    patcher: LMPatcher, batches, method: str = "atp", steps: int = 5, batch_size: int = 64
) -> np.ndarray:
    """Per-instance attributions ``(n, N)`` float32 of all prompts of several
    batches, concatenated in order (see :meth:`LMPatcher.attribution`)."""
    parts = []
    for rows in _as_batch_list(batches):
        for s0 in range(0, rows.n, int(batch_size)):
            parts.append(
                patcher.attribution(rows.take(slice(s0, s0 + int(batch_size))), method, steps)
            )
    if not parts:
        return np.zeros((0, patcher.units.N), dtype=np.float32)
    return np.concatenate(parts, axis=0)


def top_k_masks(scores, ks) -> np.ndarray:
    """Circuits made of the highest-attribution units.

    ``scores`` is ``(n, N)`` (per-instance attributions; their mean over
    instances is used) or ``(N,)``.  For each ``k`` in ``ks`` the circuit
    contains the ``k`` units with the largest *absolute mean* attribution (ties
    are broken in favour of the smaller unit index, so the circuits are
    nested).  Returns a boolean array ``(len(ks), N)``.
    """
    s = np.asarray(scores, dtype=np.float64)
    if s.ndim == 2:
        s = s.mean(axis=0)
    elif s.ndim != 1:
        raise ValueError(f"scores must be (n, N) or (N,), got shape {s.shape}")
    N = s.shape[0]
    order = np.argsort(-np.abs(s), kind="stable")
    ks = np.atleast_1d(np.asarray(ks))
    out = np.zeros((ks.shape[0], N), dtype=bool)
    for i, k in enumerate(ks):
        k = int(k)
        if k < 0:
            raise ValueError("k must be non-negative")
        out[i, order[: min(k, N)]] = True
    return out


def faithfulness_summary(res: dict) -> dict:
    """Per-circuit summary of a result of :func:`evaluate_circuits` (or of
    :meth:`LMPatcher.score_circuits`).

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
