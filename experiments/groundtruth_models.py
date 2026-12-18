"""Ground-truth suite: tiny transformers in which the faithfulness of EVERY circuit is known.

The structural procedures of the paper -- a confidence set for the best circuit
of a class, verdicts that a component is "necessary" or "replaceable" -- make
statements whose truth cannot be read off a language model, because nobody knows
the faithfulness of every circuit of GPT-2.  Here the truth is known by
exhaustive enumeration.  Every model is an attention-only decoder transformer
with 2 layers x 5 heads = 10 heads, so it has 2**10 = 1,024 head subsets, and
every subset is scored on one fixed pool of inputs.  The pool is then treated as
the population, so the faithfulness of every circuit is known without error.

Models (``results/groundtruth/<name>.npz``, ``<name>.json``, ``<name>_truth.json``)

  gt_single         the induction task of the first version
                    (``psf.tasks.InductionTask``), ordinary training with
                    ``psf.training.train_induction``.
  gt_redundant_s<i> the same task trained with HEAD DROPOUT.  In every training
                    step each head's output (hook ``z.<l>``) is replaced,
                    independently with probability 0.3, by its batch mean (or by
                    zeros), so that the network has to learn backup heads.  One
                    model per training seed ``i``.
  gt_mixture        a 50/50 mixture of two sub-tasks that are announced by a flag
                    token in position 0 and need different maps from the token
                    found to the token written (:class:`FlaggedMixtureTask`,
                    ``alt="perm"``).
  gt_indispensable  (extra) the flag task whose second sub-task copies the
                    previous token (``alt="prev"``), ordinary training.  The
                    task needs a composition of the two layers, which leaves
                    little room for backups.
  gt_pairs          (extra) the same flag task trained with SINGLE-HEAD dropout:
                    in each training example at most one head, drawn uniformly,
                    is replaced by its batch mean.  The network must survive the
                    loss of any one head and is never asked to survive the loss
                    of two.

Whether a model shows the regime it was built for is decided by the enumeration,
not by the recipe; the verdicts are in ``results/groundtruth/README.md``.

Scoring (the same for every model).  A circuit is a subset of the 10 heads.
Every head outside the circuit is mean-ablated: its output ``z`` is replaced, at
every position, by the mean of that head's output at that position over a
separate reference sample.  The ablation values are computed once and frozen, so
the score of an instance depends on that instance only.  For every pool instance
and every circuit we store

  all   (uint8)    1 iff the ablated model's arg-max token equals the FULL
                   model's arg-max token at every evaluated position;
  frac  (float32)  the fraction of evaluated positions at which it does;
  ld    (float16)  logit of the correct token minus the mean logit of the other
                   symbols of the block, averaged over evaluated positions.

Everything runs on the CPU (``--device cpu`` is the default; ``--threads``
sets the number of torch threads).

Usage::

    python experiments/groundtruth_models.py                 # everything that is missing
    python experiments/groundtruth_models.py --only gt_single
    python experiments/groundtruth_models.py --force         # retrain and rescore
    python experiments/groundtruth_models.py --report-only   # recompute summaries + README
    python experiments/groundtruth_models.py --verify        # re-check saved scores

The script is resumable: a model whose ``.npz`` and ``.json`` both exist is
skipped unless ``--force`` is given.  ``<name>_truth.json`` holds the enumerated
truths in a compact form: the exact mean of every subset, the best subset and
the set of all subsets within 0.02 of it for each budget, the necessity value of
every head and every pair of heads at each budget, and the minimal sets of heads
whose removal costs more than 0.02.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform

# BLAS thread pools spin-wait; on a busy machine that can make a small mat-mul a
# thousand times slower than the single-threaded version.  Must happen before
# numpy is imported.
for _v in (
    "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_v, "1")
import sys
import time
from dataclasses import dataclass
from itertools import combinations
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from psf.interventions import (  # noqa: E402
    build_component_class,
    component_scores,
    mean_ablation_cache,
)
from psf.models import TinyConfig, TinyTransformer  # noqa: E402
from psf.tasks import InductionTask  # noqa: E402
from psf.training import TrainConfig, train_induction  # noqa: E402

N_LAYERS = 2
N_HEADS = 5
N_COMP = N_LAYERS * N_HEADS
HEAD_NAMES = [f"L{l}H{h}" for l in range(N_LAYERS) for h in range(N_HEADS)]
TOLS = (0.005, 0.01, 0.02)
EPS = 0.02  # tolerance of the paper for "epsilon-best" and "dispensable within epsilon"
REPORT_BUDGETS = (3, 5, 10)
MONO_TOL = 0.001
FORMAT_VERSION = 1
# Population means are ratios of integers, so a difference can equal a threshold
# exactly; floating point would then decide by rounding.  Every comparison with
# a threshold therefore uses this slack, and a difference of exactly the
# threshold counts as "within" (never as "above").
SLACK = 1e-9


def above(x, threshold: float = EPS):
    """``x`` exceeds the threshold by more than rounding error."""
    return x > threshold + SLACK

# integer codes that keep the random streams of different models and purposes apart
KIND_CODE = {"single": 1, "redundant": 2, "mixture": 3, "indispensable": 4, "pairs": 5}
PURPOSE = {"reference": 2, "pool": 3, "heldout": 4, "validation": 5, "dropout": 7}
FLAG_KINDS = ("mixture", "indispensable", "pairs")  # models trained on a flagged mixture
EXTRA_KINDS = ("indispensable", "pairs")  # not in the original specification


# ---------------------------------------------------------------------------
# tasks
# ---------------------------------------------------------------------------


class RepeatInduction(InductionTask):
    """The induction task of the first version, with the two accessors the
    scoring code needs.  Sampling, evaluated positions and targets are inherited
    unchanged from :class:`psf.tasks.InductionTask`."""

    n_subtasks = 1

    def subtask(self, toks: np.ndarray) -> np.ndarray:
        return np.zeros(toks.shape[0], dtype=np.int64)

    def candidates(self, toks: np.ndarray) -> np.ndarray:
        """The symbols the answer is chosen from: the block."""
        return toks[:, : self.block]

    def sample_balanced(self, n: int, rng: np.random.Generator) -> np.ndarray:
        return self.sample(n, rng)

    def describe(self) -> dict:
        return {
            "class": "psf.tasks.InductionTask",
            "n_symbols": self.n_symbols,
            "block": self.block,
            "seq_len": self.seq_len,
            "format": "[b_0 .. b_7, b_0 .. b_7], the 8 block symbols distinct, drawn "
                      "uniformly from 40 symbols",
            "target": "at positions 8..14 (the second copy) the next token of the sequence",
        }


@dataclass
class FlaggedMixtureTask:
    """A 50/50 mixture of two sub-tasks, announced by a flag token.

    Sequence ``[FLAG, b_0 .. b_{B-1}, b_0 .. b_{B-1}]`` of length ``2B + 1``: a
    flag followed by a block of ``B`` distinct symbols written twice.  Token
    ids: symbols ``0 .. n_symbols-1``, ``F1 = n_symbols``, ``F2 = n_symbols+1``.
    Predictions are evaluated at positions ``p = B+1 .. 2B-1`` (the second copy
    without its last token); position ``p`` holds ``b_j`` with ``j = p - B - 1``.

    sub-task 0 (flag F1), *induction*: the target is the token that followed the
        earlier occurrence of the current token, ``b_{j+1}`` -- the next token
        of the sequence, ``toks[p + 1]``, which also sits ``B - 1`` positions
        back.
    sub-task 1 (flag F2), selected by ``alt``:
        ``"perm"``   (default) the image of the induction target under a fixed
                     permutation of the symbols, ``sigma(b_{j+1})`` with
                     ``sigma(x) = (x + 1) mod n_symbols``.  The token to look at
                     is the same as in sub-task 0, but the map from the token
                     found to the token written differs.  In an attention-only
                     model that map is a product of OV circuits, which are
                     linear and fixed, and only attention patterns can depend on
                     the flag; a head that attends to the same place under both
                     flags writes the same thing under both.  So the two
                     sub-tasks cannot share one copying path, and the natural
                     solution puts them on different heads.  (Whether a trained
                     model does so is decided by the enumeration.)
        ``"prev"``   the token that PRECEDES the current one, ``toks[p - 1]``
                     (``b_{j-1}``; for ``j = 0`` the last symbol of the first
                     copy).  A look-back of one position instead of ``B - 1``.
        ``"first"``  the first symbol of the block, ``toks[1] = b_0``, at every
                     evaluated position (an absolute instead of a relative
                     position).
        ``"skip2"``  the token two steps ahead in the block, ``b_{j+2}``
                     (cyclically), ``toks[p - B + 2]``.
    """

    n_symbols: int = 40
    block: int = 8
    alt: str = "perm"

    n_subtasks = 2

    def __post_init__(self):
        if self.alt not in ("perm", "prev", "first", "skip2"):
            raise ValueError(f"unknown alternative sub-task {self.alt!r}")

    @property
    def n_vocab(self) -> int:
        return self.n_symbols + 2

    @property
    def seq_len(self) -> int:
        return 2 * self.block + 1

    @property
    def flags(self) -> tuple[int, int]:
        return (self.n_symbols, self.n_symbols + 1)

    def _build(self, sub: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        n = sub.shape[0]
        blk = rng.permuted(np.tile(np.arange(self.n_symbols), (n, 1)), axis=1)[:, : self.block]
        flag = self.n_symbols + sub
        return np.concatenate([flag[:, None], blk, blk], axis=1).astype(np.int64)

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """``n`` sequences; the sub-task of each is an independent fair coin."""
        return self._build(rng.integers(0, 2, n), rng)

    def sample_balanced(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """``n`` sequences with exactly ``n // 2`` of sub-task 1, in random order."""
        sub = np.zeros(n, dtype=np.int64)
        sub[: n // 2] = 1
        return self._build(rng.permutation(sub), rng)

    def subtask(self, toks: np.ndarray) -> np.ndarray:
        return (toks[:, 0] - self.n_symbols).astype(np.int64)

    def sigma(self, x: np.ndarray) -> np.ndarray:
        """The fixed permutation of the symbols used by ``alt="perm"``."""
        return (x + 1) % self.n_symbols

    def candidates(self, toks: np.ndarray) -> np.ndarray:
        """The 8 symbols the answer is chosen from: the block, or for sub-task 1
        of ``alt="perm"`` the images of the block symbols under ``sigma``."""
        blk = toks[:, 1 : 1 + self.block]
        if self.alt != "perm":
            return blk
        return np.where(self.subtask(toks)[:, None] == 0, blk, self.sigma(blk))

    def eval_positions(self) -> np.ndarray:
        return np.arange(self.block + 1, 2 * self.block)

    def targets(self, toks: np.ndarray) -> np.ndarray:
        pos = self.eval_positions()
        induction = toks[:, pos + 1]
        if self.alt == "perm":
            other = self.sigma(induction)
        elif self.alt == "prev":
            other = toks[:, pos - 1]
        elif self.alt == "first":
            other = np.repeat(toks[:, 1:2], len(pos), axis=1)
        else:  # skip2
            other = toks[:, pos - self.block + 2]
        return np.where(self.subtask(toks)[:, None] == 0, induction, other)

    def describe(self) -> dict:
        alt_text = {
            "perm": "sigma(toks[p+1]) with the fixed permutation sigma(x) = (x + 1) mod 40",
            "prev": "the token that precedes the current one, toks[p-1]",
            "first": "the first symbol of the block, toks[1], at every evaluated position",
            "skip2": "the token two steps ahead in the block, toks[p-6]",
        }[self.alt]
        return {
            "class": "FlaggedMixtureTask (experiments/groundtruth_models.py)",
            "n_symbols": self.n_symbols,
            "block": self.block,
            "seq_len": self.seq_len,
            "flag_tokens": list(self.flags),
            "alt": self.alt,
            "format": "[FLAG, b_0 .. b_7, b_0 .. b_7], the 8 block symbols distinct, drawn "
                      "uniformly from 40 symbols; FLAG is F1 (id 40) or F2 (id 41)",
            "target": "at positions 9..15: sub-task 0 (F1) the next token of the sequence, "
                      "toks[p+1]; sub-task 1 (F2) " + alt_text,
        }


# ---------------------------------------------------------------------------
# training
# ---------------------------------------------------------------------------


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def head_dropout_hooks(
    n_layers: int, n_heads: int, p: float, mode: str, fill: str, scope: str,
    rng: np.random.Generator,
) -> dict:
    """Hooks on ``z.<l>`` that replace head outputs during training.

    ``mode="independent"``: every head is replaced independently with
    probability ``p`` (so several heads are usually missing at once).
    ``mode="single"``: with probability ``p`` exactly ONE head, drawn uniformly
    from all layers, is replaced; two heads are never missing together.

    ``scope="example"``: a fresh draw for every example of the batch;
    ``scope="step"``: one draw for the whole batch.  ``fill="mean"`` substitutes
    the head's mean output over the batch at each position (detached, so it acts
    as a constant, like the mean ablation used for scoring); ``fill="zero"``
    substitutes zeros.
    """
    if (mode not in ("independent", "single") or fill not in ("mean", "zero")
            or scope not in ("example", "step")):
        raise ValueError((mode, fill, scope))
    state: dict = {}

    def hook(name: str, z: torch.Tensor) -> torch.Tensor:
        layer = int(name.split(".")[1])
        rows = z.shape[0] if scope == "example" else 1
        if mode == "independent":
            drop_np = rng.random((rows, n_heads)) < p
        else:
            if layer == 0:  # one draw per forward pass, shared by the layers
                on = rng.random(rows) < p
                which = rng.integers(0, n_layers * n_heads, rows)
                m = np.zeros((rows, n_layers * n_heads), dtype=bool)
                m[np.flatnonzero(on), which[on]] = True
                state["mask"] = m
            drop_np = np.ascontiguousarray(
                state["mask"][:, layer * n_heads : (layer + 1) * n_heads]
            )
        drop = torch.from_numpy(drop_np).to(z.device)
        if not bool(drop.any()):
            return z
        if fill == "mean":
            repl = z.detach().mean(dim=0, keepdim=True)
        else:
            repl = torch.zeros_like(z[:1])
        return torch.where(drop[:, None, :, None], repl, z)

    return {f"z.{l}": hook for l in range(n_layers)}


@torch.no_grad()
def predict(model, toks: np.ndarray, pos: np.ndarray, device, batch: int = 4096) -> np.ndarray:
    """Arg-max token of the unablated model at the evaluated positions, ``(n, P)``."""
    model.eval()
    pt = torch.tensor(pos, device=device, dtype=torch.long)
    out = []
    for s0 in range(0, toks.shape[0], batch):
        tt = torch.tensor(toks[s0 : s0 + batch], device=device)
        out.append(model(tt)[:, pt].argmax(dim=-1).cpu().numpy())
    return np.concatenate(out, axis=0)


def accuracy(task, pred: np.ndarray, toks: np.ndarray) -> dict:
    """Per-position and per-sequence accuracy, overall and by sub-task."""
    ok = pred == task.targets(toks)
    sub = task.subtask(toks)
    out = {
        "n": int(toks.shape[0]),
        "position": float(ok.mean()),
        "sequence": float(ok.all(axis=1).mean()),
    }
    if task.n_subtasks > 1:
        out["by_subtask"] = {
            str(s): {
                "n": int((sub == s).sum()),
                "position": float(ok[sub == s].mean()),
                "sequence": float(ok[sub == s].all(axis=1).mean()),
            }
            for s in range(task.n_subtasks)
        }
    return out


def train_with_hooks(
    task,
    cfg_model: TinyConfig,
    tc: TrainConfig,
    head_dropout: float = 0.0,
    mode: str = "independent",
    fill: str = "mean",
    scope: str = "example",
    val_toks: Optional[np.ndarray] = None,
    eval_every: int = 250,
    verbose: bool = True,
) -> tuple[TinyTransformer, dict]:
    """The training loop of ``psf.training.train_induction`` (same optimiser,
    warm-up, gradient clipping and loss) with two additions: optional head
    dropout through the model's hooks, and selection of the best checkpoint on a
    validation sample (accuracy of the model WITHOUT dropout; ties go to the
    later checkpoint).  Targets come from ``task.targets``."""
    device = torch.device(tc.device)
    torch.manual_seed(tc.seed)
    model = TinyTransformer(cfg_model).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=tc.lr, weight_decay=tc.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(1, tc.warmup))
    )
    rng = np.random.default_rng(tc.seed)
    rng_drop = np.random.default_rng([tc.seed, PURPOSE["dropout"]])
    pos_np = task.eval_positions()
    pos = torch.tensor(pos_np, device=device, dtype=torch.long)
    hooks = None
    if head_dropout > 0:
        hooks = head_dropout_hooks(
            cfg_model.n_layers, cfg_model.n_heads, head_dropout, mode, fill, scope, rng_drop
        )
    hist = {"step": [], "loss": [], "acc": [], "val_step": [], "val_position": [],
            "val_sequence": []}
    best = {"key": (-1.0, -1.0), "step": -1, "state": None}

    for step in range(tc.steps):
        toks = task.sample(tc.batch_size, rng)
        tt = torch.tensor(toks, device=device)
        tgt = torch.tensor(task.targets(toks), device=device)
        sel = model(tt, hooks)[:, pos]
        loss = F.cross_entropy(sel.reshape(-1, sel.shape[-1]), tgt.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        last = step == tc.steps - 1
        if step % tc.log_every == 0 or last:
            acc = (sel.argmax(-1) == tgt).float().mean().item()
            hist["step"].append(step)
            hist["loss"].append(float(loss.item()))
            hist["acc"].append(acc)
            if verbose:
                print(f"  step {step:5d}  loss {loss.item():.4f}  acc {acc:.4f}", flush=True)
        if val_toks is not None and ((step + 1) % eval_every == 0 or last):
            a = accuracy(task, predict(model, val_toks, pos_np, device), val_toks)
            hist["val_step"].append(step)
            hist["val_position"].append(a["position"])
            hist["val_sequence"].append(a["sequence"])
            key = (a["sequence"], a["position"])
            if key >= best["key"]:
                best = {"key": key, "step": step,
                        "state": {k: v.detach().clone() for k, v in model.state_dict().items()}}
            if verbose:
                print(f"  step {step:5d}  validation (no dropout): position "
                      f"{a['position']:.4f}  sequence {a['sequence']:.4f}", flush=True)
    if best["state"] is not None:
        model.load_state_dict(best["state"])
        hist["checkpoint_step"] = best["step"]
        hist["checkpoint_val_sequence"] = best["key"][0]
    return model, hist


# ---------------------------------------------------------------------------
# exhaustive scoring
# ---------------------------------------------------------------------------


def circuit_class():
    """All 1,024 head subsets, ordered by size and then lexicographically, with
    their membership matrix (columns L0H0..L0H4, L1H0..L1H4)."""
    circuits = build_component_class(N_LAYERS, N_HEADS, include_mlps=False, exhaustive=True)
    col = {(l, h): l * N_HEADS + h for l in range(N_LAYERS) for h in range(N_HEADS)}
    membership = np.zeros((len(circuits), N_COMP), dtype=bool)
    for i, c in enumerate(circuits):
        for lh in c.heads:
            membership[i, col[lh]] = True
    labels = np.array([c.label() for c in circuits])
    sizes = np.array([c.size for c in circuits], dtype=np.int32)
    return circuits, membership, sizes, labels


def subset_codes(membership: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``code[i]`` = bit mask of row ``i`` (bit ``j`` = column ``j``); ``row[code]``
    inverts it."""
    code = membership.astype(np.int64) @ (1 << np.arange(membership.shape[1], dtype=np.int64))
    row = np.full(1 << membership.shape[1], -1, dtype=np.int64)
    row[code] = np.arange(membership.shape[0])
    if (row < 0).any() or len(np.unique(code)) != membership.shape[0]:
        raise ValueError("the membership matrix does not enumerate the power set")
    return code, row


@torch.no_grad()
def score_all_subsets(
    model: TinyTransformer,
    toks: np.ndarray,
    targets: np.ndarray,
    blocks: np.ndarray,
    eval_pos: np.ndarray,
    membership: np.ndarray,
    abl: dict,
    device: torch.device,
    inst_chunk: int = 2000,
    want_ld: bool = True,
) -> dict:
    """Score every head subset of a 2-layer attention-only model on every instance.

    The result is the same as running the model once per circuit with the hooks
    of ``psf.interventions.component_scores`` (checked by :func:`crosscheck`),
    but the work is shared between circuits:

    stage 1  for each of the 2**H subsets ``a`` of layer-0 heads the model's own
             forward pass is run with the ``z.0`` hook mean-ablating the layer-0
             heads outside ``a``; the residual stream entering layer 1
             (``resid_pre.1``) and the layer-1 head outputs (``z.1``) are read;
    stage 2  for each of the 2**H subsets ``b`` of layer-1 heads the end of the
             forward pass is evaluated at the evaluated positions,
             ``W_U(ln_f(resid_pre.1 + b_O + sum_h (h in b ? z1_h : mean_h) W_O[h]))``,
             which is what the model computes after the ``z.1`` hook.

    The reference prediction is that of the full subset in this same
    computation, so the full subset agrees with it by construction; how often it
    differs from a plain forward pass without hooks is returned as a diagnostic.
    """
    cfg = model.cfg
    if cfg.n_layers != 2 or cfg.d_mlp:
        raise ValueError("the two-stage scorer needs a 2-layer attention-only model")
    model.eval()
    H = cfg.n_heads
    n, M, P = toks.shape[0], membership.shape[0], len(eval_pos)
    K = blocks.shape[1]
    _, row = subset_codes(membership)
    n_half = 1 << H
    full = n_half - 1
    bits = torch.tensor(
        [[(a >> h) & 1 for h in range(H)] for a in range(n_half)], dtype=torch.bool, device=device
    )  # (2^H, H): row a = which heads of a layer the mask a keeps
    pos = torch.tensor(eval_pos, device=device, dtype=torch.long)
    base0 = abl["z.0"]  # (T, H, dh)
    base1 = abl["z.1"][pos]  # (P, H, dh)
    blk1 = model.blocks[1]
    mean_contrib = torch.einsum("phd,hde->phe", base1, blk1.W_O)  # (P, H, d)
    keep1 = bits.to(mean_contrib.dtype)  # (2^H, H)

    count = np.zeros((n, M), dtype=np.uint8)
    ld = np.zeros((n, M), dtype=np.float32) if want_ld else None
    pred_full = np.zeros((n, P), dtype=np.int64)
    unhooked_mismatch = 0
    cols = np.array([[row[a | (b << H)] for b in range(n_half)] for a in range(n_half)])

    for s0 in range(0, n, inst_chunk):
        s1 = min(n, s0 + inst_chunk)
        B = s1 - s0
        tt = torch.tensor(toks[s0:s1], device=device)
        tg = torch.tensor(targets[s0:s1], device=device, dtype=torch.long)
        bk = torch.tensor(blocks[s0:s1], device=device, dtype=torch.long)
        ref_plain = model(tt)[:, pos].argmax(dim=-1)  # (B, P)
        ref = None
        for a in [full] + [x for x in range(n_half) if x != full]:
            store: dict = {}

            def z0_hook(name, z, keep=bits[a]):
                return torch.where(keep[None, None, :, None], z, base0[None])

            def reader(name, t):
                store[name] = t
                return t

            model(tt, {"z.0": z0_hook, "resid_pre.1": reader, "z.1": reader})
            x1 = store["resid_pre.1"][:, pos]  # (B, P, d)
            z1 = store["z.1"][:, pos]  # (B, P, H, dh)
            contrib = torch.einsum("bphd,hde->bphe", z1, blk1.W_O)  # (B, P, H, d)
            delta = contrib - mean_contrib[None]
            x_base = x1 + blk1.b_O + mean_contrib.sum(dim=1)[None]  # all layer-1 heads ablated
            x2 = x_base[:, :, None, :] + torch.einsum("bphe,mh->bpme", delta, keep1)
            logits = model.W_U(model.ln_f(x2))  # (B, P, 2^H, V)
            pred = logits.argmax(dim=-1)  # (B, P, 2^H)
            if ref is None:
                ref = pred[:, :, full].clone()
            agree = (pred == ref[:, :, None]).sum(dim=1)  # (B, 2^H)
            count[s0:s1, cols[a]] = agree.to(torch.uint8).cpu().numpy()
            if want_ld:
                lt = torch.gather(
                    logits, 3, tg[:, :, None, None].expand(B, P, n_half, 1)
                ).squeeze(-1)
                lb = torch.gather(
                    logits, 3, bk[:, None, None, :].expand(B, P, n_half, K)
                ).sum(dim=-1)
                ld[s0:s1, cols[a]] = ((K * lt - lb) / (K - 1)).mean(dim=1).cpu().numpy()
        pred_full[s0:s1] = ref.cpu().numpy()
        unhooked_mismatch += int((ref != ref_plain).sum().item())

    return {
        "count": count,
        "ld": ld,
        "pred_full": pred_full,
        "unhooked_mismatch": unhooked_mismatch,
    }


def distractors(blocks: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """``(n, P, K-1)``: for every evaluated position the block symbols other
    than the target (the natural competitors of the correct token)."""
    n, K = blocks.shape
    P = targets.shape[1]
    out = np.zeros((n, P, K - 1), dtype=np.int64)
    for p in range(P):
        mask = blocks != targets[:, p : p + 1]
        if not (mask.sum(axis=1) == K - 1).all():
            raise ValueError("every target must be one of the block symbols")
        out[:, p] = blocks[mask].reshape(n, K - 1)
    return out


@torch.no_grad()
def crosscheck(
    model, toks, targets, blocks, eval_pos, circuits, abl, count, ld, rows, device,
) -> dict:
    """Compare stored scores with ``psf.interventions.component_scores`` -- the
    scoring code of the first version, one hooked forward pass per circuit -- on
    the instances ``rows`` and all circuits."""
    P = len(eval_pos)
    ref = component_scores(
        model, toks[rows], circuits, abl, eval_pos, targets[rows],
        distractors(blocks[rows], targets[rows]), device, batch_size=len(rows),
    )
    ref_count = np.rint(ref["agree"].astype(np.float64) * P).astype(np.int64)
    mine = count[rows].astype(np.int64)
    out = {
        "reference": "psf.interventions.component_scores",
        "n_instances": int(len(rows)),
        "n_circuits": int(len(circuits)),
        "n_entries": int(mine.size),
        "n_count_mismatch": int((ref_count != mine).sum()),
    }
    if ld is not None:
        out["max_abs_ld_diff"] = float(np.abs(ref["ld"] - ld[rows]).max())
    return out


# ---------------------------------------------------------------------------
# population facts (the pool is the population)
# ---------------------------------------------------------------------------


def _label(membership_row: np.ndarray) -> str:
    return "{" + ",".join(HEAD_NAMES[j] for j in np.flatnonzero(membership_row)) + "}"


def budget_table(theta: np.ndarray, sizes: np.ndarray, labels: np.ndarray, exact_one) -> list:
    """For each budget ``k``: the best subset of at most ``k`` heads (ties: fewest
    heads, then first in the enumeration) and how many subsets of at most ``k``
    heads are exactly perfect / tied with / within each tolerance of the best."""
    out = []
    for k in range(N_COMP + 1):
        idx = np.flatnonzero(sizes <= k)
        best = theta[idx].max()
        arg = idx[np.flatnonzero(theta[idx] == best)[0]]  # idx is sorted by size already
        rec = {
            "k": k,
            "n_subsets": int(len(idx)),
            "best": float(best),
            "argbest": str(labels[arg]),
            "argbest_size": int(sizes[arg]),
            "n_exact_one": int(exact_one[idx].sum()),
            "n_tied_with_best": int((theta[idx] == best).sum()),
        }
        for tol in TOLS:
            rec[f"n_within_{tol}"] = int((theta[idx] >= best - tol - SLACK).sum())
        out.append(rec)
    return out


def necessity_tables(theta: np.ndarray, membership: np.ndarray, sizes: np.ndarray):
    """``single[j, k]`` = (best over subsets of size <= k) - (best over subsets of
    size <= k without head j); ``pair[(i, j)][k]`` the same with both forbidden.

    The means are ratios of integers with a denominator far below 1e12, so the
    differences are rounded to 12 decimals: a difference of exactly 0.02 is then
    stored as 0.02 and not as 0.020000000000000018."""
    best = np.array([theta[sizes <= k].max() for k in range(N_COMP + 1)])
    single = np.zeros((N_COMP, N_COMP + 1))
    for j in range(N_COMP):
        for k in range(N_COMP + 1):
            single[j, k] = best[k] - theta[(sizes <= k) & ~membership[:, j]].max()
    pair = {}
    for i, j in combinations(range(N_COMP), 2):
        v = np.zeros(N_COMP + 1)
        for k in range(N_COMP + 1):
            v[k] = best[k] - theta[(sizes <= k) & ~membership[:, i] & ~membership[:, j]].max()
        pair[(i, j)] = np.round(v, 12)
    return best, np.round(single, 12), pair


def monotonicity(theta: np.ndarray, membership: np.ndarray, tol: float = MONO_TOL) -> dict:
    """Over all pairs (c, c') with c' = c plus one head: how often is c' worse
    than c by more than ``tol``?"""
    code, row = subset_codes(membership)
    drops = []
    for j in range(N_COMP):
        lower = np.flatnonzero(~membership[:, j])
        upper = row[code[lower] | (1 << j)]
        drops.append(theta[lower] - theta[upper])
    drops = np.round(np.concatenate(drops), 12)
    return {
        "n_pairs": int(drops.size),
        "tolerance": tol,
        "n_violations": int(above(drops, tol).sum()),
        "fraction_violations": float(above(drops, tol).mean()),
        "max_drop": float(drops.max()),
        "n_any_decrease": int((drops > 0).sum()),
    }


def minimal_forbidden_sets(
    theta: np.ndarray, membership: np.ndarray, eps: float = EPS, limit: Optional[int] = 40
) -> dict:
    """The smallest sets of heads whose joint removal costs more than ``eps``.

    ``loss(F)`` = (best over all subsets) - (best over subsets disjoint from F).
    A set is *minimal* if ``loss(F) > eps`` and no proper subset has that
    property.  Size 1 = an indispensable head; size 2 = a pair of mutual
    backups; and so on.  These are the true *cut sets* of the model at tolerance
    ``eps``: a set of heads is a cut set iff it contains a minimal one."""
    code, row = subset_codes(membership)
    n_codes = 1 << N_COMP
    g = np.empty(n_codes)
    g[code] = theta  # g[mask] = theta of the subset with that bit mask
    for j in range(N_COMP):  # g[mask] = max over sub-masks
        has = np.flatnonzero((np.arange(n_codes) >> j) & 1)
        g[has] = np.maximum(g[has], g[has ^ (1 << j)])
    best = g[n_codes - 1]
    loss = np.round(best - g[(n_codes - 1) ^ np.arange(n_codes)], 12)  # indexed by mask of F
    hit = above(loss, eps)
    minimal = []
    for f in range(1, n_codes):
        if not hit[f]:
            continue
        if any(hit[f ^ (1 << j)] for j in range(N_COMP) if (f >> j) & 1):
            continue
        minimal.append(f)
    by_size: dict = {}
    for f in minimal:
        by_size.setdefault(bin(f).count("1"), []).append(f)
    listed = []
    for size in sorted(by_size):
        for f in sorted(by_size[size], key=lambda f: -loss[f]):
            listed.append({
                "heads": [HEAD_NAMES[j] for j in range(N_COMP) if (f >> j) & 1],
                "loss": float(loss[f]),
            })
    return {
        "eps": eps,
        "min_size": (min(by_size) if by_size else None),
        "n_by_size": {str(s): len(v) for s, v in sorted(by_size.items())},
        "sets": (listed if limit is None else listed[:limit]),
        "n_sets": len(minimal),
    }


def score_summary(theta, exact_one, membership, sizes, labels) -> dict:
    best, single, pair = necessity_tables(theta, membership, sizes)
    budgets = budget_table(theta, sizes, labels, exact_one)
    nec = {}
    for k in REPORT_BUDGETS:
        heads = [(HEAD_NAMES[j], float(single[j, k])) for j in range(N_COMP)
                 if above(single[j, k])]
        pairs_all = [
            (f"{HEAD_NAMES[i]}+{HEAD_NAMES[j]}", float(v[k]))
            for (i, j), v in pair.items() if above(v[k])
        ]
        pairs_new = [
            (f"{HEAD_NAMES[i]}+{HEAD_NAMES[j]}", float(v[k]))
            for (i, j), v in pair.items()
            if above(v[k]) and not above(single[i, k]) and not above(single[j, k])
        ]
        nec[str(k)] = {
            "heads": sorted(heads, key=lambda t: -t[1]),
            "n_pairs": len(pairs_all),
            "pairs": sorted(pairs_all, key=lambda t: -t[1]),
            "pairs_without_a_necessary_head": sorted(pairs_new, key=lambda t: -t[1]),
        }
    full = int(np.flatnonzero(sizes == N_COMP)[0])
    empty = int(np.flatnonzero(sizes == 0)[0])
    k_eps = next(k for k in range(N_COMP + 1) if best[k] >= best[N_COMP] - EPS - SLACK)
    return {
        "theta_full": float(theta[full]),
        "theta_empty": float(theta[empty]),
        "n_exact_one": int(exact_one.sum()),
        "smallest_budget_within_eps_of_best": int(k_eps),
        "budget": budgets,
        "necessity_single": {HEAD_NAMES[j]: [float(x) for x in single[j]] for j in range(N_COMP)},
        "necessity_pair": {
            f"{HEAD_NAMES[i]}+{HEAD_NAMES[j]}": [float(x) for x in v] for (i, j), v in pair.items()
        },
        "necessity_above_eps": nec,
        "monotonicity": monotonicity(theta, membership),
        "minimal_forbidden_sets": minimal_forbidden_sets(theta, membership),
    }


def population_summary(count, n_eval, membership, sizes, labels, subtask) -> dict:
    """Every fact reported in the README, computed from the pool as population."""
    n = count.shape[0]
    count = count.astype(np.int64)
    all_sum = (count == n_eval).sum(axis=0)
    exact_one = all_sum == n
    out = {
        "all": score_summary(all_sum / n, exact_one, membership, sizes, labels),
        "frac": score_summary(count.sum(axis=0) / (n * n_eval), exact_one, membership, sizes,
                              labels),
    }
    subs = np.unique(subtask)
    if len(subs) > 1:
        per = {}
        th = {}
        for s in subs:
            m = subtask == s
            cs = count[m]
            a_sum = (cs == n_eval).sum(axis=0)
            th[int(s)] = {"all": a_sum / m.sum(), "frac": cs.sum(axis=0) / (m.sum() * n_eval)}
            per[str(int(s))] = {
                "n": int(m.sum()),
                "all": score_summary(th[int(s)]["all"], a_sum == m.sum(), membership, sizes,
                                     labels),
                "frac": score_summary(th[int(s)]["frac"], a_sum == m.sum(), membership, sizes,
                                      labels),
            }
        out["subtasks"] = per
        out["subtask_contrast"] = subtask_contrast(th, membership, sizes, labels, per)
    return out


def truth_for_score(successes: np.ndarray, denom: int, membership, sizes, labels) -> dict:
    """The enumerated truths for one score on one population.

    ``successes[c] / denom`` is the exact population mean of subset ``c`` (for
    ``all``: the number of instances on which it agrees with the full model at
    every evaluated position, over the number of instances; for ``frac``: the
    number of agreeing positions over the number of positions)."""
    theta = successes / denom
    _, single, pair = necessity_tables(theta, membership, sizes)
    budget = []
    for k in range(1, N_COMP + 1):
        idx = np.flatnonzero(sizes <= k)
        best = theta[idx].max()
        tied = idx[theta[idx] == best]
        within = idx[theta[idx] >= best - EPS - SLACK]
        budget.append({
            "k": k,
            "best_row": int(tied[0]),
            "best": str(labels[tied[0]]),
            "best_theta": float(best),
            "maximiser_rows": [int(i) for i in tied],
            "within_eps_rows": [int(i) for i in within],
        })
    cuts = minimal_forbidden_sets(theta, membership, EPS, limit=None)
    return {
        "denominator": int(denom),
        "successes": [int(x) for x in successes],
        "theta": [float(x) for x in theta],
        "budget": budget,
        "necessity_single": {HEAD_NAMES[j]: [float(x) for x in single[j]] for j in range(N_COMP)},
        "necessity_pair": {
            f"{HEAD_NAMES[i]}+{HEAD_NAMES[j]}": [float(x) for x in v] for (i, j), v in pair.items()
        },
        "cut_sets_full_budget": cuts["sets"],
        "cut_set_sizes": cuts["n_by_size"],
    }


def enumerated_truth(name, count, n_eval, membership, sizes, labels, subtask) -> dict:
    """Everything a checker of structural claims needs, in one small file."""
    count = count.astype(np.int64)

    def both(rows) -> dict:
        c = count[rows]
        return {
            "all": truth_for_score((c == n_eval).sum(axis=0), c.shape[0], membership, sizes,
                                   labels),
            "frac": truth_for_score(c.sum(axis=0), c.shape[0] * n_eval, membership, sizes,
                                    labels),
        }

    out = {
        "name": name,
        "format_version": FORMAT_VERSION,
        "eps": EPS,
        "n_pool": int(count.shape[0]),
        "n_eval_positions": int(n_eval),
        "head_order": HEAD_NAMES,
        "labels": [str(x) for x in labels],
        "sizes": [int(x) for x in sizes],
        "conventions": {
            "rows": "indices into `labels` (the column order of the score arrays in the .npz)",
            "budget": "k = 1..10; 'budget k' means subsets of at most k heads; `best` is the "
                      "maximiser with the fewest heads (first in the enumeration); "
                      "`maximiser_rows` are all exact ties; `within_eps_rows` are all subsets "
                      "of at most k heads with theta >= best_theta - eps",
            "necessity": "lists are indexed by the budget k = 0..10: (best theta among subsets "
                         "of at most k heads) minus (the same without the head, or without "
                         "both heads of the pair)",
            "cut_sets_full_budget": "all minimal sets of heads F with (best theta) - (best "
                                    "theta among subsets disjoint from F) > eps; a set of heads "
                                    "is a cut set iff it contains one of these",
        },
        "scores": both(np.arange(count.shape[0])),
    }
    subs = np.unique(subtask)
    if len(subs) > 1:
        out["subtasks"] = {
            str(int(sv)): {"n": int((subtask == sv).sum()),
                           "scores": both(np.flatnonzero(subtask == sv))}
            for sv in subs
        }
    return out


def write_truth(out_dir: str, truth: dict) -> str:
    path = os.path.join(out_dir, truth["name"] + "_truth.json")
    with open(path, "w") as f:
        json.dump(truth, f, separators=(",", ":"))
    return path


def subtask_contrast(th: dict, membership, sizes, labels, per) -> dict:
    """How differently the two sub-populations of the mixture score the same circuits."""
    out = {}
    for score in ("all", "frac"):
        t0, t1 = th[0][score], th[1][score]
        rows = []
        for k in range(N_COMP + 1):
            idx = np.flatnonzero(sizes <= k)
            a0 = idx[np.flatnonzero(t0[idx] == t0[idx].max())[0]]
            a1 = idx[np.flatnonzero(t1[idx] == t1[idx].max())[0]]
            pooled = (t0 + t1) / 2.0  # exact when the pool is balanced; reported as such
            ap = idx[np.flatnonzero(pooled[idx] == pooled[idx].max())[0]]
            inter = int((membership[a0] & membership[a1]).sum())
            union = int((membership[a0] | membership[a1]).sum())
            rows.append({
                "k": k,
                "best_sub0": str(labels[a0]), "sub0_on_sub0": float(t0[a0]),
                "sub0_on_sub1": float(t1[a0]),
                "best_sub1": str(labels[a1]), "sub1_on_sub1": float(t1[a1]),
                "sub1_on_sub0": float(t0[a1]),
                "overlap": inter, "union": union,
                "jaccard": (inter / union if union else 1.0),
                "best_equal_weight": str(labels[ap]),
                "equal_weight_on_sub0": float(t0[ap]), "equal_weight_on_sub1": float(t1[ap]),
            })
        k0 = per["0"][score]["smallest_budget_within_eps_of_best"]
        k1 = per["1"][score]["smallest_budget_within_eps_of_best"]
        c0 = np.flatnonzero(labels == per["0"][score]["budget"][k0]["argbest"])[0]
        c1 = np.flatnonzero(labels == per["1"][score]["budget"][k1]["argbest"])[0]
        inter = membership[c0] & membership[c1]
        union = membership[c0] | membership[c1]
        nec0 = np.array([per["0"][score]["necessity_single"][h][N_COMP] for h in HEAD_NAMES])
        nec1 = np.array([per["1"][score]["necessity_single"][h][N_COMP] for h in HEAD_NAMES])
        gap = np.abs(t0 - t1)
        out[score] = {
            "by_budget": rows,
            "smallest_eps_sufficient": {
                "sub0": str(labels[c0]), "sub0_score_on_sub0": float(t0[c0]),
                "sub0_score_on_sub1": float(t1[c0]),
                "sub1": str(labels[c1]), "sub1_score_on_sub1": float(t1[c1]),
                "sub1_score_on_sub0": float(t0[c1]),
                "shared_heads": [HEAD_NAMES[j] for j in np.flatnonzero(inter)],
                "only_sub0": [HEAD_NAMES[j] for j in np.flatnonzero(membership[c0] & ~inter)],
                "only_sub1": [HEAD_NAMES[j] for j in np.flatnonzero(membership[c1] & ~inter)],
                "jaccard": float(inter.sum() / max(1, union.sum())),
            },
            "heads_necessary_k10": {
                "both": [HEAD_NAMES[j] for j in range(N_COMP)
                         if above(nec0[j]) and above(nec1[j])],
                "only_sub0": [HEAD_NAMES[j] for j in range(N_COMP)
                              if above(nec0[j]) and not above(nec1[j])],
                "only_sub1": [HEAD_NAMES[j] for j in range(N_COMP)
                              if above(nec1[j]) and not above(nec0[j])],
            },
            "n_circuits_gap_above": {
                str(t): int((gap > t).sum()) for t in (0.1, 0.5, 0.9)
            },
            "max_gap": float(gap.max()),
        }
    return out


def regime_verdict(kind: str, summary: dict) -> dict:
    """A mechanical statement of whether the model shows its intended regime
    (primary score ``all``, tolerance ``EPS``)."""
    s = summary["all"]
    nec10 = {h: v[N_COMP] for h, v in s["necessity_single"].items()}
    necessary = [h for h in HEAD_NAMES if above(nec10[h])]
    k_eps = s["smallest_budget_within_eps_of_best"]
    core = s["budget"][k_eps]["argbest"]
    core_heads = [h for h in core.strip("{}").split(",") if h]
    pairs = s["necessity_above_eps"][str(N_COMP)]["pairs_without_a_necessary_head"]
    mfs = s["minimal_forbidden_sets"]
    facts = {
        "smallest_eps_sufficient_circuit": core,
        "its_size": k_eps,
        "n_subsets_within_eps_at_that_budget": s["budget"][k_eps][f"n_within_{EPS}"],
        "heads_necessary_at_k10": necessary,
        "pairs_necessary_at_k10_without_a_necessary_head": [p for p, _ in pairs],
        "smallest_forbidden_set_size": mfs["min_size"],
    }
    if kind == "single":
        inside = [h for h in core_heads if h in necessary]
        if core_heads and len(inside) == len(core_heads):
            verdict = "yes"
            text = (f"clear single mechanism: {core} is sufficient within {EPS} and each of "
                    f"its heads is indispensable (necessity > {EPS} with all other heads "
                    f"available), so every circuit within {EPS} of the best contains it")
        elif inside:
            verdict = "partly"
            text = (f"{core} is sufficient within {EPS}, but only {', '.join(inside)} "
                    f"of its heads are indispensable; the others can be replaced")
        else:
            verdict = "no"
            text = (f"no head is indispensable: {core} is sufficient within {EPS} but "
                    f"every one of its heads can be replaced by other heads")
    elif kind == "redundant":
        if necessary:
            verdict = "no"
            text = ("head dropout did not remove every indispensable head: "
                    + ", ".join(necessary) + f" have necessity > {EPS} at k = 10")
        elif pairs:
            verdict = "yes"
            text = (f"no single head is indispensable, and {len(pairs)} pairs of heads are "
                    f"jointly necessary (necessity > {EPS} at k = 10)")
        else:
            verdict = "redundant beyond pairs"
            text = (f"no single head and no pair of heads is necessary at k = 10; the smallest "
                    f"set of heads whose removal costs more than {EPS} has "
                    f"{mfs['min_size']} heads")
    elif kind == "indispensable":
        unique = [r["k"] for r in s["budget"][1:] if r["n_tied_with_best"] == 1]
        alone = [r["k"] for r in s["budget"][1:] if r[f"n_within_{EPS}"] == 1]
        facts["budgets_with_a_unique_best_subset"] = unique
        facts["budgets_where_no_other_subset_is_within_eps"] = alone
        vals = ", ".join(f"{h} {nec10[h]:.3f}" for h in necessary)
        if necessary:
            verdict = "yes"
            text = (f"{len(necessary)} heads are indispensable (necessity at k = 10: {vals}); "
                    f"the best subset is unique at budgets "
                    f"{', '.join(map(str, unique)) or 'none'} and no other subset is within "
                    f"{EPS} of it at budgets {', '.join(map(str, alone)) or 'none'}")
        else:
            verdict = "no"
            text = "no head is indispensable (necessity at k = 10 is at most 0.02 for every head)"
    elif kind == "pairs":
        n2 = mfs["n_by_size"].get("2", 0)
        if necessary:
            verdict = "no"
            text = ("single-head dropout did not give every head a backup: "
                    + ", ".join(f"{h} {nec10[h]:.3f}" for h in necessary)
                    + f" still have necessity > {EPS} at k = 10; {len(pairs)} pairs of other "
                      f"heads are jointly necessary")
        elif pairs:
            verdict = "yes"
            text = (f"no single head is indispensable (largest necessity at k = 10: "
                    f"{max(nec10.values()):.4f}) and {n2} pairs of heads are jointly necessary "
                    f"(necessity > {EPS} at k = 10): "
                    + ", ".join(f"{p} {v:.3f}" for p, v in pairs))
        else:
            verdict = "redundant beyond pairs"
            text = (f"no single head and no pair of heads is necessary at k = 10; the smallest "
                    f"set of heads whose removal costs more than {EPS} has "
                    f"{mfs['min_size']} heads")
    else:
        c = summary["subtask_contrast"]["all"]
        se = c["smallest_eps_sufficient"]
        hn = c["heads_necessary_k10"]
        facts.update({
            "smallest_eps_sufficient_sub0": se["sub0"],
            "smallest_eps_sufficient_sub1": se["sub1"],
            "shared_heads": se["shared_heads"],
            "sub0_circuit_on_sub1": se["sub0_score_on_sub1"],
            "sub1_circuit_on_sub0": se["sub1_score_on_sub0"],
            "heads_necessary_only_for_sub0": hn["only_sub0"],
            "heads_necessary_only_for_sub1": hn["only_sub1"],
            "heads_necessary_for_both": hn["both"],
            "n_circuits_with_subtask_gap_above_0.5": c["n_circuits_gap_above"]["0.5"],
        })
        if hn["only_sub0"] and hn["only_sub1"]:
            verdict = "yes"
        elif hn["only_sub0"] or hn["only_sub1"] or se["sub0"] != se["sub1"]:
            verdict = "partly"
        else:
            verdict = "no"
        text = (f"sub-task 0 needs {se['sub0']} and sub-task 1 needs {se['sub1']} (smallest "
                f"circuits within {EPS} of perfect on their own sub-task; shared heads: "
                f"{', '.join(se['shared_heads']) or 'none'}); the first scores "
                f"{se['sub0_score_on_sub1']:.3f} on sub-task 1 and the second "
                f"{se['sub1_score_on_sub0']:.3f} on sub-task 0; heads indispensable only for "
                f"sub-task 0: {', '.join(hn['only_sub0']) or 'none'}; only for sub-task 1: "
                f"{', '.join(hn['only_sub1']) or 'none'}; for both: "
                f"{', '.join(hn['both']) or 'none'}")
    return {"intended_regime_shown": verdict, "statement": text, "facts": facts}


# ---------------------------------------------------------------------------
# one model: train, score, save
# ---------------------------------------------------------------------------


@dataclass
class Spec:
    name: str
    kind: str  # single | redundant | mixture | indispensable | pairs
    seed: int  # replicate index given on the command line
    steps: int


def build_specs(args) -> list[Spec]:
    specs = [Spec("gt_single", "single", args.seed_single, args.steps_single)]
    for s in args.seeds_redundant:
        specs.append(Spec(f"gt_redundant_s{s}", "redundant", s, args.steps_redundant))
    specs.append(Spec("gt_mixture", "mixture", args.seed_mixture, args.steps_mixture))
    # the two extra models
    specs.append(Spec("gt_indispensable", "indispensable", args.seed_indispensable,
                      args.steps_flag))
    specs.append(Spec("gt_pairs", "pairs", args.seed_pairs, args.steps_flag))
    return specs


def data_rng(args, spec: Spec, purpose: str) -> np.random.Generator:
    return np.random.default_rng(
        [args.data_seed, PURPOSE[purpose], KIND_CODE[spec.kind], spec.seed]
    )


def make_task(args, spec: Spec):
    if spec.kind == "mixture":
        return FlaggedMixtureTask(n_symbols=40, block=8, alt=args.mixture_alt)
    if spec.kind in ("indispensable", "pairs"):
        return FlaggedMixtureTask(n_symbols=40, block=8, alt=args.flag_alt)
    return RepeatInduction(n_symbols=40, block=8)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def model_from_npz(z, device) -> tuple[TinyTransformer, dict]:
    """Rebuild the model and its frozen ablation values from a saved ``.npz``."""
    cfg = TinyConfig(**json.loads(str(z["model_cfg"])))
    model = TinyTransformer(cfg)
    state = {k[len("w::"):]: torch.tensor(z[k]) for k in z.files if k.startswith("w::")}
    model.load_state_dict(state)
    model = model.to(device).eval()
    abl = {f"z.{l}": torch.tensor(z[f"abl_z{l}"], device=device) for l in range(cfg.n_layers)}
    return model, abl


def run_model(args, spec: Spec, device: torch.device) -> dict:
    t_start = time.time()
    task = make_task(args, spec)
    cfg = TinyConfig(
        n_vocab=task.n_vocab, n_ctx=task.seq_len, d_model=args.d_model,
        n_layers=N_LAYERS, n_heads=N_HEADS, d_mlp=None,
    )
    train_seed = 1000 * KIND_CODE[spec.kind] + spec.seed
    tc = TrainConfig(
        steps=spec.steps, batch_size=args.batch, lr=args.lr, seed=train_seed,
        log_every=250, device=str(device),
    )
    pos = task.eval_positions()
    print(f"\n[{spec.name}] {spec.kind}; d_model={cfg.d_model}, {N_LAYERS}x{N_HEADS} heads, "
          f"{spec.steps} steps, train seed {train_seed}, device {device}", flush=True)

    # ---- training -------------------------------------------------------
    t0 = time.time()
    training = {
        "steps": tc.steps, "batch_size": tc.batch_size, "lr": tc.lr,
        "weight_decay": tc.weight_decay, "warmup": tc.warmup, "grad_clip": 1.0,
        "optimizer": "AdamW", "seed": train_seed, "replicate_seed": spec.seed,
    }
    if spec.kind == "single":
        model, hist = train_induction(task, cfg, tc)
        training["loop"] = "psf.training.train_induction"
        training["head_dropout"] = 0.0
    else:
        p, mode = 0.0, "independent"
        if spec.kind == "redundant":
            p = args.dropout_p
        elif spec.kind == "pairs":
            p, mode = args.pairs_rate, "single"
        val = task.sample_balanced(args.val, data_rng(args, spec, "validation"))
        model, hist = train_with_hooks(
            task, cfg, tc, head_dropout=p, mode=mode, fill=args.dropout_fill,
            scope=args.dropout_scope, val_toks=val, eval_every=args.eval_every,
        )
        training["loop"] = "train_with_hooks (experiments/groundtruth_models.py)"
        training["head_dropout"] = p
        if p > 0:
            training["head_dropout_mode"] = mode
            training["head_dropout_fill"] = args.dropout_fill
            training["head_dropout_scope"] = args.dropout_scope
        training["validation_n"] = args.val
        training["checkpoint_step"] = hist.get("checkpoint_step")
    training["history"] = hist
    t_train = time.time() - t0
    model.eval()

    # ---- accuracy of the unablated model on a held-out sample --------------
    held = task.sample_balanced(args.heldout, data_rng(args, spec, "heldout"))
    acc = accuracy(task, predict(model, held, pos, device), held)
    print(f"  held-out accuracy (n={acc['n']}): per position {acc['position']:.5f}, "
          f"whole sequence {acc['sequence']:.5f}   [training {t_train:.0f}s]", flush=True)
    if acc["position"] < 0.995:
        print("  WARNING: accuracy below 0.995", flush=True)

    # ---- frozen ablation values and the pool ---------------------------------
    ref = task.sample_balanced(args.ref, data_rng(args, spec, "reference"))
    abl = mean_ablation_cache(model, ref, device, batch_size=4096)
    pool = task.sample_balanced(args.pool, data_rng(args, spec, "pool"))
    targets = task.targets(pool)
    blocks = task.candidates(pool)
    subtask = task.subtask(pool)
    circuits, membership, sizes, labels = circuit_class()

    t0 = time.time()
    res = score_all_subsets(
        model, pool, targets, blocks, pos, membership, abl, device,
        inst_chunk=args.inst_chunk, want_ld=not args.no_ld,
    )
    t_score = time.time() - t0
    count, P = res["count"], len(pos)
    full = int(np.flatnonzero(sizes == N_COMP)[0])
    assert (count[:, full] == P).all(), "the full subset must agree with itself"
    pool_acc = accuracy(task, res["pred_full"], pool)
    print(f"  scored {membership.shape[0]} subsets x {args.pool} instances in {t_score:.0f}s; "
          f"pool accuracy per position {pool_acc['position']:.5f}, sequence "
          f"{pool_acc['sequence']:.5f}; hooked vs plain forward mismatches: "
          f"{res['unhooked_mismatch']}", flush=True)

    # ---- cross-check against the scoring code of the first version ------------
    t0 = time.time()
    rows = np.random.default_rng([args.data_seed, 99, KIND_CODE[spec.kind], spec.seed]).choice(
        args.pool, size=min(args.check, args.pool), replace=False
    )
    rows.sort()
    check = crosscheck(
        model, pool, targets, blocks, pos, circuits, abl, count, res["ld"], rows, device
    )
    t_check = time.time() - t0
    print(f"  cross-check with component_scores: {check['n_count_mismatch']} of "
          f"{check['n_entries']} entries differ"
          + (f"; max |ld diff| {check['max_abs_ld_diff']:.2e}" if "max_abs_ld_diff" in check
             else "") + f"   [{t_check:.0f}s]", flush=True)

    # ---- save ---------------------------------------------------------------
    arrays = {
        "all": (count == P).astype(np.uint8),
        "frac": (count.astype(np.float32) / np.float32(P)),
        # exact population means of every subset (float64 of an exact ratio)
        "theta_all": (count == P).sum(axis=0) / count.shape[0],
        "theta_frac": count.astype(np.int64).sum(axis=0) / (count.shape[0] * P),
        "membership": membership,
        "sizes": sizes,
        "labels": labels,
        "head_names": np.array(HEAD_NAMES),
        "subtask": subtask.astype(np.int64),
        "tokens": pool.astype(np.int16),
        "candidates": blocks.astype(np.int16),
        "targets": targets.astype(np.int16),
        "full_pred": res["pred_full"].astype(np.int16),
        "full_correct": (res["pred_full"] == targets).all(axis=1).astype(np.uint8),
        "eval_positions": pos.astype(np.int64),
        "model_cfg": np.array(json.dumps(cfg.to_dict())),
    }
    if res["ld"] is not None:
        arrays["ld"] = res["ld"].astype(np.float16)
        arrays["ld_full"] = res["ld"][:, full].astype(np.float32)
    for l in range(N_LAYERS):
        arrays[f"abl_z{l}"] = abl[f"z.{l}"].cpu().numpy().astype(np.float32)
    for k, v in model.state_dict().items():
        arrays["w::" + k] = v.detach().cpu().numpy()
    npz_path = os.path.join(args.out, spec.name + ".npz")
    tmp = os.path.join(args.out, spec.name + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, npz_path)

    summary = population_summary(count, P, membership, sizes, labels, subtask)
    truth_path = write_truth(
        args.out, enumerated_truth(spec.name, count, P, membership, sizes, labels, subtask)
    )
    meta = {
        "name": spec.name,
        "kind": spec.kind,
        "extra_model": spec.kind in EXTRA_KINDS,
        "format_version": FORMAT_VERSION,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model_cfg": cfg.to_dict(),
        "n_params": int(sum(p.numel() for p in model.parameters())),
        "task": task.describe(),
        "training": training,
        "accuracy_heldout": acc,
        "accuracy_pool": pool_acc,
        "circuit_class": {
            "n_heads": N_COMP, "n_subsets": int(membership.shape[0]),
            "head_order": HEAD_NAMES,
            "enumeration": "psf.interventions.build_component_class: by size, then "
                           "lexicographically; row 0 is the empty set, the last row all heads",
            "ablation": "mean ablation of every head outside the subset (hook z.<l>, all "
                        "positions) with per-position means of the clean model on the "
                        "reference sample, computed once and frozen",
        },
        "scores": {
            "all": "uint8; 1 iff the ablated model's arg-max equals the full model's arg-max "
                   "at every evaluated position",
            "frac": "float32; fraction of evaluated positions at which it does",
            "ld": (None if args.no_ld else
                   "float16; logit of the correct token minus the mean logit of the other 7 "
                   "candidate symbols (array `candidates`: the block, or its image under "
                   "sigma), averaged over evaluated positions (ld_full: float32, full model)"),
            "n_eval_positions": int(P),
            "eval_positions": [int(x) for x in pos],
        },
        "sizes": {"pool": args.pool, "reference": args.ref, "heldout": args.heldout},
        "seeds": {
            "data_seed": args.data_seed,
            "replicate_seed": spec.seed,
            "train_seed": train_seed,
            "streams": "numpy default_rng([data_seed, purpose, kind, replicate_seed]) with "
                       f"purpose codes {PURPOSE} and kind codes {KIND_CODE}; training batches "
                       "use default_rng(train_seed), weights torch.manual_seed(train_seed)",
        },
        "subtask_counts": {str(int(s)): int((subtask == s).sum()) for s in np.unique(subtask)},
        "diagnostics": {
            "full_subset_vs_plain_forward_prediction_mismatches": res["unhooked_mismatch"],
            "crosscheck": check,
        },
        "timing_seconds": {
            "training": round(t_train, 1), "scoring": round(t_score, 1),
            "crosscheck": round(t_check, 1), "total": round(time.time() - t_start, 1),
        },
        "environment": {
            "device": str(device), "torch_threads": torch.get_num_threads(),
            "torch": torch.__version__, "numpy": np.__version__,
            "python": platform.python_version(), "platform": platform.platform(),
        },
        "npz_sha256": sha256_file(npz_path),
        "npz_bytes": os.path.getsize(npz_path),
        "truth_file": os.path.basename(truth_path),
        "truth_sha256": sha256_file(truth_path),
        "regime": regime_verdict(spec.kind, summary),
        "summary": summary,
    }
    with open(os.path.join(args.out, spec.name + ".json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(f"  saved {npz_path} ({meta['npz_bytes'] / 1e6:.1f} MB); regime: "
          f"{meta['regime']['intended_regime_shown']} -- {meta['regime']['statement']}",
          flush=True)
    return meta


def recompute_summary(out: str, name: str) -> dict:
    """Recompute the population facts of a saved model from its ``.npz``."""
    with open(os.path.join(out, name + ".json")) as f:
        meta = json.load(f)
    npz_path = os.path.join(out, name + ".npz")
    sha = sha256_file(npz_path)
    if sha != meta["npz_sha256"]:
        raise RuntimeError(f"{npz_path}: SHA-256 does not match {name}.json")
    z = np.load(npz_path)
    P = int(meta["scores"]["n_eval_positions"])
    count = np.rint(z["frac"].astype(np.float64) * P).astype(np.int64)
    assert ((count == P) == (z["all"] == 1)).all()
    meta["summary"] = population_summary(
        count, P, z["membership"], z["sizes"], z["labels"], z["subtask"]
    )
    truth_path = write_truth(
        out, enumerated_truth(name, count, P, z["membership"], z["sizes"], z["labels"],
                              z["subtask"])
    )
    meta["truth_file"] = os.path.basename(truth_path)
    meta["truth_sha256"] = sha256_file(truth_path)
    meta["regime"] = regime_verdict(meta["kind"], meta["summary"])
    with open(os.path.join(out, name + ".json"), "w") as f:
        json.dump(meta, f, indent=1)
    return meta


def verify_saved(out: str, name: str, n_check: int, device) -> dict:
    """Re-score ``n_check`` pool instances of a saved model with the scoring code
    of the first version, starting from the weights stored in the ``.npz``."""
    z = np.load(os.path.join(out, name + ".npz"))
    model, abl = model_from_npz(z, device)
    circuits, membership, _, labels = circuit_class()
    assert (membership == z["membership"]).all() and (labels == z["labels"]).all()
    pos = z["eval_positions"]
    P = len(pos)
    toks = z["tokens"].astype(np.int64)
    targets = z["targets"].astype(np.int64)
    blocks = z["candidates"].astype(np.int64)
    count = np.rint(z["frac"].astype(np.float64) * P).astype(np.int64)
    rows = np.sort(np.random.default_rng(12345).choice(toks.shape[0], size=n_check, replace=False))
    ld = z["ld"].astype(np.float32) if "ld" in z.files else None
    out_ = crosscheck(model, toks, targets, blocks, pos, circuits, abl, count, ld, rows, device)
    print(f"[{name}] verify: {out_}", flush=True)
    return out_


# ---------------------------------------------------------------------------
# README
# ---------------------------------------------------------------------------


def _fmt(x: float) -> str:
    # five decimals: the pool means have a resolution of 5e-5 (`all`) and 7e-6
    # (`frac`), and 0.99999 must not be printed as 1.0000
    return f"{x:.5f}"


def _pairs_text(items, limit: int = 12) -> str:
    if not items:
        return "none"
    s = ", ".join(f"{name} ({val:.4f})" for name, val in items[:limit])
    if len(items) > limit:
        s += f", ... ({len(items)} in total)"
    return s


def _budget_md(s: dict) -> list[str]:
    lines = [
        "| k | best subset of at most k heads | score | exactly 1 | tied | within 0.005 "
        "| within 0.01 | within 0.02 | of |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in s["budget"][1:]:
        lines.append(
            f"| {r['k']} | `{r['argbest']}` | {_fmt(r['best'])} | {r['n_exact_one']} "
            f"| {r['n_tied_with_best']} | {r['n_within_0.005']} | {r['n_within_0.01']} "
            f"| {r['n_within_0.02']} | {r['n_subsets']} |"
        )
    return lines


def _necessity_md(s: dict) -> list[str]:
    lines = [
        "| head | " + " | ".join(f"k={k}" for k in range(1, N_COMP + 1)) + " |",
        "|---|" + "---|" * N_COMP,
    ]
    for h in HEAD_NAMES:
        v = s["necessity_single"][h]
        lines.append(f"| {h} | " + " | ".join(f"{v[k]:.3f}" for k in range(1, N_COMP + 1)) + " |")
    return lines


def _above_eps_md(s: dict) -> list[str]:
    lines = [
        "| k | heads with necessity > 0.02 | pairs > 0.02 (number) "
        "| pairs > 0.02 in which neither head is > 0.02 on its own |",
        "|---|---|---|---|",
    ]
    for k in REPORT_BUDGETS:
        r = s["necessity_above_eps"][str(k)]
        lines.append(
            f"| {k} | {_pairs_text(r['heads'])} | {r['n_pairs']} of 45 "
            f"| {_pairs_text(r['pairs_without_a_necessary_head'])} |"
        )
    return lines


def _pair_matrix_md(s: dict, k: int = N_COMP) -> list[str]:
    lines = ["| | " + " | ".join(HEAD_NAMES[1:]) + " |", "|---|" + "---|" * (N_COMP - 1)]
    for i in range(N_COMP - 1):
        cells = []
        for j in range(1, N_COMP):
            if j <= i:
                cells.append("")
            else:
                v = s["necessity_pair"][f"{HEAD_NAMES[i]}+{HEAD_NAMES[j]}"][k]
                cells.append(f"**{v:.3f}**" if above(v) else f"{v:.3f}")
        lines.append(f"| {HEAD_NAMES[i]} | " + " | ".join(cells) + " |")
    return lines


def _cut_sets_text(mf: dict, limit: int = 30) -> str:
    if not mf["sets"]:
        return "none"
    items = ["{" + ",".join(x["heads"]) + "} " + f"{x['loss']:.4f}" for x in mf["sets"][:limit]]
    more = f"; ... ({mf['n_sets']} in total, all in the truth file)" if mf["n_sets"] > limit else ""
    return "; ".join(items) + more


INTENDED = {
    "single": "a clear single mechanism (positive control)",
    "redundant": "redundancy: single heads dispensable, pairs necessary",
    "mixture": "heterogeneity: the two sub-tasks on different heads",
    "indispensable": "indispensable heads, a unique best circuit at each budget",
    "pairs": "single heads dispensable, some pair necessary",
}

# Facts about how the suite was designed.  They describe choices and development
# runs made while the script was written and do not change when the suite is
# rebuilt.
DESIGN_NOTES: list[str] = [
    "**Why `gt_mixture` uses the permutation sub-task.** With \"copy the previous token\" as "
    "the second sub-task (the task of `gt_indispensable` and `gt_pairs`) both sub-tasks end "
    "up on the same heads: in the by-sub-task tables of `gt_indispensable` the smallest "
    "subset within 0.02 of perfect is the same for the two sub-tasks and no head is "
    "indispensable for only one of them. A flag-dependent attention pattern is all that "
    "task needs, because the map from the token found to the token written is a copy in "
    "both sub-tasks. In the permutation sub-task the token found is the same and the map "
    "differs. That map is a product of OV circuits, which are linear and cannot depend on "
    "the flag, so the two sub-tasks cannot share one copying path. Whether the trained model "
    "then uses different heads is not guaranteed by this argument; the enumeration above "
    "decides it.",
    "**`gt_pairs` was built once**, with the settings in its JSON (in half of the training "
    "examples one head, drawn uniformly, is replaced by its batch mean; replicate seed 0). "
    "No other rate or seed was tried.",
    "**Head dropout of `gt_redundant`** uses the batch-mean fill with one draw per example. "
    "Zero fill and one draw per batch (`--dropout-fill zero`, `--dropout-scope step`) are "
    "implemented and were not run.",
    "**\"Theta exactly 1\" depends on the pool size**; counts within a tolerance barely do. "
    "Training on the CPU is reproducible bit for bit, and a development run scored the "
    "weights of `gt_single` and of `gt_redundant_s0` shipped here on a pool of 4,000 "
    "instances (with ablation values from 4,000 reference sequences): 289 and 1,008 subsets "
    "had theta exactly 1 there. The pool of 20,000 gives the smaller counts in the tables "
    "above, because a subset that fails on one instance in ten thousand is exact on most "
    "pools of 4,000 and on few pools of 20,000.",
    "**Training length.** Every model reaches 100% validation accuracy within 250 to 500 "
    "steps. The models were trained for 1,500 (`gt_single`), 2,500 (`gt_redundant`) and "
    "3,000 steps (flag tasks), not the 6,000 of the first version's induction model.",
]


def write_readme(out: str, metas: list[dict], cmd: str) -> None:
    L: list[str] = []
    A = L.append
    n_models = len(metas)
    A(f"# Ground-truth suite: every circuit of {n_models} tiny transformers")
    A("")
    A("Generated by `experiments/groundtruth_models.py`; do not edit by hand "
      "(`--report-only` rewrites this file, the summaries and the truth files from the saved "
      "`.npz` files).")
    A("")
    A("**Why.** The structural procedures of the paper make statements about the structure "
      "of a circuit from a finite sample of interventions: a confidence set for the best "
      "circuit of a class, and verdicts that a component is necessary or replaceable. Their "
      "error rates can only be checked where the truth is known for every circuit. Each model "
      "here has 10 attention heads, hence 2^10 = 1,024 head subsets, and every subset is "
      "scored on one fixed pool of inputs. Treating the pool as the population, the "
      "faithfulness of every subset is known without error; an analysis draws its samples "
      "from the pool.")
    A("")
    A("## Does each model show the regime it was built for?")
    A("")
    A("Decided by the enumeration, on the primary score `all` with tolerance 0.02. "
      "*Necessity at k = 10* of a head is the drop in the best attainable score when the head "
      "is forbidden and all other heads remain available (definitions below).")
    A("")
    A("| model | built for | shown? | what the enumeration says |")
    A("|---|---|---|---|")
    for m in metas:
        role = " (extra)" if m.get("extra_model") else ""
        A(f"| `{m['name']}`{role} | {INTENDED[m['kind']]} "
          f"| **{m['regime']['intended_regime_shown']}** | {m['regime']['statement']} |")
    A("")
    A("Criteria. `gt_single`: the smallest subset within 0.02 of the best consists of heads "
      "that are each indispensable at k = 10. `gt_redundant` and `gt_pairs`: no head is "
      "indispensable at k = 10 and at least one pair of heads is. `gt_mixture`: each sub-task "
      "has at least one head that is indispensable for it and not for the other. "
      "`gt_indispensable`: at least one head is indispensable at k = 10. Models marked "
      "(extra) are not part of the original specification of the suite (four models); they "
      "were added to have true instances of indispensable heads and of necessary pairs.")
    A("")
    A("## Files")
    A("")
    A("For each model `<name>`:")
    A("")
    A("- `<name>.npz`: the arrays below, including the model weights;")
    A("- `<name>.json`: configuration, training record, accuracy, seeds, sizes, timing, the "
      "SHA-256 of the `.npz`, and every number quoted in this file (`summary`, `regime`);")
    A("- `<name>_truth.json`: the enumerated truths in compact form, for both scores (and per "
      "sub-task where there are two): the exact mean of every subset (`successes` / "
      "`denominator`, and `theta`); for each budget k = 1..10 the best subset, all exact "
      "maximisers and **all subsets within 0.02 of the best** (as row indices into `labels`); "
      "the necessity value of every head and of every pair of heads at every budget; and all "
      "minimal sets of heads whose removal costs more than 0.02 (`cut_sets_full_budget`).")
    A("")
    A("| array | shape | dtype | content |")
    A("|---|---|---|---|")
    A("| `all` | (pool, 1024) | uint8 | **primary score.** 1 iff the ablated model's arg-max "
      "token equals the full model's arg-max token at every evaluated position of the "
      "sequence |")
    A("| `frac` | (pool, 1024) | float32 | fraction of evaluated positions at which it does "
      "(multiples of 1/7) |")
    A("| `ld` | (pool, 1024) | float16 | logit of the correct token minus the mean logit of "
      "the other 7 candidate symbols, averaged over the evaluated positions (`ld_full`, "
      "float32: the same for the full model) |")
    A("| `theta_all`, `theta_frac` | (1024,) | float64 | exact pool mean of `all` and of "
      "`frac` for every subset |")
    A("| `membership` | (1024, 10) | bool | row = subset, column = head, in the order "
      + ", ".join(HEAD_NAMES) + " |")
    A("| `sizes` | (1024,) | int32 | number of heads of each subset (= row sums of "
      "`membership`) |")
    A("| `labels` | (1024,) | str | e.g. `{L0H2,L1H3}`; `{}` is the empty subset |")
    A("| `subtask` | (pool,) | int64 | sub-task of each pool instance: all zeros for the "
      "single-task models; for the flag-task models 0 = induction (flag F1), 1 = the "
      "alternative (flag F2) |")
    A("| `tokens`, `targets`, `candidates` | (pool, T), (pool, 7), (pool, 8) | int16 | the "
      "pool sequences, the correct token at each evaluated position, and the 8 symbols the "
      "answer is chosen from |")
    A("| `full_pred`, `full_correct` | (pool, 7), (pool,) | int16, uint8 | the full model's "
      "predictions at the evaluated positions, and whether all of them are correct |")
    A("| `eval_positions`, `head_names`, `model_cfg` | | | evaluated positions, head names, "
      "model configuration (JSON string) |")
    A("| `abl_z0`, `abl_z1` | (T, 5, 16) | float32 | the frozen ablation values |")
    A("| `w::<parameter>` | | float32 | the model weights (`model_from_npz` in the script "
      "rebuilds the model) |")
    A("")
    A("Rows of the score arrays are pool instances and columns are subsets, in the order of "
      "`membership`: by size, then lexicographically; column 0 is the empty subset and "
      "column 1023 the full model.")
    A("")
    A("## Models")
    A("")
    A("All are attention-only decoder transformers (`psf.models.TinyTransformer`, "
      "`d_mlp=None`, with layer norm) with 2 layers x 5 heads, trained with AdamW "
      "(learning rate 2e-3, weight decay 0.01, batch 512, 200 warm-up steps, gradient "
      "clipping at 1), the settings of the first version's induction model.")
    A("")
    A("| model | task | training | d_model | parameters | steps | held-out accuracy, per "
      "position | held-out accuracy, whole sequence |")
    A("|---|---|---|---|---|---|---|---|")
    for m in metas:
        tr = m["training"]
        ordinary = "ordinary (own loop, best checkpoint on a validation sample)"
        how = {
            "single": "ordinary (`psf.training.train_induction`)",
            "redundant": (f"head dropout: every head independently with probability "
                          f"{tr.get('head_dropout')}, fill = {tr.get('head_dropout_fill')}, "
                          f"per {tr.get('head_dropout_scope')}"),
            "mixture": ordinary,
            "indispensable": ordinary,
            "pairs": (f"single-head dropout: with probability {tr.get('head_dropout')} one "
                      f"random head, fill = {tr.get('head_dropout_fill')}, "
                      f"per {tr.get('head_dropout_scope')}"),
        }[m["kind"]]
        task = "induction" if m["kind"] not in FLAG_KINDS else (
            f"flag task (induction / `{m['task']['alt']}`)")
        A(f"| `{m['name']}` | {task} | {how} | {m['model_cfg']['d_model']} | {m['n_params']:,} "
          f"| {tr['steps']} | {m['accuracy_heldout']['position']:.5f} "
          f"| {m['accuracy_heldout']['sequence']:.5f} |")
    A("")
    A("Held-out accuracy is that of the unablated model on a fresh sample (not the pool, not "
      "the reference sample) of the size given in the JSON. \"Whole sequence\" means correct "
      "at all 7 evaluated positions.")
    A("")
    A("Head dropout is implemented with the model's hooks on `z.<layer>`. \"fill = mean\" "
      "replaces a head's output by its mean over the batch at each position (detached), "
      "which is what mean ablation does at scoring time; \"per example\" means that every "
      "example of a batch has its own draw.")
    A("")
    seen = set()
    for m in metas:
        t = m["task"]
        key = (t["format"], t["target"])
        if key in seen:
            continue
        seen.add(key)
        names = ", ".join(f"`{x['name']}`" for x in metas
                          if (x["task"]["format"], x["task"]["target"]) == key)
        A(f"- **Task of {names}**: {t['format']}. Target: {t['target']}.")
    for m in metas:
        if "by_subtask" in m["accuracy_heldout"]:
            b = m["accuracy_heldout"]["by_subtask"]
            A(f"- `{m['name']}`, held-out accuracy by sub-task (position / sequence): "
              + "; ".join(f"sub-task {s}: {b[s]['position']:.5f} / {b[s]['sequence']:.5f}"
                          for s in sorted(b)) + ".")
    A("")
    A("## Circuit class and scores")
    A("")
    A("A circuit is a subset of the 10 heads. Every head outside the circuit is "
      "**mean-ablated**: its output `z` (hook `z.<layer>`, before `W_O`) is replaced at every "
      "position by the mean of that head's output at that position, taken over a separate "
      "reference sample on the unablated model. The ablation values are computed once and "
      "frozen, so the score of an instance depends on that instance only. The reference "
      "prediction is the full model's arg-max token, not the correct token, so the full "
      "subset scores 1 on every instance by definition.")
    A("")
    A("The 1,024 x pool scores are computed in two stages that share work between circuits "
      "(32 forward passes of the model per instance for the layer-0 subsets, then the end of "
      "the forward pass for the 32 layer-1 subsets). A random subsample of the pool is "
      "re-scored with `psf.interventions.component_scores`, the scoring code of the first "
      "version (one hooked forward pass per circuit); the number of differing entries is in "
      "the table below.")
    A("")
    A("| model | pool | reference | pool accuracy (position / sequence) | cross-check: "
      "differing entries | full subset vs plain forward pass: differing predictions |")
    A("|---|---|---|---|---|---|")
    for m in metas:
        c = m["diagnostics"]["crosscheck"]
        A(f"| `{m['name']}` | {m['sizes']['pool']:,} | {m['sizes']['reference']:,} "
          f"| {m['accuracy_pool']['position']:.5f} / {m['accuracy_pool']['sequence']:.5f} "
          f"| {c['n_count_mismatch']} of {c['n_entries']:,} "
          f"| {m['diagnostics']['full_subset_vs_plain_forward_prediction_mismatches']} |")
    A("")
    A("## Key facts (pool = population)")
    A("")
    A("Notation. theta(c) is the pool mean of a score for subset c. *Budget k* means subsets "
      "of at most k heads. The **necessity value** of a head at budget k is (best theta among "
      "subsets of at most k heads) minus (best theta among subsets of at most k heads that do "
      "not contain the head); for a pair, both heads are forbidden. A **minimal cut set** is "
      "a set of heads whose joint removal lowers the best attainable theta (k = 10) by more "
      "than 0.02 while no proper subset of it does: size 1 is an indispensable head, size 2 a "
      "pair of mutual backups. A set of heads is a cut set exactly when it contains a "
      "minimal one.")
    A("")
    A("### Overview (score `all`)")
    A("")
    A("| model | subsets with theta exactly 1 | smallest subset within 0.02 of the best "
      "| subsets within 0.02 at that budget | heads with necessity > 0.02 at k = 10 "
      "| pairs > 0.02 at k = 10 with no such head | minimal cut sets by size "
      "| monotonicity violations (`all` / `frac`) |")
    A("|---|---|---|---|---|---|---|---|")
    for m in metas:
        s = m["summary"]["all"]
        f = m["regime"]["facts"]
        mf = s["minimal_forbidden_sets"]
        A(f"| `{m['name']}` | {s['n_exact_one']} | `{f['smallest_eps_sufficient_circuit']}` "
          f"| {f['n_subsets_within_eps_at_that_budget']} "
          f"| {', '.join(f['heads_necessary_at_k10']) or 'none'} "
          f"| {len(f['pairs_necessary_at_k10_without_a_necessary_head'])} "
          f"| " + (", ".join(f"{v} of size {k}" for k, v in mf["n_by_size"].items()) or "none")
          + f" | {s['monotonicity']['fraction_violations']:.4f} / "
          f"{m['summary']['frac']['monotonicity']['fraction_violations']:.4f} |")
    A("")
    for m in metas:
        A(f"### `{m['name']}`")
        A("")
        for score in ("all", "frac"):
            s = m["summary"][score]
            A(f"**Score `{score}`.** Full model {_fmt(s['theta_full'])}, empty subset "
              f"{_fmt(s['theta_empty'])}; {s['n_exact_one']} of 1,024 subsets have theta "
              f"exactly 1.")
            A("")
            L.extend(_budget_md(s))
            A("")
            L.extend(_above_eps_md(s))
            A("")
            mo = s["monotonicity"]
            mf = s["minimal_forbidden_sets"]
            A(f"Monotonicity under inclusion: {mo['n_violations']} of {mo['n_pairs']} pairs "
              f"(c, c plus one head) have theta(c plus one head) < theta(c) - 0.001 "
              f"(fraction {mo['fraction_violations']:.4f}; largest drop {mo['max_drop']:.4f}).")
            A("")
            A("Minimal cut sets (heads, then the loss when they are removed together): "
              + (", ".join(f"{v} of size {k}" for k, v in mf["n_by_size"].items()) or "none")
              + ". " + _cut_sets_text(mf) + ".")
            A("")
            A(f"Necessity value of each head by budget (score `{score}`):")
            A("")
            L.extend(_necessity_md(s))
            A("")
            if score == "all":
                A("Necessity value of each pair of heads at k = 10 (score `all`; bold: above "
                  "0.02):")
                A("")
                L.extend(_pair_matrix_md(s))
                A("")
        if "subtasks" in m["summary"]:
            sub = m["summary"]["subtasks"]
            A("**By sub-task.** theta_0 and theta_1 are pool means over the instances of "
              "sub-task 0 (induction, flag F1) and sub-task 1 (flag F2).")
            A("")
            A("Necessity value of each head at k = 10 within each sub-task (score `all`):")
            A("")
            A("| head | sub-task 0 | sub-task 1 | whole pool |")
            A("|---|---|---|---|")
            for h in HEAD_NAMES:
                A(f"| {h} | {sub['0']['all']['necessity_single'][h][N_COMP]:.3f} "
                  f"| {sub['1']['all']['necessity_single'][h][N_COMP]:.3f} "
                  f"| {m['summary']['all']['necessity_single'][h][N_COMP]:.3f} |")
            A("")
            for s_id in sorted(sub):
                mf = sub[s_id]["all"]["minimal_forbidden_sets"]
                A(f"Minimal cut sets of sub-task {s_id} alone (score `all`): "
                  + (", ".join(f"{v} of size {k}" for k, v in mf["n_by_size"].items())
                     or "none") + ". " + _cut_sets_text(mf, limit=12) + ".")
                A("")
            for score in ("all", "frac"):
                c = m["summary"]["subtask_contrast"][score]
                A(f"Score `{score}`: best subset of at most k heads for each sub-task, and how "
                  f"it does on the other sub-task.")
                A("")
                A("| k | best for sub-task 0 | theta_0 | its theta_1 | best for sub-task 1 "
                  "| theta_1 | its theta_0 | shared heads | Jaccard |")
                A("|---|---|---|---|---|---|---|---|---|")
                for r in c["by_budget"][1:]:
                    A(f"| {r['k']} | `{r['best_sub0']}` | {_fmt(r['sub0_on_sub0'])} "
                      f"| {_fmt(r['sub0_on_sub1'])} | `{r['best_sub1']}` "
                      f"| {_fmt(r['sub1_on_sub1'])} | {_fmt(r['sub1_on_sub0'])} "
                      f"| {r['overlap']} | {r['jaccard']:.2f} |")
                A("")
                se = c["smallest_eps_sufficient"]
                hn = c["heads_necessary_k10"]
                A(f"Smallest subset within 0.02 of the best on its own sub-task: "
                  f"sub-task 0 `{se['sub0']}` (theta_0 {_fmt(se['sub0_score_on_sub0'])}, "
                  f"theta_1 {_fmt(se['sub0_score_on_sub1'])}); sub-task 1 `{se['sub1']}` "
                  f"(theta_1 {_fmt(se['sub1_score_on_sub1'])}, theta_0 "
                  f"{_fmt(se['sub1_score_on_sub0'])}). Shared heads: "
                  f"{', '.join(se['shared_heads']) or 'none'}; only in the first: "
                  f"{', '.join(se['only_sub0']) or 'none'}; only in the second: "
                  f"{', '.join(se['only_sub1']) or 'none'}; Jaccard {se['jaccard']:.2f}. "
                  f"Heads with necessity > 0.02 at k = 10 within a sub-task: for both "
                  f"{', '.join(hn['both']) or 'none'}; only sub-task 0 "
                  f"{', '.join(hn['only_sub0']) or 'none'}; only sub-task 1 "
                  f"{', '.join(hn['only_sub1']) or 'none'}. Subsets whose theta_0 and theta_1 "
                  f"differ by more than 0.1 / 0.5 / 0.9: "
                  f"{c['n_circuits_gap_above']['0.1']} / {c['n_circuits_gap_above']['0.5']} / "
                  f"{c['n_circuits_gap_above']['0.9']} of 1,024.")
                A("")
            for s_id in sorted(sub):
                s = sub[s_id]["all"]
                A(f"Sub-task {s_id} alone (score `all`, n = {sub[s_id]['n']:,}):")
                A("")
                L.extend(_budget_md(s))
                A("")
                L.extend(_above_eps_md(s))
                A("")
    if DESIGN_NOTES:
        A("## Design notes")
        A("")
        for note in DESIGN_NOTES:
            A("- " + note)
        A("")
    A("## Reproduce")
    A("")
    A("```")
    A("PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \\")
    A("  python " + cmd)
    A("PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python -m pytest tests/test_groundtruth.py -q")
    A("```")
    A("")
    A("Everything runs on the CPU. `--only <name>` builds one model, `--force` rebuilds, "
      "`--report-only` recomputes the summaries, the truth files and this file from the "
      "saved arrays, `--verify` re-scores a subsample of every saved model with the scoring "
      "code of the first version. Seeds, sizes and every training setting of each model are "
      "in its JSON; the pool, the reference sample, the held-out sample and the validation "
      "sample are separate seeded streams. The weights are stored in the `.npz`, so the "
      "scores can be recomputed without retraining.")
    A("")
    A("Timing on the machine that built the files (seconds; training / scoring / total): "
      + "; ".join(f"`{m['name']}` {m['timing_seconds']['training']:.0f} / "
                  f"{m['timing_seconds']['scoring']:.0f} / {m['timing_seconds']['total']:.0f}"
                  for m in metas) + ".")
    A("")
    with open(os.path.join(out, "README.md"), "w") as f:
        f.write("\n".join(L))


# ---------------------------------------------------------------------------
# command line
# ---------------------------------------------------------------------------


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default="results/groundtruth")
    ap.add_argument("--device", default="cpu", help="cpu, mps, cuda or auto")
    ap.add_argument("--threads", type=int, default=1, help="torch CPU threads")
    ap.add_argument("--only", default="", help="comma-separated model names")
    ap.add_argument("--force", action="store_true", help="redo models whose output exists")
    ap.add_argument("--report-only", action="store_true",
                    help="recompute the summaries and the README from the saved .npz files")
    ap.add_argument("--verify", action="store_true",
                    help="re-score a subsample of each saved model with component_scores")
    # sizes
    ap.add_argument("--pool", type=int, default=20000, help="pool size (the population)")
    ap.add_argument("--ref", type=int, default=20000, help="reference sample for ablation values")
    ap.add_argument("--heldout", type=int, default=20000, help="held-out sample for accuracy")
    ap.add_argument("--val", type=int, default=4000, help="validation sample (checkpoints)")
    ap.add_argument("--check", type=int, default=128,
                    help="pool instances re-scored with component_scores")
    # seeds
    ap.add_argument("--data-seed", type=int, default=0,
                    help="seed of the pool, reference, held-out and validation samples")
    ap.add_argument("--seed-single", type=int, default=0)
    ap.add_argument("--seeds-redundant", default="0,1",
                    help="comma-separated training seeds; one gt_redundant_s<seed> each")
    ap.add_argument("--seed-mixture", type=int, default=0)
    ap.add_argument("--seed-indispensable", type=int, default=0)
    ap.add_argument("--seed-pairs", type=int, default=0)
    # model and training
    ap.add_argument("--d-model", type=int, default=80)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--steps-single", type=int, default=1500)
    ap.add_argument("--steps-redundant", type=int, default=2500)
    ap.add_argument("--steps-mixture", type=int, default=3000)
    ap.add_argument("--steps-flag", type=int, default=3000,
                    help="training steps of gt_indispensable and gt_pairs")
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--dropout-p", type=float, default=0.3,
                    help="gt_redundant: probability that a head is replaced (independently)")
    ap.add_argument("--pairs-rate", type=float, default=0.5,
                    help="gt_pairs: probability that an example loses one (random) head")
    ap.add_argument("--dropout-fill", default="mean", choices=["mean", "zero"])
    ap.add_argument("--dropout-scope", default="example", choices=["example", "step"])
    ap.add_argument("--mixture-alt", default="perm", choices=["perm", "prev", "first", "skip2"],
                    help="second sub-task of gt_mixture")
    ap.add_argument("--flag-alt", default="prev", choices=["perm", "prev", "first", "skip2"],
                    help="second sub-task of gt_indispensable and gt_pairs")
    # scoring
    ap.add_argument("--inst-chunk", type=int, default=2000)
    ap.add_argument("--no-ld", action="store_true", help="do not store the logit difference")
    args = ap.parse_args(argv)
    args.seeds_redundant = [int(x) for x in str(args.seeds_redundant).split(",") if x.strip()]
    if args.d_model % N_HEADS:
        ap.error("--d-model must be divisible by 5")
    return args


def main(argv=None) -> None:
    args = parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    torch.set_num_threads(max(1, args.threads))
    device = pick_device(args.device)
    specs = build_specs(args)
    only = {x.strip() for x in args.only.split(",") if x.strip()}
    unknown = only - {s.name for s in specs}
    if unknown:
        raise SystemExit(f"unknown model name(s): {sorted(unknown)}")
    done = lambda s: all(  # noqa: E731
        os.path.exists(os.path.join(args.out, s.name + ext)) for ext in (".npz", ".json")
    )

    if args.verify:
        for s in specs:
            if done(s) and (not only or s.name in only):
                verify_saved(args.out, s.name, args.check, device)
        return

    if not args.report_only:
        for s in specs:
            if only and s.name not in only:
                continue
            if done(s) and not args.force:
                print(f"[{s.name}] exists, skipping (use --force to redo)")
                continue
            run_model(args, s, device)

    metas = []
    for s in specs:
        if not done(s):
            continue
        if args.report_only:
            metas.append(recompute_summary(args.out, s.name))
        else:
            with open(os.path.join(args.out, s.name + ".json")) as f:
                metas.append(json.load(f))
    if metas:
        cmd = "experiments/groundtruth_models.py"
        write_readme(args.out, metas, cmd)
        print(f"\nwrote {os.path.join(args.out, 'README.md')} for: "
              + ", ".join(m["name"] for m in metas))


if __name__ == "__main__":
    main()
