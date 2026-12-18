"""Shared plumbing for the language-model experiments.

Three engines evaluate circuits by counterfactual patching:

``"layer"``   156 units for GPT-2 small: every attention head and every MLP layer
``"neuron"``  37,008 units: every attention head and every MLP neuron
``"edge"``    32,491 edges of the standard ACDC / EAP graph

and each offers attribution scores and learned masks.  This module hides the
differences so that every experiment script can be written once.
"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import json
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from psf.lmtasks import load_task  # noqa: E402

def _record_provenance() -> dict:
    """Hash the engine sources this process is about to import and keep a copy.

    The engines were still being reviewed while the first experiments ran, so
    every run records exactly which version of ``psf/lm.py`` and
    ``psf/lm_edges.py`` it used: the hashes go into ``results/provenance/runs.jsonl``
    together with the command line, and a copy of each distinct version is kept
    next to it.  ``scripts/verify_engine_versions.py`` re-scores a sample of
    every stored result with the final engine.
    """
    import hashlib
    import shutil

    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
    out = os.path.join(root, "results", "provenance")
    os.makedirs(out, exist_ok=True)
    shas = {}
    for name in ("lm.py", "lm_edges.py", "lmtasks.py"):
        src = os.path.join(root, "src", "psf", name)
        if not os.path.exists(src):
            continue
        with open(src, "rb") as f:
            sha = hashlib.sha256(f.read()).hexdigest()[:16]
        shas[name] = sha
        dst = os.path.join(out, f"{name[:-3]}_{sha}.py")
        if not os.path.exists(dst):
            shutil.copyfile(src, dst)
    with open(os.path.join(out, "runs.jsonl"), "a") as f:
        f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "argv": sys.argv, "pid": os.getpid(),
                            "sources": shas}) + "\n")
    return shas


PROVENANCE = _record_provenance()

MODELS = {"gpt2": "gpt2", "gpt2-medium": "openai-community/gpt2-medium"}
ATTRIBUTION = {"layer": ("atp", "ig"), "neuron": ("atp", "ig"), "edge": ("eap", "eap-ig")}
#: edge proportions at which the Mechanistic Interpretability Benchmark reports faithfulness
MIB_FRACTIONS = (0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0)


def load(model: str = "gpt2", device: str = "mps"):
    """Model and tokenizer (offline, frozen, evaluation mode)."""
    from psf.lm import load_model

    return load_model(MODELS.get(model, model), device=device)


class Engine:
    """A patcher plus the module-level helpers that go with it."""

    def __init__(self, model, kind: str):
        if kind not in ATTRIBUTION:
            raise ValueError(f"unknown engine {kind!r}")
        self.kind = kind
        if kind == "edge":
            from psf import lm_edges as mod

            self.patcher = mod.EdgePatcher(model)
            self.N = int(self.patcher.index.E)
            self.batch_size = 32
        else:
            from psf import lm as mod

            self.patcher = mod.LMPatcher(model, granularity=kind)
            self.N = int(self.patcher.units.N)
            self.batch_size = 64 if kind == "layer" else 32
        self.mod = mod

    def close(self) -> None:
        self.patcher.close()

    def evaluate(self, batches, masks) -> dict:
        return self.mod.evaluate_circuits(self.patcher, batches, masks, batch_size=self.batch_size)

    def attribution(self, batches, method: str, steps: int = 5) -> np.ndarray:
        return self.mod.attribution_scores(
            self.patcher, batches, method=method, steps=steps, batch_size=self.batch_size
        )

    def learn_mask(self, batches, lam: float, steps: int, seed: int, batch_size: int = 32) -> np.ndarray:
        return self.patcher.learn_mask(batches, lam=lam, steps=steps, seed=seed, batch_size=batch_size)

    def learned_circuit(self, logits: np.ndarray) -> np.ndarray:
        return np.asarray(self.mod.mask_from_logits(logits), dtype=bool)

    def names(self) -> list:
        return self.patcher.index.names() if self.kind == "edge" else self.patcher.units.names()


def size_grid(kind: str, N: int) -> list:
    """Circuit sizes along a discovery path, smallest first, ending at the full model."""
    if kind == "layer":
        ks = [2, 4, 6, 8, 10, 12, 16, 20, 24, 32, 40, 48, 64, 80, 100, 128]
    elif kind == "neuron":
        ks = [16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384]
    else:
        ks = [int(round(f * N)) for f in (0.0005, 0.001, 0.002, 0.003, 0.005, 0.01, 0.02, 0.03,
                                          0.05, 0.1, 0.2, 0.5)]
    return sorted({k for k in ks if 0 < k < N}) + [N]


def short_grid(kind: str, N: int) -> list:
    """A coarser grid for the replicated studies."""
    if kind == "layer":
        ks = [4, 8, 16, 24, 32, 48, 64, 100]
    elif kind == "neuron":
        ks = [64, 256, 1024, 2048, 4096, 8192]
    else:
        ks = [int(round(f * N)) for f in (0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2)]
    return sorted({k for k in ks if 0 < k < N}) + [N]


def path_from_scores(scores: np.ndarray, ks) -> np.ndarray:
    """Nested circuits: for each ``k`` the ``k`` units with the largest score."""
    s = np.asarray(scores, dtype=np.float64)
    order = np.argsort(-s, kind="stable")
    out = np.zeros((len(ks), s.shape[0]), dtype=bool)
    for i, k in enumerate(ks):
        out[i, order[: int(k)]] = True
    return out


def discover(engine: Engine, batches, method: str, seed: int = 0, lam: float = 1.0,
             steps: int = 300, ig_steps: int = 5):
    """Run a discovery method and return ``(importance, info)``.

    ``importance`` is one number per unit, larger meaning "more likely to be in
    the circuit": the absolute mean attribution for attribution methods, the
    mask logit for learned masks.  ``info`` records what else the method
    produced (for learned masks, the circuit selected by the method itself).
    """
    t0 = time.time()
    if method in ATTRIBUTION[engine.kind]:
        A = engine.attribution(batches, method, steps=ig_steps)
        return np.abs(A.mean(axis=0)), {"seconds": time.time() - t0, "n": int(A.shape[0])}
    if method == "mask":
        logits = engine.learn_mask(batches, lam=lam, steps=steps, seed=seed)
        own = engine.learned_circuit(logits)
        return logits.astype(np.float64), {"seconds": time.time() - t0, "own": own,
                                           "own_size": int(own.sum()), "lam": lam, "steps": steps}
    raise ValueError(f"method {method!r} is not available for engine {engine.kind!r}")


def sample_iid(task, tokenizer, template_ids, n: int, rng) -> list:
    """``n`` prompts drawn independently from the mixture "a template chosen
    uniformly at random from ``template_ids``, then a random fill".

    ``LMTask.sample`` draws a fixed number of prompts per template (a stratified
    sample).  The exact prompt-level tests assume independent, identically
    distributed prompts, so the trial folds use this function instead: the
    number of prompts per template is multinomial, and templates that receive
    none are absent from the returned list.
    """
    ids = list(template_ids)
    counts = rng.multinomial(int(n), np.full(len(ids), 1.0 / len(ids)))
    out = []
    for tid, c in zip(ids, counts):
        if c > 0:
            out.extend(task.sample(tokenizer, [tid], int(c), rng))
    return out


def n_prompts(batches) -> int:
    return int(sum(b.tokens.shape[0] for b in batches))


def template_index(batches) -> np.ndarray:
    return np.concatenate([np.full(b.tokens.shape[0], b.template_index, dtype=np.int64) for b in batches])


def pack(masks: np.ndarray) -> np.ndarray:
    return np.packbits(np.asarray(masks, dtype=bool), axis=1)


def unpack(packed: np.ndarray, N: int) -> np.ndarray:
    return np.unpackbits(packed, axis=1)[:, :N].astype(bool)


def flatten(prefix: str, res: dict) -> dict:
    """Prefix the arrays returned by ``evaluate_circuits`` for storage."""
    return {
        f"{prefix}_ld": res["ld"].astype(np.float32),
        f"{prefix}_agree": res["agree"].astype(bool),
        f"{prefix}_top1": res["top1"].astype(bool),
        f"{prefix}_kl": res["kl"].astype(np.float32),
        f"{prefix}_ld_full": res["ld_full"].astype(np.float32),
        f"{prefix}_ld_empty": res["ld_empty"].astype(np.float32),
        f"{prefix}_template": res["template_index"].astype(np.int32),
    }


def nld(ld: np.ndarray, full: np.ndarray, empty: np.ndarray) -> np.ndarray:
    """Normalised logit difference recovered, per circuit (ratio of means)."""
    return (ld.mean(axis=0) - empty.mean()) / (full.mean() - empty.mean())


def save_json(path: str, obj) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1)


__all__ = [
    "MODELS", "ATTRIBUTION", "MIB_FRACTIONS", "load", "Engine", "size_grid", "short_grid",
    "path_from_scores", "discover", "sample_iid", "n_prompts", "template_index", "pack", "unpack", "flatten",
    "nld", "save_json", "load_task", "PROVENANCE",
]
