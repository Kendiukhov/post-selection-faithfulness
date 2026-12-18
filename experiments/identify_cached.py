"""Which circuit is best -- and which components does every good circuit need?

Structural inference on score matrices that are already cached, so this
experiment needs no GPU:

* GPT-2 small, IOI: the 128 unions of the seven functional head groups of
  Wang et al. (2023) -- a complete lattice, every group either in or out;
* TT-B, induction: the full power set of the 8 attention heads of a tiny
  attention-only transformer (256 circuits), scored on a pool of 60,000
  interventions.

For each class and each size budget we build confidence sets for the most
faithful circuit -- the exact paired set of ``psf.identify``, a split-sample
exact set and the bootstrap model confidence set -- and summarise each by the
components that every member contains (certified necessary) and that no member
contains (certified dispensable).  See ``ident_common.py``.

As everywhere in the paper the cached pool is treated as the population: the
truly best circuits under each budget are known exactly, so the coverage of the
confidence set is measured, not assumed.
"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "2")

import argparse
import json
import re
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from ident_common import analyse_class, describe  # noqa: E402

IOI_GROUPS = [
    "name_mover",
    "backup_name_mover",
    "negative_name_mover",
    "s_inhibition",
    "induction",
    "duplicate_token",
    "previous_token",
]


# --------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------


def load_ioi_lattice(path: str) -> dict:
    """The 128 group-union circuits with three per-instance scores."""
    z = np.load(path, allow_pickle=False)
    labels = z["labels"]
    idx = np.array([i for i, l in enumerate(labels) if str(l).startswith("grp:")])
    lab = [str(l)[4:] for l in labels[idx]]
    memb = np.array([[g in l.split("+") for g in IOI_GROUPS] for l in lab], dtype=bool)
    assert memb.shape == (128, 7) and len({tuple(r) for r in memb}) == 128, "lattice is incomplete"
    ld, ldf = z["ld"][:, idx].astype(np.float64), z["ld_full"].astype(np.float64)
    scale = float(ldf.mean())
    scores = {
        # the indirect object is still ranked above the subject (binary; what the paper calls
        # behavioural agreement)
        "correct": z["acc"][:, idx].astype(np.float64),
        # the circuit makes the same decision as the full model on this prompt (binary)
        "agree": ((ld > 0) == (ldf[:, None] > 0)).astype(np.float64),
        # bounded per-instance fidelity of the logit difference: 1 when the circuit reproduces the
        # full model's logit difference on this prompt, 0 when it is off by the model's mean logit
        # difference or more.  Penalises overshooting as much as undershooting.
        "fidelity": 1.0 - np.minimum(1.0, np.abs(ld - ldf[:, None]) / scale),
    }
    nld = (ld.mean(0) - float(z["ld_empty"].mean())) / (ldf.mean() - float(z["ld_empty"].mean()))
    return {
        "name": "gpt2_ioi_groups",
        "components": IOI_GROUPS,
        "membership": memb,
        "sizes": z["sizes"][idx].astype(int),  # number of heads
        "labels": lab,
        "scores": scores,
        "nld": nld,
        "template": z["template"],
        "budgets": [4, 8, 12, 16, 20, 26],
        "budget_unit": "heads",
        "n_grid": [100, 250, 500, 1000, 2000, 4000],
    }


def load_ttb(path: str) -> dict:
    """Exhaustive power set of the 8 heads of the tiny induction model."""
    z = np.load(path, allow_pickle=False)
    labels = [str(l) for l in z["labels"]]
    comps = [f"L{l}H{h}" for l in range(2) for h in range(4)]
    memb = np.array([[c in re.findall(r"L\dH\d", l) for c in comps] for l in labels], dtype=bool)
    assert len({tuple(r) for r in memb}) == 256, "power set is incomplete"
    return {
        "name": "tiny_induction_powerset",
        "components": comps,
        "membership": memb,
        "sizes": memb.sum(1).astype(int),
        "labels": labels,
        # fraction of the 7 evaluated positions at which the ablated model's prediction matches
        # the full model's: bounded in [0, 1], not binary
        "scores": {"agree": z["agree"].astype(np.float64)},
        "nld": None,
        "template": None,
        "budgets": [1, 2, 3, 4, 8],
        "budget_unit": "heads",
        "n_grid": [100, 250, 500, 1000, 2000, 4000, 16000],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ioi", default="results/ioi/ioi_scores.npz")
    ap.add_argument("--ttb", default="results/tiny/tt_b_scores.npz")
    ap.add_argument("--out", default="results/identify")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--R", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    result = {"alpha": args.alpha, "R": args.R, "classes": {}}
    for loader, path in ((load_ioi_lattice, args.ioi), (load_ttb, args.ttb)):
        if not os.path.exists(path):
            print(f"skipping {path}: not found")
            continue
        cls = loader(path)
        t0 = time.time()
        entry = {
            "components": cls["components"],
            "budget_unit": cls["budget_unit"],
            "m": int(cls["membership"].shape[0]),
            "scores": {},
        }
        if cls["nld"] is not None:
            entry["nld"] = {l: float(v) for l, v in zip(cls["labels"], cls["nld"])}
        for score in cls["scores"]:
            entry["scores"][score] = analyse_class(cls, score, args.alpha, args.R, args.seed)
            describe(cls["name"], score, entry["scores"][score])
        entry["seconds"] = time.time() - t0
        result["classes"][cls["name"]] = entry

    with open(os.path.join(args.out, "identify_cached.json"), "w") as f:
        json.dump(result, f, indent=1)
    print("wrote", os.path.join(args.out, "identify_cached.json"))


if __name__ == "__main__":
    main()
