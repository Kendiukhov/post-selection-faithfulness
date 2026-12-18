"""Structural inference on the circuit classes scored by ``lattice_scores.py``.

``ioi_groups`` and ``knockout`` files hold a complete lattice; they are analysed
with the shared routine of ``ident_common.py`` (confidence sets for the best
circuit under size budgets, certified components, necessity values, and the
stability-style inclusion frequency for contrast).

``swap`` files hold a reference circuit and every circuit obtained from it by
deleting one unit and adding at most one other.  For each unit of the reference
circuit they answer two questions:

* the usual minimality question -- does deleting the unit hurt?  (an exact
  paired test against the single circuit without it);
* the substitution question -- does deleting it hurt *even if one other unit
  may be added in its place*?  (the intersection-union test of Theorem F over
  all single substitutions).

A unit that passes the first test and fails the second has a backup.  The
backup is nominated on one half of the prompts and confirmed on the other, so
the confirmation is not a selected comparison.
"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "2")

import argparse
import glob
import json
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from ident_common import analyse_class, describe  # noqa: E402
from psf.exact import clopper_pearson_lcb, clopper_pearson_ucb  # noqa: E402
from psf.identify import dominance_pvalue, mcnemar_pvalues  # noqa: E402


def load(path: str) -> dict:
    z = np.load(path, allow_pickle=False)
    d = {k: z[k] for k in z.files if k != "meta"}
    d["meta"] = json.loads(str(z["meta"]))
    return d


def scores_of(d: dict) -> dict:
    ld = d["pool_ld"].astype(np.float64)
    full = d["pool_ld_full"].astype(np.float64)
    scale = float(np.abs(full).mean())
    return {
        "agree": d["pool_agree"].astype(np.float64),
        "top1": d["pool_top1"].astype(np.float64),
        "fidelity": 1.0 - np.minimum(1.0, np.abs(ld - full[:, None]) / scale),
    }


def lattice_class(d: dict) -> dict:
    meta = d["meta"]
    memb = d["membership"].astype(bool)
    comps = meta["components"]
    P = len(comps)
    kept = memb.sum(1)
    if meta["kind"] == "ioi_groups":
        from psf.ioi import IOI_CIRCUIT_GROUPS

        sizes = np.array([sum(len(IOI_CIRCUIT_GROUPS[g]) for g, b in zip(comps, row) if b) for row in memb])
        budgets, unit = [4, 8, 12, 16, 20, 26], "heads"
    else:
        sizes = kept
        budgets, unit = list(range(1, P + 1)), "units kept of the top P"
    labels = ["+".join(c for c, b in zip(comps, row) if b) or "(none)" for row in memb]
    n = d["pool_agree"].shape[0]
    return {
        "name": f"{meta['task']}_{meta['tag']}",
        "scores": scores_of(d),
        "membership": memb,
        "sizes": sizes,
        "components": comps,
        "labels": labels,
        "budgets": budgets,
        "budget_unit": unit,
        "n_grid": [x for x in (100, 250, 500, 1000) if x <= n],
    }


def paired_p(a: np.ndarray, b: np.ndarray) -> float:
    """Exact p-value for H0: theta(a) >= theta(b) (binary columns)."""
    return float(mcnemar_pvalues(np.column_stack([a, b]))[0, 1])


def swap_analysis(d: dict, score: str, alpha: float, eps: float, seed: int) -> dict:
    S = scores_of(d)[score]
    if score == "fidelity":
        raise ValueError("the substitution analysis uses the binary scores")
    meta = d["meta"]
    names = meta["unit_names"]
    dropped, added, circuit = d["dropped"], d["added"], d["circuit"]
    n = S.shape[0]
    ref = S[:, 0]
    half = np.random.default_rng(seed).permutation(n)
    A, B = half[: n // 2], half[n // 2:]
    k = len(circuit)
    rows = []
    for j in circuit:
        alt = np.flatnonzero(dropped == j)
        plain = alt[added[alt] == -1][0]
        subs = alt[added[alt] >= 0]
        # (1) minimality: is the circuit without j worse?
        p_min = paired_p(S[:, plain], ref)
        # (2) necessity allowing one substitution, on all the data
        p_sub, worst = dominance_pvalue(ref, S[:, alt])
        best_alt = int(alt[worst])
        # (3) nominate the best substitute on half A, confirm non-inferiority on half B
        nominee = int(alt[np.argmax(S[A][:, alt].mean(0))])
        r, s = ref[B], S[B, nominee]
        nB = B.size
        n10 = float(((r == 1) & (s == 0)).sum())  # reference right, substitute wrong
        n01 = float(((r == 0) & (s == 1)).sum())
        upper = float(clopper_pearson_ucb(n10, nB, alpha / 2) - clopper_pearson_lcb(n01, nB, alpha / 2))
        rows.append({
            "unit": names[int(j)],
            "drop_when_removed": float(ref.mean() - S[:, plain].mean()),
            "p_minimality": p_min,
            "p_necessary_with_substitution": p_sub,
            "best_substitute_all_data": names[int(added[best_alt])] if added[best_alt] >= 0 else "(nothing)",
            "drop_with_best_substitute": float(ref.mean() - S[:, best_alt].mean()),
            "nominee": names[int(added[nominee])] if added[nominee] >= 0 else "(nothing)",
            "nominee_drop_heldout": float(r.mean() - s.mean()),
            "nominee_drop_upper": upper,
            "replaceable_within_eps": bool(upper < eps),
        })
    # Holm over the units, separately for the two families of tests
    for key in ("p_minimality", "p_necessary_with_substitution"):
        p = np.array([r[key] for r in rows])
        order = np.argsort(p)
        adj = np.empty(k)
        run = 0.0
        for rank, idx in enumerate(order):
            run = max(run, min(1.0, (k - rank) * p[idx]))
            adj[idx] = run
        for r, a_ in zip(rows, adj):
            r[key + "_holm"] = float(a_)
            r["significant_" + key[2:]] = bool(a_ <= alpha)
    return {
        "score": score, "n": int(n), "reference_size": int(k), "reference_theta": float(ref.mean()),
        "n_alternatives_per_unit": int((dropped == circuit[0]).sum()), "eps": eps, "units": rows,
        "summary": {
            "minimal": int(sum(r["significant_minimality"] for r in rows)),
            "necessary_with_substitution": int(sum(r["significant_necessary_with_substitution"] for r in rows)),
            "replaceable_within_eps": int(sum(r["replaceable_within_eps"] for r in rows)),
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lattices", default="results/lattices")
    ap.add_argument("--out", default="results/identify")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--R", type=int, default=200)
    ap.add_argument("--eps", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    res = {"alpha": args.alpha, "R": args.R, "lattices": {}, "swaps": {}}
    for path in sorted(glob.glob(os.path.join(args.lattices, "*", "*.npz"))):
        d = load(path)
        meta = d["meta"]
        key = f"{meta['model']}/{meta['task']}_{meta['tag']}"
        if meta["kind"] == "swap":
            res["swaps"][key] = {s: swap_analysis(d, s, args.alpha, args.eps, args.seed) for s in ("agree", "top1")}
            for s, r in res["swaps"][key].items():
                print(f"[{key}/{s}] reference {r['reference_size']} units, theta={r['reference_theta']:.3f}: "
                      f"{r['summary']}", flush=True)
        else:
            cls = lattice_class(d)
            entry = {"components": cls["components"], "budget_unit": cls["budget_unit"],
                     "m": int(cls["membership"].shape[0]), "n": int(d["pool_agree"].shape[0]),
                     "meta": {k: meta.get(k) for k in ("task", "model", "kind", "tag", "background", "top_units")},
                     "scores": {}}
            for s in cls["scores"]:
                entry["scores"][s] = analyse_class(cls, s, args.alpha, args.R, args.seed)
                describe(cls["name"], s, entry["scores"][s])
            res["lattices"][key] = entry
        with open(os.path.join(args.out, "lattices.json"), "w") as f:
            json.dump(res, f, indent=1)
    print("wrote", os.path.join(args.out, "lattices.json"))


if __name__ == "__main__":
    main()
