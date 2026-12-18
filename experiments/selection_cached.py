"""Selection, separated from everything else -- a corrected re-analysis of the
cached score matrices of the first version.

The first version reported that the usual interval at the best-scoring circuit
"covers 59% of the time" and attributed the shortfall to the search.  Two
different things were mixed in that number:

* the **boundary failure** of a normal-theory (Wald / t) interval for a binary
  score close to 1, which occurs for a circuit fixed in advance, with no search
  at all; and
* the **selection effect** proper.

This script separates them.  For every cached pool (treated as the population,
so the truth is exact) and every sample size it reports

  wald @ fixed best      boundary failure only (no selection)
  exact @ fixed best     control: should be at least nominal
  exact @ arg-max        selection only: an exact binomial bound for the selected
                         column with NO multiplicity correction
  wald @ arg-max         both (the number the first version reported)

followed by the bounds that are valid after selection: the exact union and
Occam bounds of ``psf.exact``, Hoeffding with a Bonferroni correction (the
correction suggested in the fixed-circuit literature), the empirical-Bernstein
union bound and the bootstrap band of the first version, and sample splitting
with an exact bound on the held-out half (and, for comparison, with the t
interval the first version used).

It also evaluates Theorem A on the same pools: the classical optimism bound,
which uses marginal variances and the full class size, against the paired bound,
which uses the variance of score differences from the best hypothesis and only
the nearly-best hypotheses.
"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "2")
os.environ.setdefault("PSF_BOOTSTRAP_BACKEND", "numpy")

import argparse
import json
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from psf.bounds import (  # noqa: E402
    bootstrap_max_lcb,
    empirical_bernstein_lcb,
    hoeffding_lcb,
    naive_lcb,
    size_stratified_log_prior,
)
from psf.exact import exact_heldout_lcb, exact_union_lcb, is_binary  # noqa: E402


# --------------------------------------------------------------------------
# pools
# --------------------------------------------------------------------------


def load_pools(root: str, score: str = "acc") -> list[dict]:
    """``score="acc"``: task accuracy (indirect object ranked above the subject), the score of the
    first version; ``score="agree"``: decision agreement with the full model, the primary score of
    the second version, computed from the stored logit differences (same intervention: mean ablation)."""
    pools = []
    p = os.path.join(root, "ioi", "ioi_scores.npz")
    if os.path.exists(p):
        z = np.load(p, allow_pickle=False)
        if score == "agree":
            S = ((z["ld"] > 0) == (z["ld_full"] > 0)[:, None]).astype(np.float32)
        else:
            S = z["acc"].astype(np.float32)
        sizes = z["sizes"].astype(int)
        pools.append(dict(name="ioi_all", S=S, sizes=sizes, n_components=144, ns=[250, 1000, 2000],
                          label="GPT-2 small IOI, 840 head subsets"))
        keep = sizes <= 8
        pools.append(dict(name="ioi_size8", S=S[:, keep], sizes=sizes[keep], n_components=144,
                          ns=[250, 1000, 2000], label="GPT-2 small IOI, circuits of at most 8 heads"))
    for tag, lab, md in (
        ("tt_a", "equality, full alignment class", None),
        ("tt_a", "equality, subspaces of at most 16 dimensions", 16),
        ("tt_a_iit", "equality with a planted alignment", None),
        ("tt_c", "arithmetic, no faithful alignment in the class", None),
    ):
        p = os.path.join(root, "tiny", f"{tag}_scores.npz")
        if not os.path.exists(p):
            continue
        z = np.load(p, allow_pickle=False)
        S = z["S"].astype(np.float32)
        name = tag
        if md is not None:
            S = S[:, z["ndim"] <= md]
            name = f"{tag}_local"
        pools.append(dict(name=name, S=S, sizes=None, n_components=None, ns=[250, 1000, 4000], label=lab))
    p = os.path.join(root, "tiny", "tt_b_scores.npz")
    if os.path.exists(p):
        z = np.load(p, allow_pickle=False)
        keep = z["sizes"] <= 2
        pools.append(dict(name="tt_b_size2", S=z["agree"][:, keep].astype(np.float32),
                          sizes=z["sizes"][keep].astype(int), n_components=8, ns=[250, 1000, 4000],
                          label="induction, circuits of at most 2 of 8 heads"))
    return pools


# --------------------------------------------------------------------------
# Theorem A, evaluated on a pool
# --------------------------------------------------------------------------


def optimism_bounds(S: np.ndarray, n: int) -> dict:
    """Classical bound (Prop. 1) and the paired bounds of Theorem A, with the
    population taken to be the pool."""
    S = S.astype(np.float64)
    m = S.shape[1]
    theta = S.mean(0)
    j = int(theta.argmax())
    sig2 = S.var(0).max()
    classical = float(np.sqrt(2 * sig2 * np.log(m) / n) + np.log(m) / (3 * n))
    diff = S - S[:, [j]]
    v = diff.var(0)
    gap = theta[j] - theta
    global_ = float(np.sqrt(2 * v.max() * np.log(m) / n) + 2 * np.log(m) / (3 * n))
    best = (np.inf, None, None, None)
    for t in np.unique(np.concatenate([[0.0], np.sort(gap)])):
        near = gap <= t
        k = int(near.sum())
        head = np.sqrt(2 * v[near].max() * np.log(k) / n) + 2 * np.log(k) / (3 * n) if k > 1 else 0.0
        far = ~near
        if far.any():
            d, vv = gap[far], v[far]
            scale = 2 * vv + 4 * d / 3
            tail = float(((d + scale / (n * d)) * np.exp(-n * d**2 / scale)).sum())
        else:
            tail = 0.0
        tot = head + tail
        if tot < best[0]:
            best = (float(tot), float(t), k, float(v[near].max()))
    return {
        "classical": classical,
        "sigma2_max": float(sig2),
        "paired_global": global_,
        "v_pair_max": float(v.max()),
        "paired_local": best[0],
        "local_t": best[1],
        "local_size": best[2],
        "local_v": best[3],
    }


# --------------------------------------------------------------------------
# replications
# --------------------------------------------------------------------------


def run_pool(pool: dict, alpha: float, R: int, n_boot: int, seed: int) -> dict:
    S = pool["S"]
    N, m = S.shape
    theta = S.astype(np.float64).mean(0)
    j_star = int(theta.argmax())
    binary = is_binary(S[: min(N, 5000)])
    lp = (
        size_stratified_log_prior(pool["sizes"], pool["n_components"])
        if pool["sizes"] is not None
        else None
    )
    rng = np.random.default_rng(seed)
    out = {
        "label": pool["label"],
        "m": int(m),
        "pool": int(N),
        "binary": bool(binary),
        "theta_best": float(theta[j_star]),
        "n_within_0.005": int((theta >= theta[j_star] - 0.005).sum()),
        "n_within_0.02": int((theta >= theta[j_star] - 0.02).sum()),
        "by_n": [],
    }
    names = ["wald", "exact_marginal", "union_exact", "hoeffding_bonferroni", "union_eb", "boot_band",
             "split_exact", "split_wald"] + (["occam_exact"] if lp is not None else [])
    for n in pool["ns"]:
        t0 = time.time()
        cov = {k: 0 for k in names}
        val = {k: [] for k in names}
        opt, hit = [], 0
        fixed = {"wald": 0, "exact": 0}
        for r in range(R):
            idx = rng.integers(0, N, n)
            X = S[idx].astype(np.float64)
            mean = X.mean(0)
            j = int(mean.argmax())
            th = theta[j]
            opt.append(mean[j] - th)
            hit += j == j_star
            L = {
                "wald": naive_lcb(X[:, [j]], alpha)[0],
                "exact_marginal": exact_heldout_lcb(X[:, j], alpha),
                "union_exact": exact_union_lcb(X, alpha)[j],
                "hoeffding_bonferroni": hoeffding_lcb(X, alpha)[j],
                "union_eb": empirical_bernstein_lcb(X, alpha)[j],
                "boot_band": bootstrap_max_lcb(X, alpha, n_boot=n_boot, seed=int(rng.integers(1 << 30)))[j],
            }
            if lp is not None:
                L["occam_exact"] = exact_union_lcb(X, alpha, log_prior=lp)[j]
            for k, v in L.items():
                cov[k] += v <= th + 1e-12
                val[k].append(v)
            # sample splitting: select on the first half, bound on the second
            h = n // 2
            j2 = int(X[:h].mean(0).argmax())
            held = X[h:, j2]
            for k, v in (("split_exact", exact_heldout_lcb(held, alpha)),
                         ("split_wald", naive_lcb(held[:, None], alpha)[0])):
                cov[k] += v <= theta[j2] + 1e-12
                val[k].append(v)
            # no selection at all: the population-best column
            col = X[:, j_star]
            fixed["wald"] += naive_lcb(col[:, None], alpha)[0] <= theta[j_star] + 1e-12
            fixed["exact"] += exact_heldout_lcb(col, alpha) <= theta[j_star] + 1e-12
        rec = {
            "n": int(n),
            "optimism": float(np.mean(opt)),
            "optimism_se": float(np.std(opt, ddof=1) / np.sqrt(R)),
            "p_select_best": float(hit / R),
            "fixed_best": {k: float(v / R) for k, v in fixed.items()},
            "methods": {k: {"coverage": float(cov[k] / R), "certified": float(np.mean(val[k]))} for k in names},
            "bounds": optimism_bounds(S, n),
            "seconds": time.time() - t0,
        }
        out["by_n"].append(rec)
        mm = rec["methods"]
        print(
            f"[{pool['name']}] n={n:5d} optimism={rec['optimism']:+.4f} | fixed best: wald {rec['fixed_best']['wald']:.3f}"
            f" exact {rec['fixed_best']['exact']:.3f} | arg-max: wald {mm['wald']['coverage']:.3f}"
            f" exact-marginal {mm['exact_marginal']['coverage']:.3f} union-exact {mm['union_exact']['coverage']:.3f}"
            f" (L={mm['union_exact']['certified']:.4f}) eb {mm['union_eb']['certified']:.4f}"
            f" boot {mm['boot_band']['coverage']:.3f} (L={mm['boot_band']['certified']:.4f})"
            f" split-exact {mm['split_exact']['coverage']:.3f} split-wald {mm['split_wald']['coverage']:.3f}"
            f" | bound classical {rec['bounds']['classical']:.4f} paired-local {rec['bounds']['paired_local']:.4f}"
            f" ({rec['seconds']:.0f}s)",
            flush=True,
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="results/selection")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--R", type=int, default=400)
    ap.add_argument("--n_boot", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--only", default="")
    ap.add_argument("--score", default="acc", choices=["acc", "agree"])
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    res = {"alpha": args.alpha, "R": args.R, "n_boot": args.n_boot, "score": args.score, "settings": {}}
    fname = "selection_cached.json" if args.score == "acc" else f"selection_cached_{args.score}.json"
    for i, pool in enumerate(load_pools(args.results, args.score)):
        if args.only and pool["name"] not in args.only.split(","):
            continue
        res["settings"][pool["name"]] = run_pool(pool, args.alpha, args.R, args.n_boot, args.seed + 101 * i)
        with open(os.path.join(args.out, fname), "w") as f:
            json.dump(res, f, indent=1)
    print("wrote", os.path.join(args.out, fname))


if __name__ == "__main__":
    main()
