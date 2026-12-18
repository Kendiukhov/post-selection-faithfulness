"""Validation where the truth is known for every circuit (no GPU).

Each model of the ground-truth suite (``groundtruth_models.py``) has ten
attention heads; all 1,024 subsets were scored on one pool of 20,000 inputs.
With the pool as the population the faithfulness of every circuit is known
exactly, so every statement the procedures make can be checked: is the best
circuit in the set, is a certified component in every best circuit, is a
component declared necessary really necessary relative to its rivals, is a
named substitute really within the tolerance, is a certified cut set a cut
set.

For each model and each size budget ``k`` (the class is every non-empty subset
of at most ``k`` heads) the script reports, over samples drawn from the pool:

sets      coverage and size of the confidence sets (three thresholds of the
          exact paired set, the split-sample set, the leader-bet set, the
          tolerance set), and the rates of false component statements;
cut sets  minimal cut sets of size one and two read off the tolerance set that
          keeps all near-best circuits, against the true ones;
verdicts  for a circuit chosen on a separate discovery sample, three-way
          verdicts for each of its heads against three rival classes: the
          knock-out alone, the knock-out plus every single swap, and every
          circuit of the class that avoids the head.  The truth is computed
          for each rival class separately, which shows directly how a
          necessity claim depends on the rivals.
"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "2")

import argparse
import glob
import json
import sys
import zlib
from itertools import combinations

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from psf.baselines import split_confidence_set  # noqa: E402
from psf.exact import clopper_pearson_lcb, clopper_pearson_ucb  # noqa: E402
from psf.identify import mcnemar_pvalues  # noqa: E402
from psf.racing import leader_bet_set  # noqa: E402
from psf.trials import eps_best_set  # noqa: E402


def truth_for_class(theta: np.ndarray, memb: np.ndarray, eps: float) -> dict:
    best = theta.max()
    is_best = theta >= best - 1e-12
    near = theta >= best - eps
    P = memb.shape[1]
    nu = np.full(P, np.nan)
    for j in range(P):
        w = memb[:, j]
        if w.all() or not w.any():
            continue
        nu[j] = theta[w].max() - theta[~w].max()
    return {"best": float(best), "is_best": is_best, "near": near,
            "in_every_best": memb[is_best].all(0), "in_some_best": memb[is_best].any(0),
            "in_every_near": memb[near].all(0), "in_some_near": memb[near].any(0), "necessity": nu}


def true_cut(theta: np.ndarray, memb: np.ndarray, near: np.ndarray, T: tuple) -> bool:
    """T is a cut set iff every near-best circuit contains a head of T."""
    return bool(memb[near][:, list(T)].any(axis=1).all())


def cut_sets_upto2(memb_kept: np.ndarray) -> list:
    """Minimal sets of one or two heads that meet every member of a set of circuits."""
    P = memb_kept.shape[1]
    singles = [(j,) for j in range(P) if memb_kept[:, j].all()]
    s = {j for (j,) in singles}
    pairs = [(a, b) for a, b in combinations(range(P), 2)
             if a not in s and b not in s and (memb_kept[:, a] | memb_kept[:, b]).all()]
    return singles + pairs


def sets_study(S: np.ndarray, theta: np.ndarray, memb: np.ndarray, eps: float, alpha: float, ns, R: int,
               rng, with_eps: bool) -> list:
    N_pool, m = S.shape
    tr = truth_for_class(theta, memb, eps)
    j_best = int(np.flatnonzero(tr["is_best"])[0])
    P = memb.shape[1]
    n0 = int((memb.any(0) & ~memb.all(0)).sum())
    q = min(m, max(2, n0))
    levels = {"union": alpha / (m - 1), "union_core": alpha / (q * (m - 1)), "union_all": alpha / (m * (m - 1))}
    true_single = [(j,) for j in range(P) if true_cut(theta, memb, tr["near"], (j,))]
    true_pairs = [T for T in combinations(range(P), 2)
                  if true_cut(theta, memb, tr["near"], T) and not any((j,) in true_single for j in T)]
    out = []
    for n in ns:
        acc = {}
        def add(name, keep, kind="best"):
            a = acc.setdefault(name, {"cover_fixed": 0, "cover_all": 0, "size": 0.0, "false_core": 0,
                                      "false_core_weak": 0, "false_excluded": 0, "false_excluded_weak": 0,
                                      "core_size": 0.0, "reps": 0})
            target = tr["is_best"] if kind == "best" else tr["near"]
            a["reps"] += 1
            a["cover_fixed"] += bool(keep[j_best])
            a["cover_all"] += bool(keep[target].all())
            a["size"] += keep.sum()
            core, hull = memb[keep].all(0), memb[keep].any(0)
            every = tr["in_every_best"] if kind == "best" else tr["in_every_near"]
            some = tr["in_some_best"] if kind == "best" else tr["in_some_near"]
            a["false_core"] += bool((core & ~every).any())  # certified in every best, but some best lacks it
            a["false_core_weak"] += bool((core & ~some).any())
            a["false_excluded"] += bool((~hull & some).any())  # certified in no best, but some best has it
            a["false_excluded_weak"] += bool((~hull & every).any())
            a["core_size"] += core.sum()
        cuts = {"reps": 0, "false": 0, "found_single": 0.0, "found_pair": 0.0}
        for r in range(R):
            X = S[rng.integers(0, N_pool, n)].astype(np.float64)
            Pm = mcnemar_pvalues(X)
            pmin = Pm.min(axis=1)
            for name, lev in levels.items():
                add(name, pmin > lev)
            add("split", split_confidence_set(X, alpha, seed=r))
            add("leader", leader_bet_set(X, alpha, seed=r))
            if with_eps:
                add("eps_each", eps_best_set(X, eps, alpha), kind="near")
                keep_all = eps_best_set(X, eps, alpha, cover="all")
                add("eps_all", keep_all, kind="near")
                found = cut_sets_upto2(memb[keep_all])
                cuts["reps"] += 1
                cuts["false"] += any(not true_cut(theta, memb, tr["near"], T) for T in found)
                cuts["found_single"] += sum(T in true_single for T in found)
                cuts["found_pair"] += sum(T in true_pairs for T in found)
        row = {"n": int(n), "m": int(m), "n_best": int(tr["is_best"].sum()), "n_near": int(tr["near"].sum()),
               "true_core": int(tr["in_every_best"].sum()), "true_single_cuts": len(true_single),
               "true_pair_cuts": len(true_pairs), "methods": {}}
        for name, a in acc.items():
            k = a["reps"]
            row["methods"][name] = {
                "coverage_fixed": a["cover_fixed"] / k, "coverage_all": a["cover_all"] / k,
                "mean_size": a["size"] / k, "mean_core_size": a["core_size"] / k,
                "false_core": a["false_core"] / k, "false_core_weak": a["false_core_weak"] / k,
                "false_excluded": a["false_excluded"] / k, "false_excluded_weak": a["false_excluded_weak"] / k}
        if cuts["reps"]:
            row["cut_sets"] = {"false_rate": cuts["false"] / cuts["reps"],
                               "single_found": cuts["found_single"] / cuts["reps"],
                               "pair_found": cuts["found_pair"] / cuts["reps"]}
        out.append(row)
    return out


def verdict_bounds(inc: np.ndarray, Riv: np.ndarray, gamma: float):
    """A (lower bound on the smallest drop), B (upper bound), and the rival attaining B."""
    n, r = Riv.shape
    n10 = (inc[:, None] * (1.0 - Riv)).sum(0)
    n01 = ((1.0 - inc[:, None]) * Riv).sum(0)
    lo = clopper_pearson_lcb(n10, n, gamma / 2) - clopper_pearson_ucb(n01, n, gamma / 2)
    g2 = gamma / r
    hi = clopper_pearson_ucb(n10, n, g2 / 2) - clopper_pearson_lcb(n01, n, g2 / 2)
    return float(lo.min()), float(hi.min()), int(hi.argmin())


def verdict_study(S: np.ndarray, theta: np.ndarray, memb: np.ndarray, sizes: np.ndarray, in_class: np.ndarray,
                  eps: float, alpha: float, ns, R: int, n_disc: int, rng) -> list:
    N_pool, P = S.shape[0], memb.shape[1]
    cls = np.flatnonzero(in_class)
    index_of = {tuple(np.flatnonzero(memb[i])): i for i in range(memb.shape[0])}
    out = []
    for n in ns:
        agg = {rc: {"fwer": 0, "necessary": 0, "replaceable": 0, "unresolved": 0, "true_necessary": 0,
                    "true_replaceable": 0, "false_necessary": 0, "false_replaceable": 0, "components": 0}
               for rc in ("knockout", "swap", "class")}
        misleading_truth = misleading_sample = total = 0
        inc_sizes, inc_gap = [], []
        for r in range(R):
            Xd = S[rng.integers(0, N_pool, n_disc)][:, cls].astype(np.float64)
            md = Xd.mean(0)
            cand = np.flatnonzero(md >= md.max() - 1e-12)
            inc_idx = int(cls[cand[np.argmin(sizes[cls][cand])]])  # best on discovery, smallest if tied
            heads = list(np.flatnonzero(memb[inc_idx]))
            K = len(heads)
            if K == 0:
                continue
            inc_sizes.append(K)
            inc_gap.append(float(theta[cls].max() - theta[inc_idx]))
            rows = rng.integers(0, N_pool, n)
            Srows = S[rows]
            inc = Srows[:, inc_idx].astype(np.float64)
            gamma = alpha / (2 * K)
            verdict = {}
            for rc in agg:
                any_false = False
                for j in heads:
                    base = tuple(h for h in heads if h != j)
                    if rc == "knockout":
                        riv = [index_of[base]]
                    elif rc == "swap":
                        riv = [index_of[base]] + [index_of[tuple(sorted(base + (u,)))] for u in range(P)
                                                  if u not in heads]
                    else:
                        riv = [int(i) for i in cls if not memb[i, j]]
                    riv = np.asarray(riv)
                    A, B, kB = verdict_bounds(inc, Srows[:, riv].astype(np.float64), gamma)
                    gaps = theta[inc_idx] - theta[riv]
                    nu = float(gaps.min())
                    a = agg[rc]
                    a["components"] += 1
                    a["true_necessary"] += nu > eps
                    a["true_replaceable"] += nu < eps
                    if A > eps:
                        v = "necessary"
                        bad = nu <= eps
                        a["false_necessary"] += bad
                    elif B < eps:
                        v = "replaceable"
                        bad = gaps[kB] >= eps
                        a["false_replaceable"] += bad
                    else:
                        v, bad = "unresolved", False
                    a[v] += 1
                    any_false = any_false or bool(bad)
                    verdict[(rc, j)] = (v, nu)
                agg[rc]["fwer"] += any_false
            for j in heads:
                total += 1
                # the knock-out says the head matters (true drop above eps) but some circuit of the
                # class without it is within eps: the head is replaceable once rivals are allowed
                misleading_truth += (verdict[("knockout", j)][1] > eps) and (verdict[("class", j)][1] < eps)
                misleading_sample += (verdict[("knockout", j)][0] == "necessary") and \
                                     (verdict[("class", j)][0] == "replaceable")
        row = {"n": int(n), "n_disc": int(n_disc), "replicates": R, "incumbent_size_mean": float(np.mean(inc_sizes)),
               "incumbent_gap_to_best_mean": float(np.mean(inc_gap)),
               "knockout_necessary_but_replaceable_in_class_truth": misleading_truth / max(total, 1),
               "knockout_necessary_but_replaceable_in_class_declared": misleading_sample / max(total, 1),
               "rival_classes": {}}
        for rc, a in agg.items():
            c = max(a["components"], 1)
            row["rival_classes"][rc] = {
                "familywise_error": a["fwer"] / R, "necessary": a["necessary"] / c,
                "replaceable": a["replaceable"] / c, "unresolved": a["unresolved"] / c,
                "truly_necessary": a["true_necessary"] / c, "truly_replaceable": a["true_replaceable"] / c,
                "false_necessary_per_component": a["false_necessary"] / c,
                "false_replaceable_per_component": a["false_replaceable"] / c}
        out.append(row)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/groundtruth")
    ap.add_argument("--out", default="results/groundtruth_analysis")
    ap.add_argument("--budgets", default="3,5")
    ap.add_argument("--ns", default="300,1000,3000")
    ap.add_argument("--R", type=int, default=200)
    ap.add_argument("--eps", type=float, default=0.02)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--n_disc", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--only", default="")
    ap.add_argument("--exclude", default="", help="skip models whose name contains this text")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    ns = [int(x) for x in args.ns.split(",")]
    res = {}
    for path in sorted(glob.glob(os.path.join(args.dir, "gt_*.npz"))):
        name = os.path.splitext(os.path.basename(path))[0]
        if name.startswith("._") or args.only not in name or (args.exclude and args.exclude in name):
            continue
        z = np.load(path, allow_pickle=False)
        S_all, theta_all = z["all"], z["theta_all"].astype(np.float64)
        memb_all, sizes_all = z["membership"].astype(bool), z["sizes"].astype(int)
        heads = [str(h) for h in z["head_names"]]
        rng = np.random.default_rng([args.seed, zlib.crc32(name.encode())])  # stable across processes
        entry = {"heads": heads, "n_pool": int(S_all.shape[0]), "theta_full": float(theta_all[-1]), "budgets": {}}
        for k in [int(x) for x in args.budgets.split(",")]:
            in_class = (sizes_all >= 1) & (sizes_all <= k)
            cls = np.flatnonzero(in_class)
            S, theta, memb = S_all[:, cls], theta_all[cls], memb_all[cls]
            tr = truth_for_class(theta, memb, args.eps)
            b = {"m": int(cls.size), "best": tr["best"], "n_best": int(tr["is_best"].sum()),
                 "n_near": int(tr["near"].sum()),
                 "in_every_best": [h for h, f in zip(heads, tr["in_every_best"]) if f],
                 "in_every_near": [h for h, f in zip(heads, tr["in_every_near"]) if f],
                 "necessity": {h: (None if np.isnan(v) else float(v)) for h, v in zip(heads, tr["necessity"])}}
            # the near-best sets and cut sets need all pairwise bounds: done for classes of up to 700 circuits;
            # the class of all 1,023 circuits is analysed with fewer replicates
            R_k = args.R if cls.size <= 700 else max(60, args.R // 2)
            b["replicates"] = R_k
            b["sets"] = sets_study(S, theta, memb, args.eps, args.alpha, ns, R_k, rng, with_eps=cls.size <= 700)
            b["verdicts"] = verdict_study(S_all, theta_all, memb_all, sizes_all, in_class, args.eps, args.alpha,
                                          ns, max(60, R_k // 2), args.n_disc, rng)
            entry["budgets"][str(k)] = b
            s1 = b["sets"][1]["methods"]
            v1 = b["verdicts"][1]
            print(f"[{name}] budget {k}: m={b['m']}, {b['n_best']} best, {b['n_near']} within {args.eps}; n={ns[1]}: "
                  f"coverage union {s1['union']['coverage_fixed']:.3f} split {s1['split']['coverage_fixed']:.3f} "
                  f"leader {s1['leader']['coverage_fixed']:.3f}; sizes {s1['union']['mean_size']:.1f}/"
                  f"{s1['split']['mean_size']:.1f}/{s1['leader']['mean_size']:.1f}; false core: plain "
                  f"{s1['union']['false_core']:.3f}, core threshold {s1['union_core']['false_core']:.3f}; verdict "
                  f"family-wise error (knock-out / swaps / class): "
                  f"{v1['rival_classes']['knockout']['familywise_error']:.3f} / "
                  f"{v1['rival_classes']['swap']['familywise_error']:.3f} / "
                  f"{v1['rival_classes']['class']['familywise_error']:.3f}; heads the knock-out calls necessary "
                  f"that the class replaces: {v1['knockout_necessary_but_replaceable_in_class_truth']:.2f}",
                  flush=True)
            res[name] = entry
            with open(os.path.join(args.out, "groundtruth.json"), "w") as f:
                json.dump(res, f)
        res[name] = entry
    print("wrote", os.path.join(args.out, "groundtruth.json"))


if __name__ == "__main__":
    main()
