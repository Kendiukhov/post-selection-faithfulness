"""Which rival circuits can the data tell apart?  (no GPU)

Reads the rival classes written by ``rival_class.py`` -- circuits returned by
real discovery runs on different prompt samples, seeds and methods, all scored
on the same pool prompts -- and reports, with the pool as the population:

* **T2 of the protocol.**  For attribution-patching circuits of equal size
  found on 20 independent samples of 100 prompts: how much they overlap, how
  far apart they are in faithfulness (gap) and how often they give different
  outcomes on a prompt (discordance), and with what probability an exact paired
  test separates a pair on an evaluation set of 100 or 1,000 prompts.  Also the
  probability that an evaluation set of that size ranks the pair the wrong way.
* **Near-best sets.**  For the whole class and for each size class: the set of
  circuits that cannot be shown to be more than epsilon worse than another
  (prompt level and template level), what its members have in common, and how
  it compares with the arg-max sets of three constructions.
* **Published versus discovered** (IOI): where the published circuit sits.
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
from scipy import stats

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from psf.baselines import split_confidence_set  # noqa: E402
from psf.identify import best_confidence_set  # noqa: E402
from psf.racing import leader_bet_set, race  # noqa: E402
from psf.trials import eps_best_set, pairwise_table  # noqa: E402


def load(path: str) -> dict:
    z = np.load(path, allow_pickle=False)
    d = {k: z[k] for k in z.files if k != "meta"}
    d["meta"] = json.loads(str(z["meta"]))
    return d


def binary_scores(d: dict) -> dict:
    ld, full = d["pool_ld"].astype(np.float64), d["pool_ld_full"].astype(np.float64)
    return {
        "agree": d["pool_agree"].astype(np.float64),
        "ldfid": (np.abs(ld - full[:, None]) <= 0.5 * np.abs(full)[:, None]).astype(np.float64),
        "top1": d["pool_top1"].astype(np.float64),
        "klfid": (d["pool_kl"] <= 0.1).astype(np.float64),
    }


def jaccard(masks: np.ndarray) -> np.ndarray:
    M = masks.astype(np.float64)
    inter = M @ M.T
    union = M.sum(1)[:, None] + M.sum(1)[None, :] - inter
    return inter / np.maximum(union, 1.0)


def separation(S: np.ndarray, n_eval: int, R: int, rng, alpha: float = 0.05, track=None):
    """For every pair of columns: probability that the exact two-sided paired
    test separates them, and that the sample ranks them against the pool, on an
    evaluation sample of ``n_eval`` prompts drawn from the pool.

    With ``track`` (a boolean ``(m, m)`` matrix of pairs) the share of the
    tracked pairs separated by each evaluation sample is also returned, for the
    Monte Carlo standard error of the mean separation probability."""
    N, m = S.shape
    pop = S.mean(0)
    sign_pop = np.sign(pop[None, :] - pop[:, None])  # [a, b] = +1 if b better
    sep = np.zeros((m, m))
    wrong = np.zeros((m, m))
    per_sample = []
    for _ in range(R):
        X = S[rng.integers(0, N, n_eval)]
        W = (1.0 - X).T @ X
        D = W + W.T
        lo = np.minimum(W, W.T)
        p = np.minimum(1.0, 2.0 * stats.binom.cdf(lo, np.maximum(D, 1.0), 0.5))
        p = np.where(D > 0, p, 1.0)
        sep += p <= alpha
        wrong += (np.sign(W - W.T) == -sign_pop) & (sign_pop != 0)
        if track is not None and track.any():
            per_sample.append(float((p <= alpha)[track].mean()))
    if track is not None:
        return sep / R, wrong / R, np.array(per_sample)
    return sep / R, wrong / R


def bootstrap_over_samples(sep: np.ndarray, pop: np.ndarray, sample_cols, B: int, seed: int) -> dict:
    """Uncertainty of the mean separation probability that comes from the finite
    number of discovery samples: the discovery samples are resampled with
    replacement (each sample contributes the column of the circuit it produced;
    identical circuits share a column), and the mean separation over pairs of
    different circuits whose pool gap is at least 0.01 is recomputed."""
    sample_cols = np.asarray(sample_cols, dtype=np.int64)
    n_samples = sample_cols.size
    rng = np.random.default_rng(seed)
    gap = np.abs(pop[:, None] - pop[None, :])
    vals = []
    for _ in range(B):
        idx = sample_cols[rng.integers(0, n_samples, n_samples)]
        a, b = np.triu_indices(n_samples, 1)
        ia, ib = idx[a], idx[b]
        keep = (ia != ib) & (gap[ia, ib] >= 0.01)
        if keep.any():
            vals.append(float(sep[ia[keep], ib[keep]].mean()))
    vals = np.array(vals)
    return {"B": int(vals.size), "sd": float(vals.std(ddof=1)) if vals.size > 1 else None,
            "lo": float(np.quantile(vals, 0.025)) if vals.size else None,
            "hi": float(np.quantile(vals, 0.975)) if vals.size else None,
            "share_below_half": float((vals < 0.5).mean()) if vals.size else None}


def analyse(d: dict, R: int, eps: float, alpha: float, seed: int) -> dict:
    meta = d["meta"]
    labels, col = meta["labels"], d["column_of_label"]
    masks = np.unpackbits(d["masks"], axis=1)[:, : meta["N"]].astype(bool)
    scores = binary_scores(d)
    tmpl = d["pool_template"]
    rng = np.random.default_rng(seed)
    out = {"task": meta["task"], "n_pool": int(masks.shape[0] and d["pool_agree"].shape[0]),
           "n_circuits": int(masks.shape[0]), "k80": meta["k80"], "k90": meta["k90"],
           "G_pool": int(np.unique(tmpl).size), "T2": {}, "sets": {}, "methods": {}}

    def cols(method, size=None):
        return sorted({int(col[i]) for i, l in enumerate(labels)
                       if l["method"] == method and (size is None or l["size"] == size)})

    # per-method summary
    for meth in sorted({l["method"] for l in labels}):
        c = cols(meth)
        out["methods"][meth] = {
            "n_distinct": len(c), "sizes": sorted({int(masks[j].sum()) for j in c}),
            **{f"{s}_range": [float(scores[s][:, c].mean(0).min()), float(scores[s][:, c].mean(0).max())]
               for s in scores},
        }

    # ---- T2 ------------------------------------------------------------------
    for meth in ("atp", "ig"):
        for tag in ("k80", "k90"):
            c = cols(meth, tag)
            if len(c) < 2:
                continue
            J = jaccard(masks[c])
            iu = np.triu_indices(len(c), 1)
            M = masks[c].astype(np.float64)
            shared = (M @ M.T) / np.maximum(M.sum(1)[:, None], 1.0)  # |A and B| / |A| (equal sizes)
            samp_cols = [c.index(int(col[i])) for i, l in enumerate(labels)
                         if l["method"] == meth and l["size"] == tag and l["sample"] >= 0]
            n_samp = len(samp_cols)
            rec = {"n_distinct": len(c), "size": int(masks[c[0]].sum()), "n_samples": int(n_samp),
                   "jaccard_median": float(np.median(J[iu])), "jaccard_min": float(J[iu].min()),
                   "shared_fraction_median": float(np.median(shared[iu])), "scores": {}}
            for sname in ("agree", "ldfid"):
                S = scores[sname][:, c]
                pop = S.mean(0)
                gap = np.abs(pop[:, None] - pop[None, :])[iu]
                disc = np.array([np.abs(S[:, a] - S[:, b]).mean() for a, b in zip(*iu)])
                cell = {"theta_range": [float(pop.min()), float(pop.max())],
                        "gap_median": float(np.median(gap)), "gap_max": float(gap.max()),
                        "discordance_median": float(np.median(disc)),
                        "frac_pairs_gap_ge_0.01": float((gap >= 0.01).mean()),
                        "gap": gap.tolist(), "discordance": disc.tolist()}
                big_m = np.zeros((len(c), len(c)), dtype=bool)
                big_m[iu] = gap >= 0.01
                for n_eval in (100, 1000):
                    sep, wrong, per = separation(S, n_eval, R, rng, track=big_m)
                    big = gap >= 0.01
                    cell[f"n{n_eval}"] = {
                        "separation_all_pairs": float(sep[iu].mean()),
                        "separation_gap_ge_0.01": float(sep[iu][big].mean()) if big.any() else None,
                        "separation_mc_se": float(per.std(ddof=1) / np.sqrt(per.size)) if per.size > 1 else None,
                        "misranked_gap_ge_0.01": float(wrong[iu][big].mean()) if big.any() else None,
                        "misranked_all_pairs_with_gap": float(wrong[iu][gap > 0].mean()) if (gap > 0).any() else None,
                    }
                    if big.any():
                        # a separate random stream, so that the registered numbers above are unchanged
                        cell[f"n{n_eval}"]["bootstrap_over_samples"] = bootstrap_over_samples(
                            sep, pop, samp_cols, 400, seed + 1000 + n_eval)
                rec["scores"][sname] = cell
            out["T2"][f"{meth}_{tag}"] = rec

    # ---- near-best sets ------------------------------------------------------
    groups = {"all": list(range(masks.shape[0]))}
    for tag in ("k38", "k80", "k90"):
        g = sorted({int(col[i]) for i, l in enumerate(labels) if l["size"] == tag})
        if len(g) > 1:
            groups[tag] = g
    for gname, g in groups.items():
        out["sets"][gname] = {}
        for sname in ("agree", "ldfid"):
            S = scores[sname][:, g]
            pop = S.mean(0)
            best = int(pop.argmax())
            tab = pairwise_table(S, best)
            # the same quantities with the template as the unit: per-template mean differences
            # between the pool-best circuit and every other one
            labs_t, inv_t = np.unique(tmpl, return_inverse=True)
            Mt = np.zeros((labs_t.size, S.shape[1]))
            np.add.at(Mt, inv_t, S)
            Mt /= np.bincount(inv_t)[:, None]
            Dt = Mt[:, [best]] - Mt
            entry = {"m": len(g), "theta_best": float(pop.max()),
                     "template_gap": Dt.mean(0).tolist(), "template_gap_sd": Dt.std(0, ddof=1).tolist(),
                     "info_corrected": tab["info_corrected"].tolist(),
                     "best_label": [l for i, l in enumerate(labels) if col[i] == g[best]][:2],
                     "true_eps_best": int((pop >= pop.max() - eps).sum()),
                     "gap": tab["gap"].tolist(), "discordance": tab["discordance"].tolist(),
                     "info": tab["info"].tolist(), "by_n": []}
            full = {
                "argmax_union": best_confidence_set(S, alpha),
                "argmax_split": split_confidence_set(S, alpha, seed=seed),
                "argmax_leader": leader_bet_set(S, alpha, seed=seed),
                "eps_best": eps_best_set(S, eps, alpha),
                # all near-best circuits jointly: the threshold at which a core read off the set is certified
                "eps_best_all": eps_best_set(S, eps, alpha, cover="all"),
                "eps_best_templates": eps_best_set(S, eps, alpha, groups=tmpl),
                "argmax_templates": best_confidence_set(S, alpha, groups=tmpl),
            }
            entry["full_pool"] = {}
            for k, keep in full.items():
                mem = masks[np.array(g)[keep]]
                J = jaccard(mem)
                iu = np.triu_indices(mem.shape[0], 1)
                entry["full_pool"][k] = {
                    "size": int(keep.sum()),
                    "methods": sorted({l["method"] for i, l in enumerate(labels) if col[i] in set(np.array(g)[keep])}),
                    "jaccard_median_inside": float(np.median(J[iu])) if iu[0].size else None,
                    "core_size": int(mem.all(0).sum()), "hull_size": int(mem.any(0).sum()),
                    "core": [meta["unit_names"][u] for u in np.flatnonzero(mem.all(0))][:60],
                }
            for n in (100, 300, 1000):
                sz = {k: [] for k in ("argmax_union", "argmax_split", "argmax_leader", "eps_best")}
                cov = {k: 0 for k in sz}
                truth = pop >= pop.max() - 1e-12
                truth_eps = pop >= pop.max() - eps
                reps = max(40, R // 4)
                for r in range(reps):
                    X = S[rng.integers(0, S.shape[0], n)]
                    sets = {"argmax_union": best_confidence_set(X, alpha),
                            "argmax_split": split_confidence_set(X, alpha, seed=r),
                            "argmax_leader": leader_bet_set(X, alpha, seed=r),
                            "eps_best": eps_best_set(X, eps, alpha)}
                    for k, keep in sets.items():
                        sz[k].append(int(keep.sum()))
                        cov[k] += bool(keep[truth_eps].all()) if k == "eps_best" else bool(keep[truth].all())
                entry["by_n"].append({"n": n, **{f"size_{k}": float(np.mean(v)) for k, v in sz.items()},
                                      **{f"cover_{k}": cov[k] / reps for k in cov}})
            # where the circuits of interest sit in this class
            entry["named"] = {}
            for i, l in enumerate(labels):
                c = int(col[i])
                if c in g and l["method"] in ("published", "decoy", "atp_heads26", "ig_heads26", "atp_full", "ig_full",
                                              "full_model", "mask"):
                    j = g.index(c)
                    entry["named"][f"{l['method']}_{l['size']}_{l['sample']}"] = {
                        "theta": float(pop[j]), "rank": int((pop > pop[j]).sum()) + 1,
                        "gap_to_best": float(pop.max() - pop[j]),
                        "in_eps_best": bool(full["eps_best"][j]), "in_eps_best_all": bool(full["eps_best_all"][j]),
                        "in_argmax_union": bool(full["argmax_union"][j]),
                        "in_argmax_templates": bool(full["argmax_templates"][j])}
            rc = race(S, alpha, batch=16, seed=seed)
            entry["race"] = {"saving": rc["saving"], "alive": int(rc["alive"].sum())}
            out["sets"][gname][sname] = entry
        if gname == "k38":
            # the published circuit and its size-matched rivals under all four scores (descriptive):
            # value, rank, and the exact paired test against the best circuit of the class on the pool
            allsc = {}
            for sname, Sfull in scores.items():
                S = Sfull[:, g]
                pop = S.mean(0)
                b = int(pop.argmax())
                named = {}
                for i, l in enumerate(labels):
                    c = int(col[i])
                    if c in g and l["method"] in ("published", "decoy", "atp_heads26", "ig_heads26", "atp_full",
                                                  "ig_full"):
                        j = g.index(c)
                        w = float(((S[:, b] == 1) & (S[:, j] == 0)).sum())
                        lo_ = float(((S[:, b] == 0) & (S[:, j] == 1)).sum())
                        p2 = float(min(1.0, 2 * stats.binom.cdf(min(w, lo_), w + lo_, 0.5))) if w + lo_ > 0 else 1.0
                        named[f"{l['method']}_{l['size']}_{l['sample']}"] = {
                            "theta": float(pop[j]), "rank": int((pop > pop[j]).sum()) + 1,
                            "p_vs_best_two_sided": p2, "wins_best": w, "wins_this": lo_}
                allsc[sname] = {"m": len(g), "theta_best": float(pop.max()), "named": named}
            out["sets"][gname]["all_scores"] = allsc
    # the empty circuit (every unit patched): the floor of each score that can be computed from logit differences
    ld_e, ld_f = d["pool_ld_empty"].astype(np.float64), d["pool_ld_full"].astype(np.float64)
    out["empty_circuit"] = {"agree": float(((ld_e > 0) == (ld_f > 0)).mean()),
                            "ldfid": float((np.abs(ld_e - ld_f) <= 0.5 * np.abs(ld_f)).mean())}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rivals", default="results/rivals")
    ap.add_argument("--out", default="results/rivals_analysis")
    ap.add_argument("--R", type=int, default=200)
    ap.add_argument("--eps", type=float, default=0.02)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    res = {}
    for path in sorted(glob.glob(os.path.join(args.rivals, "*", "*_layer.npz"))):
        d = load(path)
        key = f"{d['meta']['model']}/{d['meta']['task']}"
        res[key] = analyse(d, args.R, args.eps, args.alpha, args.seed)
        for name, rec in res[key]["T2"].items():
            a = rec["scores"]["agree"]
            print(f"[{key}] {name}: {rec['n_distinct']} distinct circuits of {rec['size']} units, median Jaccard "
                  f"{rec['jaccard_median']:.2f}; agreement {a['theta_range'][0]:.3f}-{a['theta_range'][1]:.3f}; "
                  f"pairs with gap>=0.01: {a['frac_pairs_gap_ge_0.01']:.2f}; separated at n=100: "
                  f"{a['n100']['separation_gap_ge_0.01']}, at n=1000: {a['n1000']['separation_gap_ge_0.01']}; "
                  f"misranked at n=100: {a['n100']['misranked_gap_ge_0.01']}", flush=True)
        for gname, e in res[key]["sets"].items():
            f = e["agree"]["full_pool"]
            print(f"[{key}] class '{gname}' (m={e['agree']['m']}): arg-max set {f['argmax_union']['size']}/"
                  f"{f['argmax_split']['size']}/{f['argmax_leader']['size']} (union/split/leader), eps-best "
                  f"{f['eps_best']['size']} (true {e['agree']['true_eps_best']}), template-level "
                  f"{f['eps_best_templates']['size']}; core of eps-best {f['eps_best']['core_size']} units", flush=True)
        with open(os.path.join(args.out, "rivals.json"), "w") as fh:
            json.dump(res, fh)
    print("wrote", os.path.join(args.out, "rivals.json"))


if __name__ == "__main__":
    main()
