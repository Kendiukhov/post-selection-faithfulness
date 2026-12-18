"""Statistics on the cached discovery paths (no GPU).

Reads every ``results/pools/<model>/<task>/<engine>_<method>.npz`` written by
``pool_paths.py`` and produces three analyses, each with the pool treated as the
population so that the truth is exact:

``templates``  the template as the unit of replication: the distribution of
               template-level faithfulness, intra-template correlation and
               design effect, and the coverage of prompt-level, cluster-level
               and exact template-level bounds for faithfulness on NEW
               templates;
``rule``       choosing a circuit size: how often the usual rule ("smallest
               circuit whose measured faithfulness reaches the target") returns
               a circuit below the target, against the risk-controlling rule;
``methods``    can a benchmark-style metric separate two discovery methods at
               the evaluation sizes that are used in practice?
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

from psf.exact import (  # noqa: E402
    clopper_pearson_lcb,
    exact_union_lcb,
    icc_oneway,
    kl_lcb,
    product_lcb,
    template_ceiling,
)
from psf.sizing import select_certified, select_expected, select_naive  # noqa: E402

SCORES = ("agree", "ldfid", "top1", "klfid")
LOG_ALPHA = None  # set in main


def score_matrix(d: dict, score: str) -> np.ndarray:
    """Binary per-prompt scores of the protocol (PROTOCOL.md, section 2)."""
    if score in ("agree", "top1"):
        return d[f"pool_{score}"].astype(np.float64)
    if score == "ldfid":
        ld, full = d["pool_ld"].astype(np.float64), d["pool_ld_full"].astype(np.float64)
        return (np.abs(ld - full[:, None]) <= 0.5 * np.abs(full)[:, None]).astype(np.float64)
    if score == "klfid":
        return (d["pool_kl"] <= 0.1).astype(np.float64)
    raise ValueError(score)


def load_pool(path: str) -> dict:
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    d = {k: z[k] for k in z.files if k != "meta"}
    d["meta"] = meta
    d["path"] = path
    return d


def pool_files(root: str) -> list:
    return sorted(glob.glob(os.path.join(root, "*", "*", "*.npz")))


def path_columns(d: dict) -> np.ndarray:
    """Indices of the nested path (drops the mask learner's own circuit), smallest first."""
    K = len(d["meta"]["sizes"])
    own = d["meta"].get("own_index", -1)
    return np.array([k for k in range(K) if k != own])


def by_template(x: np.ndarray, tmpl: np.ndarray):
    """List of per-template row-index arrays, and the template labels."""
    labs, inv = np.unique(tmpl, return_inverse=True)
    return [np.flatnonzero(inv == g) for g in range(labs.size)], labs


# --------------------------------------------------------------------------
# 1. templates as the unit of replication
# --------------------------------------------------------------------------


def template_analysis(d: dict, rng, R: int, alpha: float) -> dict:
    cols = path_columns(d)
    tmpl = d["pool_template"]
    groups, labs = by_template(None, tmpl)
    G_pool = len(groups)
    per = int(np.median([g.size for g in groups]))
    out = {"G_pool": G_pool, "per_template": per, "scores": {}}
    for score in SCORES:
        S = score_matrix(d, score)[:, cols]
        theta_prompt = S.mean(0)
        M = np.stack([S[g].mean(0) for g in groups])  # (G_pool, K) template means
        theta_new = M.mean(0)
        icc = icc_oneway(S, tmpl)
        # reference circuits: the smallest circuit reaching 0.80, 0.90 and 0.95 on the pool
        refs = {}
        for target in (0.80, 0.90, 0.95):
            ok = np.flatnonzero(theta_new >= target)
            if ok.size:
                refs[f"{target:.2f}"] = int(ok[0])
        rec = {
            "sizes": [int(d["meta"]["sizes"][c]) for c in cols],
            "theta_prompt": theta_prompt.tolist(),
            "theta_new": theta_new.tolist(),
            "icc": icc.tolist(),
            "template_sd": M.std(0, ddof=1).tolist(),
            "template_min": M.min(0).tolist(),
            "template_q05": np.quantile(M, 0.05, axis=0).tolist(),
            "frac_templates_below_half": (M < 0.5).mean(0).tolist(),
            "refs": {},
        }
        for name, j in refs.items():
            mj = M[:, j]
            truth = float(theta_new[j])
            cells = []
            for G in (10, 20, 30, 60):
                for k in sorted({min(8, per), per}):
                    cov = {m: 0 for m in ("prompt_wald", "prompt_exact", "cluster_t", "template_exact",
                                          "template_product")}
                    val = {m: [] for m in cov}
                    for _ in range(R):
                        gs = rng.integers(0, G_pool, G)
                        rows = np.concatenate([rng.choice(groups[g], k, replace=True) for g in gs])
                        x = S[rows, j]
                        n = x.size
                        tm = x.reshape(G, k).mean(1)
                        sd = x.std(ddof=1)
                        L = {
                            "prompt_wald": x.mean() - stats.t.ppf(1 - alpha, n - 1) * sd / np.sqrt(n),
                            "prompt_exact": float(clopper_pearson_lcb(x.sum(), n, alpha)),
                            "cluster_t": tm.mean() - stats.t.ppf(1 - alpha, G - 1) * tm.std(ddof=1) / np.sqrt(G),
                            "template_exact": float(kl_lcb(tm.mean(), G, alpha)),
                            "template_product": float(product_lcb(tm[:, None], np.log(alpha), grid=500)[0]),
                        }
                        for m, v in L.items():
                            cov[m] += v <= truth + 1e-12
                            val[m].append(v)
                    cells.append({"G": G, "k": int(k),
                                  "deff": float(1 + (k - 1) * icc[j]),
                                  "ceiling": template_ceiling(G, alpha),
                                  **{f"cov_{m}": cov[m] / R for m in cov},
                                  **{f"lcb_{m}": float(np.mean(val[m])) for m in val}})
            rec["refs"][name] = {
                "column": j, "size": rec["sizes"][j], "theta_new": truth, "icc": float(icc[j]),
                "template_sd": float(mj.std(ddof=1)), "template_min": float(mj.min()),
                "frac_below_half": float((mj < 0.5).mean()),
                "template_means_sorted": np.sort(mj).tolist(), "cells": cells,
            }
        out["scores"][score] = rec
    return out


# --------------------------------------------------------------------------
# 2. choosing a circuit size
# --------------------------------------------------------------------------


def rule_analysis(d: dict, rng, R: int, alpha: float) -> dict:
    cols = path_columns(d)[::-1]  # largest circuit first: the order in which hypotheses are tested
    tmpl = d["pool_template"]
    groups, _ = by_template(None, tmpl)
    G_pool = len(groups)
    per = int(np.median([g.size for g in groups]))
    sizes = np.array([d["meta"]["sizes"][c] for c in cols])
    out = {"sizes_tested_order": sizes.tolist(), "scores": {}}
    for score in SCORES:
        S = score_matrix(d, score)[:, cols]
        N = S.shape[0]
        theta = S.mean(0)
        M = np.stack([S[g].mean(0) for g in groups])
        theta_new = M.mean(0)
        rec = {"theta_prompt": theta.tolist(), "theta_new": theta_new.tolist(), "iid": [], "templates": []}
        for tau in (0.8, 0.9, 0.95):
            ok = np.flatnonzero(theta > tau)
            oracle = int(sizes[ok].min()) if ok.size else None
            for n in (100, 250, 500, 1000):
                st = {"naive_viol": 0, "naive_none": 0, "cert_viol": 0, "cert_none": 0, "rank_viol": 0,
                      "rank_none": 0}
                sz = {"naive": [], "cert": [], "rank": []}
                th = {"naive": 0.0, "cert": 0.0, "rank": 0.0}
                for _ in range(R):
                    X = S[rng.integers(0, N, n)]
                    a = select_naive(X, tau)
                    b = select_certified(X, tau, alpha)["selected"]
                    c = select_expected(X, tau)["selected"]
                    for key, sel in (("naive", a), ("cert", b), ("rank", c)):
                        if sel is None:
                            st[f"{key}_none"] += 1
                            th[key] += 1.0  # the full model is reported
                        else:
                            st[f"{key}_viol"] += theta[sel] <= tau
                            sz[key].append(sizes[sel])
                            th[key] += theta[sel]
                rec["iid"].append({"tau": tau, "n": n, "oracle_size": oracle,
                                   **{k: v / R for k, v in st.items()},
                                   **{f"{k}_mean_theta": v / R for k, v in th.items()},
                                   "naive_median_size": float(np.median(sz["naive"])) if sz["naive"] else None,
                                   "rank_median_size": float(np.median(sz["rank"])) if sz["rank"] else None,
                                   "cert_median_size": float(np.median(sz["cert"])) if sz["cert"] else None})
            okn = np.flatnonzero(theta_new > tau)
            oracle_n = int(sizes[okn].min()) if okn.size else None
            for G in (20, 40, 80):
                k = min(8, per)
                st = {"naive_viol": 0, "naive_none": 0, "cert_viol": 0, "cert_none": 0, "prompt_cert_viol": 0}
                sz = {"naive": [], "cert": []}
                for _ in range(R):
                    gs = rng.integers(0, G_pool, G)
                    rows = np.concatenate([rng.choice(groups[g], k, replace=True) for g in gs])
                    X = S[rows]
                    lab = np.repeat(np.arange(G), k)
                    a = select_naive(X, tau)
                    b = select_certified(X, tau, alpha, groups=lab)["selected"]
                    c = select_certified(X, tau, alpha)["selected"]  # treats prompts as independent
                    for key, sel in (("naive", a), ("cert", b)):
                        if sel is None:
                            st[f"{key}_none"] += 1
                        else:
                            st[f"{key}_viol"] += theta_new[sel] <= tau
                            sz[key].append(sizes[sel])
                    if c is not None:
                        st["prompt_cert_viol"] += theta_new[c] <= tau
                rec["templates"].append({"tau": tau, "G": G, "k": int(k), "oracle_size": oracle_n,
                                         "ceiling": template_ceiling(G, alpha),
                                         **{kk: v / R for kk, v in st.items()},
                                         "naive_median_size": float(np.median(sz["naive"])) if sz["naive"] else None,
                                         "cert_median_size": float(np.median(sz["cert"])) if sz["cert"] else None})
        # simultaneous exact frontier at n = 1000
        ok_all, width = 0, []
        for _ in range(min(R, 300)):
            X = S[rng.integers(0, N, 1000)]
            L = exact_union_lcb(X, alpha)
            ok_all += bool(np.all(L <= theta + 1e-12))
            width.append(float(np.mean(X.mean(0) - L)))
        rec["frontier_n1000"] = {"joint_coverage": ok_all / min(R, 300), "mean_gap": float(np.mean(width))}
        out["scores"][score] = rec
    return out


# --------------------------------------------------------------------------
# 3. can a benchmark metric separate two discovery paths?
#
# Each method was run ONCE here, so this section compares two families of
# returned circuits on shared evaluation prompts.  It says nothing about which
# *method* is better: for that the independent replicate is the discovery set,
# and the comparison is made in analyze_gen.py over replicated discovery runs.
# --------------------------------------------------------------------------


def curve_contribution(d: dict) -> tuple:
    """Per-instance numerator of the area under the faithfulness curve.

    With the normalised logit difference ``F_k = (mean LD_k - e) / (f - e)``,
    the average of ``F_k`` over the path is ``(mean_i a_i - e) / (f - e)`` with
    ``a_i`` the average over the path of the per-instance logit differences, so
    the difference between two methods scored on the same prompts is a mean of
    per-instance differences divided by a common constant.
    """
    cols = path_columns(d)[:-1]  # drop the full model: identical for every method
    a = d["pool_ld"][:, cols].astype(np.float64).mean(1)
    f, e = float(d["pool_ld_full"].mean()), float(d["pool_ld_empty"].mean())
    return a, f - e, (a.mean() - e) / (f - e)


def methods_analysis(files: list, rng, R: int) -> list:
    out = []
    by_key = {}
    for p in files:
        d = load_pool(p)
        m = d["meta"]
        by_key.setdefault((m["model"], m["task"], m["engine"]), {})[m["method"]] = d
    for (model, task, engine), ds in sorted(by_key.items()):
        names = sorted(ds)
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                A, B = ds[names[i]], ds[names[j]]
                if not np.array_equal(A["pool_template"], B["pool_template"]):
                    continue
                a, scale, area_a = curve_contribution(A)
                b, _, area_b = curve_contribution(B)
                diff = (a - b) / scale
                tmpl = A["pool_template"]
                groups, _ = by_template(None, tmpl)
                tm = np.array([diff[g].mean() for g in groups])
                n, G = diff.size, tm.size
                rec = {"model": model, "task": task, "engine": engine, "a": names[i], "b": names[j],
                       "note": "two paths from one discovery run each: a comparison of circuits, not of methods",
                       "area_a": float(area_a), "area_b": float(area_b), "difference": float(diff.mean()),
                       "se_prompt": float(diff.std(ddof=1) / np.sqrt(n)),
                       "se_template": float(tm.std(ddof=1) / np.sqrt(G)),
                       "n": int(n), "G": int(G), "resolve": []}
                truth_sign = np.sign(diff.mean())
                per = int(np.median([g.size for g in groups]))
                for n_eval, G_eval in ((100, 10), (200, 20), (500, 25), (1000, 50), (2000, 100)):
                    k = max(1, n_eval // G_eval)
                    sig_p = sig_t = right = 0
                    for _ in range(R):
                        gs = rng.integers(0, G, G_eval)
                        rows = np.concatenate([rng.choice(groups[g], k, replace=True) for g in gs])
                        x = diff[rows]
                        t_p = x.mean() / (x.std(ddof=1) / np.sqrt(x.size) + 1e-300)
                        xm = x.reshape(G_eval, k).mean(1)
                        t_t = xm.mean() / (xm.std(ddof=1) / np.sqrt(G_eval) + 1e-300)
                        right += np.sign(x.mean()) == truth_sign
                        sig_p += abs(t_p) > stats.t.ppf(0.975, x.size - 1)
                        sig_t += abs(t_t) > stats.t.ppf(0.975, G_eval - 1)
                    rec["resolve"].append({"n": n_eval, "G": G_eval, "k": k, "p_right_sign": right / R,
                                           "p_significant_prompt_level": sig_p / R,
                                           "p_significant_template_level": sig_t / R})
                out.append(rec)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pools", default="results/pools")
    ap.add_argument("--out", default="results/pools_analysis")
    ap.add_argument("--what", default="templates,rule,methods")
    ap.add_argument("--R", type=int, default=500)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    files = pool_files(args.pools)
    what = args.what.split(",")
    rng = np.random.default_rng(args.seed)
    if "templates" in what or "rule" in what:
        res = {}
        for p in files:
            d = load_pool(p)
            m = d["meta"]
            key = f"{m['model']}/{m['task']}/{m['engine']}_{m['method']}"
            res[key] = {"meta": {k: m[k] for k in ("task", "model", "engine", "method", "N", "sizes",
                                                   "n_pool", "n_disc", "own_index")}}
            if "templates" in what:
                res[key]["templates"] = template_analysis(d, rng, args.R, args.alpha)
            if "rule" in what:
                res[key]["rule"] = rule_analysis(d, rng, args.R, args.alpha)
            print("done", key, flush=True)
            with open(os.path.join(args.out, "pools.json"), "w") as f:
                json.dump(res, f)
    if "methods" in what:
        with open(os.path.join(args.out, "methods.json"), "w") as f:
            json.dump(methods_analysis(files, rng, args.R), f, indent=1)
        print("done methods", flush=True)


if __name__ == "__main__":
    main()
