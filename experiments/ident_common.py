"""Shared analysis for the structural-inference experiments.

A *class* is a dict with

``scores``       name -> (N_pool, m) array of per-instance scores in [0, 1]
``membership``   (m, P) boolean array, hypothesis x component
``sizes``        (m,) the quantity budgets are expressed in
``components``   list of P names
``labels``       list of m names
``budgets``      list of size budgets to analyse
``n_grid``       sample sizes for the replicated study

The pool is treated as the population: the best circuits under each budget are
known exactly, so coverage and the rate of false component certificates are
measured, not assumed.

Three constructions of the confidence set are run side by side:

``union``  exact paired tests with a Bonferroni factor (``psf.identify``);
           ``union_core`` uses the threshold at which the components in every
           (and in no) member are certified jointly, ``union_all`` the
           threshold that keeps every maximiser jointly.  The plain ``union``,
           ``split``, ``leader`` and ``mcs`` sets cover each maximiser
           separately; the component error rates reported for them show what
           happens when components are nevertheless read off such sets
``split``  rival nominated on half of the data, tested on the other half
           (after Kim and Ramdas, 2025); exact for binary scores
``leader`` one betting process per candidate against the running leader
           (``psf.racing.leader_bet_set``); anytime-valid, no correction over
           rivals; binary scores (falls back to ``split`` otherwise)
``mcs``    bootstrap model confidence set (Hansen, Lunde and Nason, 2011);
           asymptotic

together with the bootstrap *inclusion frequency* of every component in the
best-scoring circuit, the stability-style evidence that the paper contrasts
with necessity.
"""

from __future__ import annotations

import numpy as np

from psf.baselines import inclusion_frequency, model_confidence_set, split_confidence_set
from psf.identify import (best_confidence_set, certified_components, core_and_hull, gap_and_discordance,
                          necessity_values)

METHODS = ("union", "union_core", "union_all", "split", "leader", "mcs")


def _set(method: str, X: np.ndarray, alpha: float, cand: np.ndarray, seed: int, n_boot: int, memb=None):
    if method == "union":
        return best_confidence_set(X, alpha, candidates=cand)
    if method == "union_core":  # the threshold at which core and excluded components are certified jointly
        return certified_components(X, memb, alpha, candidates=cand, cover="core")["keep"]
    if method == "union_all":  # covers every maximiser jointly: needed for statements about components
        return best_confidence_set(X, alpha, candidates=cand, cover="all")
    if method == "split":
        return split_confidence_set(X, alpha, candidates=cand, seed=seed)
    if method == "leader":  # anytime-valid, no correction over rivals; binary scores only
        from psf.exact import is_binary
        from psf.racing import leader_bet_set

        if not is_binary(X[:, cand]):
            return split_confidence_set(X, alpha, candidates=cand, seed=seed)
        return leader_bet_set(X, alpha, candidates=cand, seed=seed)
    if method == "mcs":
        return model_confidence_set(X, alpha, candidates=cand, n_boot=n_boot, seed=seed)
    raise ValueError(method)


def analyse_class(cls: dict, score: str, alpha: float = 0.05, R: int = 300, seed: int = 0,
                  methods=METHODS, R_mcs: int = 100, n_boot: int = 300,
                  stability_reps: int = 40) -> dict:
    S = np.asarray(cls["scores"][score], dtype=np.float64)
    N_pool, m = S.shape
    memb, sizes, comps = cls["membership"], np.asarray(cls["sizes"]), cls["components"]
    P = len(comps)
    pop = S.mean(0)
    rng = np.random.default_rng(seed)
    out = {"score": score, "pool": int(N_pool), "m": int(m), "budgets": []}

    for b in cls["budgets"]:
        cand = sizes <= b
        if cand.sum() < 2:
            continue
        best = pop[cand].max()
        best_mask = cand & (pop >= best - 1e-12)
        j_best = int(np.flatnonzero(best_mask)[0])
        gap, disc = gap_and_discordance(S, j_best)
        rivals = np.flatnonzero(cand & ~best_mask)
        closest = rivals[np.argsort(gap[rivals])[:5]] if rivals.size else np.array([], dtype=int)
        truth_in = memb[best_mask].all(0)
        truth_any = memb[best_mask].any(0)

        rec = {
            "budget": int(b),
            "class_size": int(cand.sum()),
            "pop_best": {
                "labels": [cls["labels"][i] for i in np.flatnonzero(best_mask)][:10],
                "n_best": int(best_mask.sum()),
                "theta": float(best),
                "n_within_0.005": int((cand & (pop >= best - 0.005)).sum()),
                "n_within_0.01": int((cand & (pop >= best - 0.01)).sum()),
                "n_within_0.02": int((cand & (pop >= best - 0.02)).sum()),
            },
            "closest_rivals": [
                {"label": cls["labels"][i], "gap": float(gap[i]), "discordance": float(disc[i]),
                 "d_over_gap2": float(disc[i] / gap[i] ** 2) if gap[i] > 0 else None}
                for i in closest
            ],
            "truth": {"in_every_best": [c for c, f in zip(comps, truth_in) if f],
                      "in_no_best": [c for c, f in zip(comps, truth_any) if not f]},
            "full_pool": {},
            "by_n": [],
        }

        # the whole pool, analysed as one large sample
        for method in methods:
            keep = _set(method, S, alpha, cand, seed, max(n_boot, 500), memb)
            core, hull = core_and_hull(memb, keep)
            rec["full_pool"][method] = {
                "set_size": int(keep.sum()),
                "members": [cls["labels"][i] for i in np.flatnonzero(keep)][:30],
                "core": [c for c, f in zip(comps, core) if f],
                "excluded": [c for c, f in zip(comps, hull) if not f],
                "undetermined": [c for c, cf, hf in zip(comps, core, hull) if hf and not cf],
            }
        nec = necessity_values(S, memb, alpha, candidates=cand)
        rec["full_pool"]["necessity"] = {
            c: [None if np.isnan(v[k]) else float(v[k]) for v in (nec["lower"], nec["point"], nec["upper"])]
            for k, c in enumerate(comps)
        }

        for n in cls["n_grid"]:
            if n > N_pool:
                continue
            cell = {"n": int(n), "methods": {}}
            draws = [rng.integers(0, N_pool, n) for _ in range(R)]
            for method in methods:
                reps = R_mcs if method == "mcs" else R
                cov_each = cov_all = single = false_core = false_excl = 0
                size, ident = [], []
                core_freq, excl_freq = np.zeros(P), np.zeros(P)
                for r in range(reps):
                    keep = _set(method, S[draws[r]], alpha, cand, r, n_boot, memb)
                    core, hull = core_and_hull(memb, keep)
                    cov_each += bool(keep[j_best])
                    cov_all += bool(keep[best_mask].all())
                    size.append(int(keep.sum()))
                    single += bool(keep.sum() == 1)
                    ident.append(float((core.sum() + (~hull).sum()) / P))
                    core_freq += core
                    excl_freq += ~hull
                    false_core += bool((core & ~truth_in).any())
                    false_excl += bool((~hull & truth_in).any())
                cell["methods"][method] = {
                    "reps": reps,
                    "coverage_each": cov_each / reps,
                    "coverage_all": cov_all / reps,
                    "mean_set_size": float(np.mean(size)),
                    "median_set_size": float(np.median(size)),
                    "p_singleton": single / reps,
                    "mean_identified": float(np.mean(ident)),
                    "core_freq": {c: float(f / reps) for c, f in zip(comps, core_freq)},
                    "excluded_freq": {c: float(f / reps) for c, f in zip(comps, excl_freq)},
                    "false_core_rate": false_core / reps,  # a core component that some best circuit lacks
                    "false_excluded_rate": false_excl / reps,  # an excluded component that every best circuit has
                    "false_core_rate_weak": false_core_weak / reps,  # a core component in no best circuit
                    "false_excluded_rate_strong": false_excl_strong / reps,  # an excluded one in some best circuit
                }
            # stability-style evidence on the same samples
            freq = np.zeros(P)
            stable = np.zeros(P)
            for r in range(min(stability_reps, R)):
                f = inclusion_frequency(S[draws[r]], memb, candidates=cand, n_boot=200, seed=r)["frequency"]
                freq += f
                stable += f >= 0.9
            k = min(stability_reps, R)
            cell["inclusion_frequency"] = {c: float(v / k) for c, v in zip(comps, freq)}
            cell["p_inclusion_at_least_0.9"] = {c: float(v / k) for c, v in zip(comps, stable)}
            rec["by_n"].append(cell)
        out["budgets"].append(rec)
    return out


def describe(name: str, score: str, res: dict) -> None:
    """Print a one-line summary per budget."""
    for rec in res["budgets"]:
        fp = rec["full_pool"]
        line = " ".join(
            f"n={c['n']}:" + ",".join(
f"{mth[:1] + mth[-1:]}={c['methods'][mth]['mean_set_size']:.1f}/{c['methods'][mth]['coverage_all']:.2f}"
                for mth in c["methods"])
            for c in rec["by_n"])
        print(f"[{name}/{score}] budget<={rec['budget']} |class|={rec['class_size']} "
              f"union set={fp['union']['set_size']} core={fp['union']['core']} "
              f"excluded={fp['union']['excluded']} | split set={fp.get('split', {}).get('set_size')} | "
              f"size/coverage {line}", flush=True)
