"""Numerical checks of the theoretical results (no GPU, no model).

Each check either computes a quantity exactly (by enumeration over binomial
laws) or simulates a design chosen to make the result fail if it were wrong.
One JSON file per check is written to ``results/theory_checks``.

    python experiments/theory_checks.py [check ...]

Checks
------
budget      what a search can certify for a circuit that is perfect on the
            sample, and what happens to a rule that ignores the budget
wald        exact coverage of normal-theory lower bounds near the boundary
resolution  the sample size at which a rival leaves the confidence set,
            against the discordance-information prediction and the explicit bound
ties        exact ties: per-maximiser versus joint coverage, and the rate of
            false component certificates under three thresholds
sets        size and coverage of four confidence-set constructions in three regimes
templates   prompt-level versus template-level bounds under template-to-template
            variation; the template ceilings; the power limit for ordering
verdicts    family-wise error of the three-way component verdicts at the
            least favourable configuration
sizerule    the usual size rule versus fixed-sequence certification
anytime     validity of the leader-bet set and of racing under continuous monitoring
"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "2")

import argparse
import json
import math
import sys
import time

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from psf.baselines import model_confidence_set, split_confidence_set  # noqa: E402
from psf.exact import (  # noqa: E402
    clopper_pearson_lcb,
    clopper_pearson_ucb,
    exact_union_lcb,
    kl_bernoulli,
    kl_lcb,
    product_lcb,
    template_ceiling,
    template_ceiling_icc,
)
from psf.identify import best_confidence_set, identification_sample_size  # noqa: E402
from psf.racing import leader_bet_set, race  # noqa: E402
from psf.sizing import select_certified, select_expected, select_naive  # noqa: E402
from psf.trials import component_verdicts  # noqa: E402

ALPHA = 0.05
OUT = "results/theory_checks"


def save(name: str, obj) -> None:
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, f"{name}.json"), "w") as f:
        json.dump(obj, f, indent=1)
    print(f"[{name}] wrote {os.path.join(OUT, name + '.json')}", flush=True)


# --------------------------------------------------------------------------
# budget
# --------------------------------------------------------------------------


def check_budget(R: int, rng) -> None:
    """A circuit that is perfect on all n prompts, found by a search over m."""
    table = []
    for n in (100, 300, 1000, 3000):
        for m in (1, 10, 100, 840, 10**4, 10**6, 10**9):
            same = (ALPHA / m) ** (1.0 / n)
            f_star = math.log(1 / ALPHA) / math.log(m / ALPHA)
            table.append({"n": n, "m": m, "certified_same_data": same, "shortfall": 1 - same,
                          "holdout_fraction_threshold": f_star,
                          "certified_holdout_half": ALPHA ** (1.0 / (n / 2))})
    # the Occam bound attains the budget on the perfect-column family
    S = np.ones((200, 3))
    prior = np.array([0.7, 0.2, 0.1])
    got = exact_union_lcb(S, ALPHA, log_prior=np.log(prior))
    attain = {"prior": prior.tolist(), "certified": got.tolist(),
              "predicted": ((ALPHA * prior) ** (1 / 200)).tolist(),
              "sum_t_pow_n": float(np.sum(got ** 200)), "alpha": ALPHA}
    # a rule that ignores the budget: the uncorrected exact bound at the arg-max.
    # Columns are independent Bernoulli(t) with t just below alpha^(1/n); the rule
    # errs whenever some column is perfect.
    sim = []
    n = 60
    for m in (1, 5, 20, 100):
        t_unc = ALPHA ** (1 / n) - 1e-9
        t_occ = (ALPHA / m) ** (1 / n) - 1e-9
        row = {"n": n, "m": m}
        for label, t in (("uncorrected", t_unc), ("occam", t_occ)):
            X = rng.binomial(n, t, size=(R, m))
            best = X.max(axis=1)
            delta = ALPHA if label == "uncorrected" else ALPHA / m
            L = clopper_pearson_lcb(best, n, delta)
            row[f"error_{label}"] = float(np.mean(L > t))
            row[f"exact_{label}"] = 1 - (1 - t**n) ** m
        sim.append(row)
        print(f"[budget] n={n} m={m}: uncorrected rule errs {row['error_uncorrected']:.3f} "
              f"(exact {row['exact_uncorrected']:.3f}); budgeted rule {row['error_occam']:.3f} "
              f"(exact {row['exact_occam']:.3f})", flush=True)
    save("budget", {"alpha": ALPHA, "table": table, "attainment": attain, "ignoring_the_budget": sim})


# --------------------------------------------------------------------------
# wald
# --------------------------------------------------------------------------


def check_wald() -> None:
    """Exact coverage of one-sided 95% lower bounds for a circuit fixed in advance."""
    z = stats.norm.ppf(1 - ALPHA)
    rows = []
    for theta in (0.9, 0.95, 0.99, 0.9978, 0.999):
        for n in (50, 100, 250, 500, 1000, 2000, 5000, 20000):
            x = np.arange(n + 1)
            pmf = stats.binom.pmf(x, n, theta)
            ph = x / n
            wald = ph - z * np.sqrt(ph * (1 - ph) / n)
            tq = stats.t.ppf(1 - ALPHA, n - 1)
            tb = ph - tq * np.sqrt(ph * (1 - ph) / (n - 1))
            denom = 1 + z * z / n
            wilson = (ph + z * z / (2 * n) - z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n))) / denom
            cp = clopper_pearson_lcb(x, n, ALPHA)
            rows.append({"theta": theta, "n": n, "cap": 1 - theta**n,
                         "wald": float(pmf[wald <= theta].sum()), "t": float(pmf[tb <= theta].sum()),
                         "wilson": float(pmf[wilson <= theta].sum()),
                         "clopper_pearson": float(pmf[cp <= theta].sum())})
    for r in rows:
        assert r["wald"] <= r["cap"] + 1e-9 and r["t"] <= r["cap"] + 1e-9
        assert r["clopper_pearson"] >= 1 - ALPHA - 1e-9
    worst = min(rows, key=lambda r: r["wald"])
    print(f"[wald] {len(rows)} cells; Wald and t coverage never exceed 1 - theta^n; lowest Wald coverage "
          f"{worst['wald']:.3f} at theta={worst['theta']}, n={worst['n']}; exact bound always >= 0.95", flush=True)
    save("wald", {"alpha": ALPHA, "rows": rows})


# --------------------------------------------------------------------------
# resolution
# --------------------------------------------------------------------------


def exclusion_probability(n: int, d: float, r: float, level: float) -> float:
    """Exact probability that a rival with discordance d and win-rate (1+r)/2 for
    the best circuit is excluded by the exact paired test at ``level``."""
    mu, sd = n * d, math.sqrt(n * d * (1 - d))
    lo, hi = max(0, int(mu - 9 * sd - 5)), min(n, int(mu + 9 * sd + 5))
    D = np.arange(lo, hi + 1)
    pD = stats.binom.pmf(D, n, d)
    # smallest w with P(Bin(D, 1/2) >= w) <= level
    w = stats.binom.isf(level, D, 0.5) + 1
    ok = stats.binom.sf(w - 1, D, 0.5) <= level
    w = np.where(ok, w, D + 1)
    # isf can be one too large; step down while still valid
    down = stats.binom.sf(w - 2, D, 0.5) <= level
    w = np.where(down & (w - 1 >= 0), w - 1, w)
    power = stats.binom.sf(w - 1, D, (1 + r) / 2)
    power = np.where(w > D, 0.0, power)
    return float((pD * power).sum())


def n_for_power(d: float, r: float, level: float, target: float) -> int:
    lo, hi = 1, 2
    while exclusion_probability(hi, d, r, level) < target:
        hi *= 2
        if hi > 2**34:
            return -1
    while hi - lo > max(1, lo // 400):
        mid = (lo + hi) // 2
        if exclusion_probability(mid, d, r, level) >= target:
            hi = mid
        else:
            lo = mid
    return hi


def check_resolution() -> None:
    rows = []
    for m in (2, 128, 10**4, 10**6):
        level = ALPHA / max(m - 1, 1)
        for d in (0.005, 0.02, 0.05, 0.2, 0.5):
            for r in (0.05, 0.1, 0.2, 0.5, 1.0):
                gap = r * d
                info = d * float(kl_bernoulli((1 + r) / 2, 0.5))
                n_star = math.log(1 / level) / info
                n50 = n_for_power(d, r, level, 0.5)
                n90 = n_for_power(d, r, level, 0.9)
                bound = identification_sample_size(d, gap, m, ALPHA, 0.1)
                rows.append({"m": m, "d": d, "r": r, "gap": gap, "information": info, "n_star": n_star,
                             "n50": n50, "n90": n90, "bound_D2_beta0.1": bound,
                             "ratio_n50": n50 / n_star, "ratio_bound": bound / n90})
    r50 = np.array([x["ratio_n50"] for x in rows])
    rb = np.array([x["ratio_bound"] for x in rows])
    print(f"[resolution] {len(rows)} cells: n50 / predicted n* between {r50.min():.2f} and {r50.max():.2f} "
          f"(median {np.median(r50):.2f}); explicit bound / exact n90 between {rb.min():.2f} and {rb.max():.2f} "
          f"(median {np.median(rb):.2f})", flush=True)
    assert rb.min() >= 1.0 - 1e-9, "the explicit sample-size bound was smaller than the exact requirement"
    save("resolution", {"alpha": ALPHA, "rows": rows})


# --------------------------------------------------------------------------
# ties
# --------------------------------------------------------------------------


def check_ties(R: int, rng) -> None:
    """Exact ties.  The class holds the N circuits obtained by leaving one
    component out, all equally faithful, so every circuit is a best circuit and
    no component belongs to all of them: any certified component is false, and
    it is certified as soon as the one best circuit that lacks it is excluded.
    In the second design the class also holds ``extra`` clearly worse circuits."""
    out = []
    for (N, extra, n, theta) in ((4, 0, 400, 0.5), (8, 0, 400, 0.5), (16, 0, 400, 0.5), (32, 0, 1000, 0.5),
                                 (8, 0, 2000, 0.9), (16, 0, 2000, 0.9), (8, 56, 400, 0.5), (16, 200, 1000, 0.5)):
        m = N + extra
        member = np.ones((m, N), dtype=bool)
        member[np.arange(N), np.arange(N)] = False  # circuit i lacks component i
        if extra:
            member[N:] = rng.random((extra, N)) < 0.5
            member[N:, 0] = False  # none of the worse circuits is a superset pattern of interest
        levels = {"per_maximiser": ALPHA / (m - 1), "core": ALPHA / (N * (m - 1)), "all": ALPHA / (m * (m - 1))}
        miss_fixed = {k: 0 for k in levels}
        miss_any = {k: 0 for k in levels}
        false_core = {k: 0 for k in levels}
        size_sum = {k: 0.0 for k in levels}
        th = np.r_[np.full(N, theta), np.full(extra, theta - 0.15)]
        best = np.arange(m) < N
        for _ in range(R):
            S = (rng.random((n, m)) < th).astype(np.float64)
            _, P = best_confidence_set(S, ALPHA, return_pvalues=True)
            pmin = P.min(axis=1)
            for k, lev in levels.items():
                kept = pmin > lev
                miss_fixed[k] += not kept[0]
                miss_any[k] += not kept[best].all()
                core = member[kept].all(axis=0)
                false_core[k] += bool(core.any())
                size_sum[k] += kept.sum()
        row = {"N": N, "extra_worse_circuits": extra, "m": m, "n": n, "theta": theta}
        for k in levels:
            row[k] = {"threshold": levels[k], "excludes_a_fixed_best": miss_fixed[k] / R,
                      "excludes_some_best": miss_any[k] / R, "certifies_a_false_component": false_core[k] / R,
                      "mean_size": size_sum[k] / R}
        out.append(row)
        print(f"[ties] N={N} extra={extra} n={n} theta={theta}: a fixed best circuit is excluded "
              f"{row['per_maximiser']['excludes_a_fixed_best']:.3f}; a false component is certified "
              f"{row['per_maximiser']['certifies_a_false_component']:.3f} (per-maximiser threshold), "
              f"{row['core']['certifies_a_false_component']:.3f} (core threshold), "
              f"{row['all']['certifies_a_false_component']:.3f} (all-maximisers threshold); sizes "
              f"{row['per_maximiser']['mean_size']:.1f}/{row['core']['mean_size']:.1f}/{row['all']['mean_size']:.1f}",
              flush=True)
    save("ties", {"alpha": ALPHA, "R": R, "rows": out})


# --------------------------------------------------------------------------
# sets
# --------------------------------------------------------------------------


def _regime(name: str, n: int, m: int, rng) -> np.ndarray:
    """Three ways a class of circuits can look.  Column 0 is a best circuit."""
    if name == "clear_winner":  # one circuit ahead, rivals disagree with it often
        th = np.r_[0.90, np.full(m - 1, 0.80)]
        return (rng.random((n, m)) < th).astype(np.float64)
    if name == "near_ties":  # many rivals within one point of the best, independent errors
        th = np.r_[0.90, 0.90 - rng.uniform(0.0, 0.01, m - 1)]
        return (rng.random((n, m)) < th).astype(np.float64)
    if name == "nested":  # rivals fail on a superset of the prompts the best fails on
        base = rng.random(n) < 0.95
        extra = rng.random((n, m)) < np.r_[0.0, np.linspace(0.005, 0.08, m - 1)]
        return (base[:, None] & ~extra).astype(np.float64)
    if name == "complete_null":  # every circuit equally good
        return (rng.random((n, m)) < 0.9).astype(np.float64)
    raise ValueError(name)


def check_sets(R: int, rng) -> None:
    out = []
    for name in ("clear_winner", "near_ties", "nested", "complete_null"):
        for (n, m) in ((300, 30), (1000, 30), (1000, 200)):
            size = {k: 0.0 for k in ("union", "split", "leader", "mcs")}
            miss = {k: 0 for k in size}
            for r in range(R):
                S = _regime(name, n, m, rng)
                sets = {"union": best_confidence_set(S, ALPHA),
                        "split": split_confidence_set(S, ALPHA, seed=r),
                        "leader": leader_bet_set(S, ALPHA, seed=r)}
                if m <= 30 and r < max(40, R // 5):
                    sets["mcs"] = model_confidence_set(S, ALPHA, n_boot=300, seed=r)
                for k, keep in sets.items():
                    size[k] += keep.sum()
                    miss[k] += not keep[0]
            reps = {k: (R if k != "mcs" else (max(40, R // 5) if m <= 30 else 0)) for k in size}
            row = {"regime": name, "n": n, "m": m,
                   **{f"size_{k}": (size[k] / reps[k] if reps[k] else None) for k in size},
                   **{f"excludes_best_{k}": (miss[k] / reps[k] if reps[k] else None) for k in size}}
            out.append(row)
            print(f"[sets] {name} n={n} m={m}: size union {row['size_union']:.1f} split {row['size_split']:.1f} "
                  f"leader {row['size_leader']:.1f} mcs {row['size_mcs']} | excludes the best: "
                  f"{row['excludes_best_union']:.3f} / {row['excludes_best_split']:.3f} / "
                  f"{row['excludes_best_leader']:.3f} / {row['excludes_best_mcs']}", flush=True)
    save("sets", {"alpha": ALPHA, "R": R, "rows": out})


# --------------------------------------------------------------------------
# templates
# --------------------------------------------------------------------------


def _template_means(G: int, k: int, theta: float, rho: float, R: int, rng) -> np.ndarray:
    """(G, R) template means: template success rates Beta with mean theta and
    intra-template correlation rho, k prompts per template."""
    if rho <= 0:
        mu = np.full((G, R), theta)
    elif rho >= 1:
        mu = (rng.random((G, R)) < theta).astype(np.float64)
    else:
        s = 1.0 / rho - 1.0
        mu = rng.beta(theta * s, (1 - theta) * s, size=(G, R))
    return rng.binomial(k, mu) / k


def check_templates(R: int, rng) -> None:
    cover = []
    for theta in (0.9, 0.97):
        for rho in (0.0, 0.05, 0.2, 0.5, 1.0):
            for (G, k) in ((8, 16), (15, 16), (30, 16), (30, 64), (100, 16), (200, 8)):
                M = _template_means(G, k, theta, rho, R, rng)
                x = np.rint(M.sum(0) * k)
                pooled = clopper_pearson_lcb(x, G * k, ALPHA)  # prompts treated as the unit
                Lk = kl_lcb(M.mean(0), G, ALPHA)
                Lp = product_lcb(M, math.log(ALPHA))
                cover.append({"theta": theta, "icc": rho, "G": G, "k": k,
                              "error_prompt_level": float(np.mean(pooled > theta)),
                              "error_template_kl": float(np.mean(Lk > theta)),
                              "error_template_product": float(np.mean(Lp > theta)),
                              "mean_prompt_level": float(pooled.mean()), "mean_template_kl": float(Lk.mean()),
                              "mean_template_product": float(Lp.mean()), "ceiling": template_ceiling(G, ALPHA)})
    worst = max(cover, key=lambda r: r["error_prompt_level"])
    print(f"[templates] prompt-level exact bound, error for new templates up to {worst['error_prompt_level']:.3f} "
          f"(theta={worst['theta']}, icc={worst['icc']}, G={worst['G']}, k={worst['k']}); template-level bounds: "
          f"max error kl {max(r['error_template_kl'] for r in cover):.3f}, "
          f"product {max(r['error_template_product'] for r in cover):.3f}", flush=True)

    # K.1: P(L > t) <= alpha (theta / t)^G for every valid bound
    k1 = []
    for (G, k, theta, rho) in ((15, 16, 0.95, 0.1), (30, 16, 0.95, 0.1), (60, 16, 0.95, 0.1), (30, 64, 0.99, 0.02)):
        M = _template_means(G, k, theta, rho, 4 * R, rng)
        Lp = product_lcb(M, math.log(ALPHA))
        Lk = kl_lcb(M.mean(0), G, ALPHA)
        for eps in (0.01, 0.02, 0.05, 0.1):
            t = theta - eps
            k1.append({"G": G, "k": k, "theta": theta, "icc": rho, "t": t,
                       "P_L_above_t_product": float(np.mean(Lp > t)), "P_L_above_t_kl": float(np.mean(Lk > t)),
                       "limit": min(1.0, ALPHA * (theta / t) ** G)})
    assert all(r["P_L_above_t_product"] <= r["limit"] + 0.01 and r["P_L_above_t_kl"] <= r["limit"] + 0.01 for r in k1)

    # ceilings
    ceil = [{"G": G, "ceiling": template_ceiling(G, ALPHA),
             "kl_on_all_success": float(kl_lcb(1.0, G, ALPHA)),
             "product_on_all_success": float(product_lcb(np.ones((G, 1)), math.log(ALPHA))[0]),
             **{f"icc<={r}_k={k}": template_ceiling_icc(G, k, r, ALPHA) for r in (0.5, 0.2, 0.05) for k in (16, 64)}}
            for G in (5, 10, 15, 30, 59, 100, 200, 299, 1000)]

    # K.2: ordering two circuits for new templates.  The per-template difference is
    # a constant gap (the most favourable case for the test).
    power = []
    for gap in (0.02, 0.05, 0.1, 0.2, 0.5):
        for G in (5, 15, 30, 60, 150, 300, 1500):
            limit = min(1.0, ALPHA * (1 + gap) ** G)
            product_rejects = (1 + gap) ** G >= 1 / ALPHA  # wealth of the full bet on constant differences
            kl_rejects = G * float(kl_bernoulli((1 + gap) / 2, 0.5)) >= math.log(1 / ALPHA)
            power.append({"gap": gap, "G": G, "power_limit": limit, "full_bet_rejects": bool(product_rejects),
                          "kl_test_rejects": bool(kl_rejects)})
    need = [{"gap": gap, "G_necessary_power0.8": math.log(0.8 / ALPHA) / math.log(1 + gap),
             "G_full_bet": math.log(1 / ALPHA) / math.log(1 + gap),
             "G_kl_test": math.log(1 / ALPHA) / float(kl_bernoulli((1 + gap) / 2, 0.5))}
            for gap in (0.01, 0.02, 0.05, 0.1, 0.2, 0.5)]
    save("templates", {"alpha": ALPHA, "R": R, "coverage": cover, "K1": k1, "ceilings": ceil,
                       "ordering_power": power, "ordering_templates_needed": need})


# --------------------------------------------------------------------------
# verdicts
# --------------------------------------------------------------------------


def _pair(n: int, theta0: float, gap: float, d: float, rng):
    """Incumbent and rival columns with theta(inc) - theta(rival) = gap and discordance d."""
    p10, p01 = (d + gap) / 2, (d - gap) / 2  # incumbent wins / rival wins
    p11 = theta0 - p10
    u = rng.random(n)
    inc = (u < p11 + p10).astype(np.float64)
    riv = ((u < p11) | ((u >= p11 + p10) & (u < p11 + p10 + p01))).astype(np.float64)
    return inc, riv


def check_verdicts(R: int, rng) -> None:
    """Every component sits exactly on the boundary: one rival is exactly delta
    worse than the incumbent, so "necessary" and "replaceable" are both false."""
    delta, theta0 = 0.02, 0.95
    out = []
    for (K, n_riv, n, d) in ((1, 1, 2000, 0.04), (5, 1, 2000, 0.04), (5, 6, 2000, 0.04), (20, 3, 5000, 0.03),
                             (5, 6, 500, 0.06)):
        level = ALPHA / (2 * K)
        any_false = nec_false = rep_false = 0
        for _ in range(R):
            u = rng.random(n)
            bad = False
            for _j in range(K):
                # all rivals share the incumbent's randomness through fresh pairs
                # drawn on the same instances
                lows, highs = [], []
                for q in range(n_riv):
                    gap = delta if q == 0 else delta  # every rival exactly on the boundary
                    p10, p01 = (d + gap) / 2, (d - gap) / 2
                    p11 = theta0 - p10
                    v = rng.random(n)
                    inc = u < theta0
                    # rival: agrees with the incumbent except on discordant instances
                    riv = np.where(inc, v >= p10 / theta0, v < p01 / (1 - theta0))
                    n10 = float((inc & ~riv).sum())
                    n01 = float((~inc & riv).sum())
                    lows.append(clopper_pearson_lcb(n10, n, level / 2) - clopper_pearson_ucb(n01, n, level / 2))
                    lv = level / n_riv
                    highs.append(clopper_pearson_ucb(n10, n, lv / 2) - clopper_pearson_lcb(n01, n, lv / 2))
                necessary = min(lows) > delta
                replaceable = (not necessary) and (min(highs) < delta)
                nec_false += necessary
                rep_false += replaceable
                bad = bad or necessary or replaceable
            any_false += bad
        out.append({"K": K, "rivals_per_component": n_riv, "n": n, "discordance": d,
                    "familywise_error": any_false / R, "false_necessary_per_component": nec_false / (R * K),
                    "false_replaceable_per_component": rep_false / (R * K)})
        print(f"[verdicts] K={K} rivals={n_riv} n={n}: family-wise error {any_false / R:.4f} (limit {ALPHA})",
              flush=True)
    # agreement of the fast rule above with the library function on random data
    agree = 0
    trials = 60
    for t in range(trials):
        n = 800
        gaps = rng.choice([0.0, 0.02, 0.06, 0.12], size=3)
        u = rng.random(n)
        inc = (u < theta0)
        cols = []
        for g in gaps:
            dd = max(0.05, g + 0.02)
            p10, p01 = (dd + g) / 2, (dd - g) / 2
            v = rng.random(n)
            cols.append(np.where(inc, v >= p10 / theta0, v < p01 / (1 - theta0)))
        S_r = np.stack(cols, 1).astype(np.float64)
        v = component_verdicts(inc.astype(np.float64), [("c", S_r, ["a", "b", "c"])], delta=delta, alpha=ALPHA)[0]
        level = ALPHA / 2
        lows = [clopper_pearson_lcb(float((inc & ~c).sum()), n, level / 2)
                - clopper_pearson_ucb(float((~inc & c).sum()), n, level / 2) for c in cols]
        highs = [clopper_pearson_ucb(float((inc & ~c).sum()), n, level / 6)
                 - clopper_pearson_lcb(float((~inc & c).sum()), n, level / 6) for c in cols]
        direct = "necessary" if min(lows) > delta else ("replaceable" if min(highs) < delta else "unresolved")
        agree += direct == v.verdict
    print(f"[verdicts] library function agrees with the direct rule on {agree}/{trials} random data sets", flush=True)
    save("verdicts", {"alpha": ALPHA, "delta": delta, "R": R, "rows": out,
                      "library_agrees": agree, "library_trials": trials})


# --------------------------------------------------------------------------
# sizerule
# --------------------------------------------------------------------------


def check_sizerule(R: int, rng) -> None:
    """A nested path ordered from the largest circuit to the smallest; the
    target is faithfulness tau.  The path is fixed independently of the sample."""
    tau = 0.9
    out = []
    paths = {
        "steep": np.r_[0.99, 0.97, 0.95, 0.93, 0.80, 0.60, 0.40],
        "flat_just_below": np.r_[0.99, 0.96, 0.93, 0.915, 0.895, 0.89, 0.885, 0.88, 0.60],
        "non_monotone": np.r_[0.99, 0.95, 0.88, 0.93, 0.87, 0.91, 0.85, 0.60],
    }
    for name, theta in paths.items():
        for n in (100, 400, 1600):
            viol = {"naive": 0, "naive_first_crossing": 0, "rank_rule": 0, "certified": 0}
            mean_theta = {k: 0.0 for k in viol}
            size_rank = {k: 0.0 for k in viol}
            none = {k: 0 for k in viol}
            full = {k: 0.0 for k in viol}
            for _ in range(R):
                # monotone coupling of the scores along the path
                u = rng.random(n)
                S = (u[:, None] < theta[None, :]).astype(np.float64)
                if name == "non_monotone":
                    S = (rng.random((n, theta.size)) < theta[None, :]).astype(np.float64)
                picks = {"naive": select_naive(S, tau)}
                means = S.mean(0)
                below = np.flatnonzero(means < tau)
                picks["naive_first_crossing"] = (int(below[0]) - 1 if below.size else theta.size - 1)
                if picks["naive_first_crossing"] < 0:
                    picks["naive_first_crossing"] = None
                sel = select_certified(S, tau, ALPHA)
                picks["certified"] = sel["selected"] if sel["selected"] is not None and sel["selected"] >= 0 else None
                picks["rank_rule"] = select_expected(S, tau)["selected"]
                for k, i in picks.items():
                    if i is None:
                        none[k] += 1
                        full[k] += 1.0  # nothing selected: the full model is reported
                        continue
                    viol[k] += theta[i] < tau
                    mean_theta[k] += theta[i]
                    full[k] += theta[i]
                    size_rank[k] += i
            row = {"path": name, "n": n, "tau": tau}
            for k in viol:
                done = R - none[k]
                row[k] = {"P_selected_below_target": viol[k] / R, "selects_nothing": none[k] / R,
                          "expected_faithfulness_with_fallback": full[k] / R,
                          "mean_true_faithfulness": mean_theta[k] / max(done, 1),
                          "mean_position": size_rank[k] / max(done, 1)}
            out.append(row)
            print(f"[sizerule] {name} n={n}: below the target with probability: usual rule "
                  f"{row['naive']['P_selected_below_target']:.3f}, rank rule {row['rank_rule']['P_selected_below_target']:.3f} "
                  f"(expected faithfulness {row['rank_rule']['expected_faithfulness_with_fallback']:.3f}), certified rule "
                  f"{row['certified']['P_selected_below_target']:.3f}", flush=True)
    save("sizerule", {"alpha": ALPHA, "R": R, "paths": {k: v.tolist() for k, v in paths.items()}, "rows": out})


# --------------------------------------------------------------------------
# anytime
# --------------------------------------------------------------------------


def check_anytime(R: int, rng) -> None:
    """Complete null and least favourable pairings, with the analyst looking
    after every batch and stopping at the worst moment."""
    out = []
    for (n, m, th) in ((400, 5, 0.9), (2000, 5, 0.9), (2000, 40, 0.9), (2000, 40, 0.5)):
        miss_leader = miss_race = 0
        for r in range(R):
            S = (rng.random((n, m)) < th).astype(np.float64)
            keep, wealth = leader_bet_set(S, ALPHA, seed=r, return_wealth=True)
            miss_leader += not keep[0]
            rc = race(S, ALPHA, batch=16, seed=r)
            miss_race += not rc["alive"][0]
        out.append({"n": n, "m": m, "theta": th, "excluded_by_leader_bet": miss_leader / R,
                    "eliminated_in_race": miss_race / R})
        print(f"[anytime] n={n} m={m} theta={th}: a fixed best circuit is excluded by the leader bet "
              f"{miss_leader / R:.4f}, eliminated in the race {miss_race / R:.4f} (limit {ALPHA})", flush=True)
    save("anytime", {"alpha": ALPHA, "R": R, "rows": out})


CHECKS = {
    "budget": lambda a, rng: check_budget(20 * a.R, rng),
    "wald": lambda a, rng: check_wald(),
    "resolution": lambda a, rng: check_resolution(),
    "ties": lambda a, rng: check_ties(a.R, rng),
    "sets": lambda a, rng: check_sets(max(100, a.R // 5), rng),
    "templates": lambda a, rng: check_templates(a.R, rng),
    "verdicts": lambda a, rng: check_verdicts(a.R, rng),
    "sizerule": lambda a, rng: check_sizerule(a.R, rng),
    "anytime": lambda a, rng: check_anytime(max(200, a.R // 4), rng),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("checks", nargs="*", default=list(CHECKS))
    ap.add_argument("--R", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    for i, name in enumerate(args.checks):
        t0 = time.time()
        CHECKS[name](args, np.random.default_rng([args.seed, i]))
        print(f"[{name}] {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
