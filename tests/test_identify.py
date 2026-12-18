"""Tests for :mod:`psf.identify` (Theorems D and F of ``notes/theory_v2.md``).

* closed forms for the paired p-values (exact McNemar, and the finite-sample
  version for bounded scores), the confidence-set thresholds, the dominance
  p-value, the swap neighbourhoods and the sample-size formula;
* edge cases: ``n = 1``, ``m = 1``, identical columns, exact ties, zero
  variance of a difference, non-binary input to the binary routines, classes
  too large for a float, mis-shaped input;
* validity: exact enumeration of the conditional binomial test, and seeded
  Monte Carlo for the coverage of the confidence set (with exact ties in the
  population), the size of the dominance test and the sample-size bound.  A
  Monte-Carlo frequency whose true value is at most ``p`` may exceed ``p`` by
  three binomial standard errors, ``mc_margin(p, R)``; where the true value is
  known exactly the frequency must lie within four standard errors of it.
"""

from __future__ import annotations

import math
import os
import sys

import numpy as np
import pytest
from scipy import stats

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from psf import bounds as B  # noqa: E402
from psf import exact as E  # noqa: E402
from psf import identify as I  # noqa: E402

ALPHA = 0.05


def mc_margin(p: float, R: int) -> float:
    """Three standard errors of a frequency over ``R`` replications with true value ``p``."""
    return 3.0 * math.sqrt(p * (1.0 - p) / R)


def mc_close(freq: float, exact: float, R: int) -> bool:
    """Is a Monte-Carlo frequency within four standard errors of its exactly known value?"""
    return abs(freq - exact) <= 4.0 * math.sqrt(exact * (1.0 - exact) / R)


def two_columns(b_only: int, a_only: int, both: int = 0, neither: int = 0) -> np.ndarray:
    """Binary columns (a, b): ``b`` succeeds alone on ``b_only`` instances, ``a`` alone on
    ``a_only``; they agree on the rest."""
    a = np.r_[np.zeros(b_only), np.ones(a_only), np.ones(both), np.zeros(neither)]
    b = np.r_[np.ones(b_only), np.zeros(a_only), np.ones(both), np.zeros(neither)]
    return np.column_stack([a, b])


def exact_tie_rejection_probability(n: int, discordance: float, level: float) -> float:
    """P(exact McNemar p-value <= level) when the two hypotheses are exactly tied: the number
    of discordant instances is Binomial(n, discordance) and, given it, the wins are fair coin
    flips."""
    D = np.arange(1, n + 1)
    total = 0.0
    for d, pd in zip(D, stats.binom.pmf(D, n, discordance)):
        w = np.arange(d + 1)
        p = stats.binom.sf(w - 1, d, 0.5)
        total += pd * stats.binom.pmf(w, d, 0.5)[p <= level].sum()
    return float(total)


# ---------------------------------------------------------------------------
# pairwise comparisons: exact McNemar
# ---------------------------------------------------------------------------


def test_win_counts_and_mcnemar_closed_forms():
    S = np.array(
        [[1, 0, 1], [1, 0, 0], [0, 1, 1], [1, 1, 1], [0, 0, 0]], dtype=float
    )
    # W[a, b] = number of instances on which b succeeds and a fails
    np.testing.assert_array_equal(I.win_counts(S), [[0, 1, 1], [2, 0, 1], [1, 0, 0]])
    P = I.mcnemar_pvalues(S)
    # P[a, b] = P(Binomial(D_ab, 1/2) >= W[a, b]) with D = (3, 2, 1) for the three pairs
    np.testing.assert_allclose(P, [[1, 7 / 8, 3 / 4], [1 / 2, 1, 1 / 2], [3 / 4, 1, 1]], rtol=1e-12)
    # b wins every one of 5 disagreements: P[a, b] = 2^-5, and nothing speaks against b
    np.testing.assert_allclose(I.mcnemar_pvalues(two_columns(5, 0, both=3)), [[1, 2**-5], [1, 1]])
    # no disagreement at all (identical columns) carries no information
    np.testing.assert_array_equal(I.mcnemar_pvalues(two_columns(0, 0, both=4, neither=2)), 1.0)
    # the general formula, including that concordant instances are irrelevant
    for D in range(0, 13):
        for wb in range(D + 1):
            P = I.mcnemar_pvalues(two_columns(wb, D - wb, both=wb % 3, neither=D % 2))
            wa = D - wb
            assert P[0, 1] == pytest.approx(stats.binom.sf(wb - 1, D, 0.5) if D else 1.0, rel=1e-12)
            assert P[1, 0] == pytest.approx(stats.binom.sf(wa - 1, D, 0.5) if D else 1.0, rel=1e-12)
            assert P[0, 0] == P[1, 1] == 1.0
            # an exact tie in the sample, or a lead, can never count against a hypothesis
            if wb <= D - wb:
                assert P[0, 1] > 0.5
    # m = 1 and n = 1
    np.testing.assert_array_equal(I.mcnemar_pvalues(np.ones((7, 1))), [[1.0]])
    np.testing.assert_allclose(
        I.mcnemar_pvalues(np.array([[1.0, 0.0, 1.0]])), [[1, 1, 1], [0.5, 1, 0.5], [1, 1, 1]]
    )


def test_mcnemar_pvalue_is_exactly_valid_given_the_number_of_disagreements():
    """Theorem D.1: given D disagreements, the number won by b is Binomial(D, pi) with
    pi <= 1/2 under H0: theta(a) >= theta(b).  Enumerate that distribution."""
    for D in range(1, 15):
        p = np.array([I.mcnemar_pvalues(two_columns(w, D - w))[0, 1] for w in range(D + 1)])
        assert np.all(np.diff(p) < 0)
        for pi in (0.5, 0.45, 0.3, 0.1, 0.0):
            pmf = stats.binom.pmf(np.arange(D + 1), D, pi)
            for u in np.r_[p, 0.001, 0.01, 0.025, 0.05, 0.1]:
                assert pmf[p <= u].sum() <= u * (1 + 1e-9)
        # at an exact tie (pi = 1/2) the test is exact: P(p <= p(w)) = p(w)
        pmf = stats.binom.pmf(np.arange(D + 1), D, 0.5)
        for w in range(D + 1):
            assert pmf[p <= p[w]].sum() == pytest.approx(p[w], rel=1e-9)


# ---------------------------------------------------------------------------
# pairwise comparisons: bounded (non-binary) scores
# ---------------------------------------------------------------------------


def _bounded_components(a: np.ndarray, b: np.ndarray):
    """The two p-values that bounded_paired_pvalues combines, recomputed from the definitions
    for H0: E[b - a] <= 0, i.e. E[Y] <= 1/2 with Y = (b - a + 1) / 2."""
    n = a.size
    y = (b - a + 1.0) / 2.0
    ybar, var = y.mean(), y.var(ddof=1)
    if ybar <= 0.5:
        return 1.0, 1.0
    p_kl = math.exp(-n * float(E.kl_bernoulli(ybar, 0.5)))
    # Maurer--Pontil: ybar - sqrt(2 var L / n) - 7 L / (3 (n - 1)) = 1/2 with L = log(2 / delta)
    c1, c2 = math.sqrt(2 * var / n), 7 / (3 * (n - 1))
    root = (-c1 + math.sqrt(c1 * c1 + 4 * c2 * (ybar - 0.5))) / (2 * c2)
    return p_kl, min(1.0, 2 * math.exp(-root * root))


def test_bounded_pvalues_closed_forms():
    # a always 0, b always 1, n = 30: Y = 1, p_kl = 2^-30, p_eb = 2 exp(-3 * 29 / 14) is larger
    P = I.bounded_paired_pvalues(np.column_stack([np.zeros(30), np.ones(30)]))
    np.testing.assert_allclose(P, [[1.0, 2.0 * 2.0**-30], [1.0, 1.0]], rtol=1e-12)
    # degenerate variance: b = a + 0.1 on every instance, n = 400.  The empirical-Bernstein part
    # is 2 exp(-3 (n - 1) g / 7) with g = 0.05; Chernoff--Hoeffding only gives exp(-400 kl(.55||.5))
    S = np.column_stack([np.full(400, 0.4), np.full(400, 0.5)])
    P = I.bounded_paired_pvalues(S)
    assert P[0, 1] == pytest.approx(2 * 2 * math.exp(-3 * 399 * 0.05 / 7), rel=1e-9)
    assert P[0, 1] < math.exp(-400 * float(E.kl_bernoulli(0.55, 0.5)))
    assert P[1, 0] == 1.0
    # with only 30 instances the same shift is not significant at all
    assert I.bounded_paired_pvalues(S[:30])[0, 1] == 1.0
    # identical columns, constant columns, a single column
    same = np.random.default_rng(0).random((20, 1)).repeat(3, axis=1)
    np.testing.assert_array_equal(I.bounded_paired_pvalues(same), np.ones((3, 3)))
    np.testing.assert_array_equal(I.bounded_paired_pvalues(np.full((20, 2), 0.3)), np.ones((2, 2)))
    np.testing.assert_array_equal(I.bounded_paired_pvalues(np.full((20, 1), 0.3)), [[1.0]])
    with pytest.raises(ValueError):  # the empirical-Bernstein bound needs a sample variance
        I.bounded_paired_pvalues(np.array([[1.0, 0.5, 1.0]]))


def test_bounded_pvalue_is_twice_the_smaller_of_two_valid_pvalues():
    rng = np.random.default_rng(1)
    for trial in range(40):
        n = int(rng.integers(2, 400))
        m = 4
        base = rng.random((n, 1))
        shift = rng.uniform(-0.3, 0.3, size=m)
        S = np.clip(base + shift + rng.uniform(0.0, 0.3) * rng.standard_normal((n, m)), 0.0, 1.0)
        if trial % 4 == 0:
            S = (S > 0.5).astype(float)  # binary scores are bounded scores too
        P = I.bounded_paired_pvalues(S)
        assert np.all((0 < P) & (P <= 1)) and np.all(np.diag(P) == 1.0)
        mean = S.mean(0)
        for a in range(m):
            for b in range(m):
                if a == b:
                    continue
                p_kl, p_eb = _bounded_components(S[:, a], S[:, b])
                assert P[a, b] == pytest.approx(min(1.0, 2 * min(p_kl, p_eb)), rel=1e-7)
                if mean[b] <= mean[a]:
                    assert P[a, b] == 1.0  # nothing in the sample speaks against a


def test_bounded_pvalue_rejects_exactly_when_a_valid_lower_bound_excludes_the_null():
    """Why the p-value is valid.  With Y = (b - a + 1) / 2, the test rejects at level delta iff
    the Chernoff--Hoeffding bound or the Maurer--Pontil bound for E[Y], each at delta / 2, lies
    above 1/2.  Each bound fails with probability at most delta / 2, so the test rejects a
    true null with probability at most delta: the p-value is the smallest such level."""
    rng = np.random.default_rng(2)
    checked = rejected = 0
    for trial in range(60):
        n = int(rng.integers(5, 600))
        a = rng.random(n) * 0.7
        shift, noise = rng.uniform(0.0, 0.25), rng.uniform(0.0, 0.2)
        b = np.clip(a + shift + noise * rng.standard_normal(n), 0, 1)
        p = I.bounded_paired_pvalues(np.column_stack([a, b]))[0, 1]
        y = (b - a + 1.0) / 2.0
        for delta in (0.5, 0.2, 0.05, 0.01, 1e-3, 1e-5, 1e-9):
            kl = float(E.kl_lcb(y.mean(), n, delta / 2))
            mp = float(B.empirical_bernstein_lcb(y[:, None], alpha=delta / 2, family_size=1)[0])
            best = max(kl, mp)
            if abs(best - 0.5) < 1e-9:
                continue  # numerically on the boundary
            assert (p <= delta) == (best > 0.5), (trial, delta, p, kl, mp)
            checked += 1
            rejected += p <= delta
    assert checked > 350 and 50 < rejected < checked - 50  # both outcomes are exercised
    # the Maurer--Pontil bound at the level of its own p-value sits exactly at the null value
    a = np.full(400, 0.4) + 0.1 * rng.random(400)
    b = a + 0.1
    p_eb = _bounded_components(a, b)[1]
    y = (b - a + 1.0) / 2.0
    assert B.empirical_bernstein_lcb(y[:, None], alpha=p_eb, family_size=1)[0] == pytest.approx(0.5)


def test_bounded_pvalue_holds_its_level_at_the_boundary_of_the_null():
    rng = np.random.default_rng(3)
    n, R = 200, 1000
    # (i) the least favourable shape for an empirical-Bernstein test: b - a is slightly positive
    # on most instances and -1 on a few, with mean exactly zero.  Samples without a bad
    # instance have zero variance and a positive gap.
    for q in (0.02, 0.005):
        eta = q / (1 - q)
        rej = 0
        for _ in range(R):
            bad = rng.random(n) < q
            S = np.column_stack([np.where(bad, 1.0, 0.0), np.where(bad, 0.0, eta)])
            rej += I.bounded_paired_pvalues(S)[0, 1] <= ALPHA
        assert rej / R <= ALPHA + mc_margin(ALPHA, R)
    # (ii) an exact tie between two independent binary hypotheses, sent through this routine
    rej = sum(
        I.bounded_paired_pvalues((rng.random((n, 2)) < 0.5).astype(float))[0, 1] <= ALPHA
        for _ in range(R)
    )
    assert rej / R <= ALPHA + mc_margin(ALPHA, R)
    # the test is not vacuous: a gap of 0.12 between low-variance scores is found at n = 400
    S = np.clip(np.array([0.5, 0.62]) + 0.1 * rng.standard_normal((400, 2)), 0, 1)
    P = I.bounded_paired_pvalues(S)
    assert P[0, 1] < 0.01 and P[1, 0] == 1.0


def test_paired_pvalues_dispatch_and_non_binary_input_to_the_binary_routines():
    rng = np.random.default_rng(4)
    Sb = (rng.random((50, 3)) < 0.6).astype(float)
    Sc = rng.random((50, 3))
    np.testing.assert_array_equal(I.paired_pvalues(Sb), I.mcnemar_pvalues(Sb))
    np.testing.assert_array_equal(I.paired_pvalues(Sb.astype(bool)), I.mcnemar_pvalues(Sb))
    np.testing.assert_array_equal(I.paired_pvalues(Sc), I.bounded_paired_pvalues(Sc))
    np.testing.assert_array_equal(
        I.paired_pvalues(Sb, method="bounded"), I.bounded_paired_pvalues(Sb)
    )
    # the bounded p-values are valid for binary scores too, just less sharp
    assert np.all(I.paired_pvalues(Sb, method="bounded") >= I.mcnemar_pvalues(Sb) - 1e-12)
    # non-binary scores must never be fed to the exact binomial test
    for f in (I.win_counts, I.mcnemar_pvalues, lambda S: I.paired_pvalues(S, method="mcnemar")):
        with pytest.raises(ValueError):
            f(Sc)
    half = Sb.copy()
    half[0, 0] = 0.5  # one fractional entry is enough
    with pytest.raises(ValueError):
        I.mcnemar_pvalues(half)
    np.testing.assert_array_equal(I.paired_pvalues(half), I.bounded_paired_pvalues(half))
    with pytest.raises(ValueError):
        I.paired_pvalues(Sb, method="wilcoxon")
    for bad in (Sb * 2.0, Sb - 0.5, Sb[:, 0]):
        with pytest.raises(ValueError):
            I.paired_pvalues(bad)


# ---------------------------------------------------------------------------
# the confidence set for the best hypothesis
# ---------------------------------------------------------------------------


def test_confidence_set_thresholds_are_alpha_over_m_minus_1_and_over_m_m_minus_1():
    # hypothesis a loses all D disagreements with b: p(a, b) = 2^-D
    def keep(D, m, cover, alpha=ALPHA):
        S = two_columns(D, 0, both=3)
        if m == 3:
            S = np.column_stack([S, S[:, 1]])  # a second copy of b
        return list(I.best_confidence_set(S, alpha, cover=cover))

    # m = 2: thresholds 0.05 ("each") and 0.025 ("all");  2^-4 = .0625, 2^-5 = .031, 2^-6 = .016
    assert keep(4, 2, "each") == [True, True]
    assert keep(5, 2, "each") == [False, True]
    assert keep(5, 2, "all") == [True, True]
    assert keep(6, 2, "all") == [False, True]
    # m = 3: thresholds 0.025 and 0.05 / 6 = .0083;  2^-7 = .0078
    assert keep(5, 3, "each") == [True, True, True]
    assert keep(6, 3, "each") == [False, True, True]
    assert keep(6, 3, "all") == [True, True, True]
    assert keep(7, 3, "all") == [False, True, True]
    # exclusion needs p <= threshold: just above and just below 2^-4
    assert keep(4, 2, "each", alpha=0.0624) == [True, True]
    assert keep(4, 2, "each", alpha=0.0626) == [False, True]


def test_confidence_set_edge_cases():
    rng = np.random.default_rng(5)
    S = (rng.random((40, 4)) < np.array([0.9, 0.8, 0.5, 0.5])).astype(float)
    # m = 1: the only candidate is the best one
    keep, P = I.best_confidence_set(S[:, :1], return_pvalues=True)
    assert list(keep) == [True] and P.shape == (1, 1) and P[0, 0] == 1.0
    # all-equal columns, binary and not: nothing can be excluded
    assert I.best_confidence_set(np.repeat(S[:, :1], 3, axis=1)).all()
    assert I.best_confidence_set(np.repeat(S[:, :1] * 0.5, 3, axis=1)).all()
    # an exact tie in the sample between two different columns keeps both
    assert I.best_confidence_set(two_columns(30, 30, both=10)).all()
    # n = 1: a single binary instance decides nothing; the bounded test needs two instances
    assert I.best_confidence_set(np.array([[1.0, 0.0, 1.0]])).all()
    with pytest.raises(ValueError):
        I.best_confidence_set(np.array([[1.0, 0.5, 1.0]]))
    # candidates: boolean mask, index array or list; columns outside the class are never kept
    mask = np.array([False, True, True, True])
    k_mask = I.best_confidence_set(S, candidates=mask)
    assert not k_mask[0] and k_mask[1]
    np.testing.assert_array_equal(k_mask, I.best_confidence_set(S, candidates=np.array([1, 2, 3])))
    np.testing.assert_array_equal(
        k_mask, I.best_confidence_set(S, candidates=[False, True, True, True])
    )
    keep, P = I.best_confidence_set(S, candidates=mask, return_pvalues=True)
    np.testing.assert_array_equal(P, I.mcnemar_pvalues(S[:, 1:]))
    # the class size that enters the threshold is the number of candidates
    np.testing.assert_array_equal(k_mask[1:], I.best_confidence_set(S[:, 1:]))
    assert list(I.best_confidence_set(S, candidates=np.array([False, False, True, False]))) == [
        False, False, True, False]
    with pytest.raises(ValueError):
        I.best_confidence_set(S, candidates=np.zeros(4, dtype=bool))  # empty class
    with pytest.raises(ValueError):
        I.best_confidence_set(S, candidates=np.array([True, False, True]))  # mask of wrong length
    with pytest.raises(ValueError):
        I.best_confidence_set(S, cover="most")
    for bad_alpha in (0.0, 1.0, -0.1, 5.0):
        with pytest.raises(ValueError):
            I.best_confidence_set(S, alpha=bad_alpha)
    # "all" uses a smaller threshold, so its set contains the "each" set
    each, all_ = I.best_confidence_set(S, cover="each"), I.best_confidence_set(S, cover="all")
    assert np.all(all_[each])


def test_confidence_set_is_never_empty_and_contains_the_sample_best():
    rng = np.random.default_rng(6)
    for trial in range(120):
        n, m = int(rng.integers(1, 60)), int(rng.integers(2, 7))
        S = (rng.random((n, m)) < rng.uniform(0.2, 0.9, size=m)).astype(float)
        if trial % 3 == 0 and n >= 2:
            S = S * rng.random((n, m))  # not binary
        for alpha in (0.01, 0.05, 0.5):
            for cover in ("each", "all"):
                keep = I.best_confidence_set(S, alpha, cover=cover)
                assert keep[np.flatnonzero(S.mean(0) == S.mean(0).max())].all()
    # even at alpha = 1/2 with two hypotheses that split their disagreements evenly
    assert I.best_confidence_set(two_columns(50, 50), alpha=0.5).all()


def test_confidence_set_error_rates_at_an_exact_tie_by_enumeration():
    """m = 2 and an exact tie: given D disagreements, the number won by b is Binomial(D, 1/2).
    Run the library on every possible outcome and add up the probabilities -- no simulation."""
    for D in (1, 6, 20, 51, 100):
        pmf = stats.binom.pmf(np.arange(D + 1), D, 0.5)
        lost = {"each": np.zeros(2), "all": np.zeros(2)}
        lost_any = {"each": 0.0, "all": 0.0}
        for w in range(D + 1):
            S = two_columns(w, D - w, both=3, neither=1)
            for cover in ("each", "all"):
                keep = I.best_confidence_set(S, ALPHA, cover=cover)
                assert keep.any()
                lost[cover] += pmf[w] * ~keep
                lost_any[cover] += pmf[w] * (not keep.all())
        w = np.arange(D + 1)
        tail = stats.binom.sf(w - 1, D, 0.5)
        for cover, level in (("each", ALPHA), ("all", ALPHA / 2)):
            expected = pmf[tail <= level].sum()  # one-sided exact binomial test at that level
            np.testing.assert_allclose(lost[cover], expected, rtol=1e-9, atol=1e-15)
            assert lost_any[cover] == pytest.approx(2 * expected, rel=1e-9, abs=1e-15)
            assert expected <= level
        # cover="each": each maximiser on its own;  cover="all": both at once
        assert np.all(lost["each"] <= ALPHA) and lost_any["all"] <= ALPHA
    # with D = 100 the per-maximiser guarantee visibly fails to protect both at once
    assert lost_any["each"] > 1.5 * ALPHA


def test_confidence_set_coverage_with_an_exact_tie_between_two_hypotheses():
    """m = 2, theta equal: each maximiser is excluded with probability at most alpha, but
    "each" does not promise to keep both at once -- that is what cover="all" is for.  The
    exclusion probabilities are known exactly and the simulation must reproduce them."""
    n, theta, R = 200, 0.5, 3000
    discordance = 2 * theta * (1 - theta)
    exact_each = exact_tie_rejection_probability(n, discordance, ALPHA)
    exact_all = exact_tie_rejection_probability(n, discordance, ALPHA / 2)
    assert exact_each <= ALPHA and 2 * exact_all <= ALPHA
    assert 2 * exact_each > ALPHA + 0.02  # "each" really is a per-maximiser guarantee
    rng = np.random.default_rng(777)
    lost_a = lost_any_each = lost_any_all = 0
    for _ in range(R):
        S = (rng.random((n, 2)) < theta).astype(float)
        k_each = I.best_confidence_set(S, ALPHA, cover="each")
        k_all = I.best_confidence_set(S, ALPHA, cover="all")
        assert k_each.any() and k_all.any()
        lost_a += not k_each[0]
        lost_any_each += not k_each.all()
        lost_any_all += not k_all.all()
    assert lost_a / R <= ALPHA + mc_margin(ALPHA, R)
    assert mc_close(lost_a / R, exact_each, R)
    assert mc_close(lost_any_each / R, 2 * exact_each, R)
    assert lost_any_each / R > ALPHA
    assert lost_any_all / R <= ALPHA + mc_margin(ALPHA, R)
    assert mc_close(lost_any_all / R, 2 * exact_all, R)


def _three_way_tie(rng, n):
    """Six hypotheses on shared instances.  Three are exactly tied for best (theta = 0.85): they
    all solve the 'core' instances and each solves a quarter of the others, independently.
    The other three are worse (theta = 0.836, 0.82 and 0.60)."""
    core = rng.random(n) < 0.80
    cols = [core | (~core & (rng.random(n) < 0.25)) for _ in range(3)]
    cols.append((core & (rng.random(n) < 0.97)) | (~core & (rng.random(n) < 0.30)))
    cols.append(core | (~core & (rng.random(n) < 0.10)))
    cols.append(rng.random(n) < 0.60)
    return np.column_stack(cols).astype(float)


THREE_WAY_THETA = np.array([0.85, 0.85, 0.85, 0.836, 0.82, 0.60])


def test_confidence_set_coverage_with_three_tied_maximisers():
    rng = np.random.default_rng(778)
    # the generator has the stated faithfulness values (the first three are tied by construction)
    np.testing.assert_allclose(_three_way_tie(rng, 200_000).mean(0), THREE_WAY_THETA, atol=0.005)
    n, R = 300, 1500
    kept_each = np.zeros(6)
    kept_all = np.zeros(6)
    all_three_each = all_three_all = 0
    for _ in range(R):
        S = _three_way_tie(rng, n)
        k_each = I.best_confidence_set(S, ALPHA, cover="each")
        k_all = I.best_confidence_set(S, ALPHA, cover="all")
        kept_each += k_each
        kept_all += k_all
        all_three_each += k_each[:3].all()
        all_three_all += k_all[:3].all()
    # cover="each": every maximiser, taken on its own, is kept with probability >= 1 - alpha
    assert np.all(kept_each[:3] / R >= 1 - ALPHA - mc_margin(ALPHA, R))
    # cover="all": all maximisers are kept simultaneously
    assert all_three_all / R >= 1 - ALPHA - mc_margin(ALPHA, R)
    assert all_three_all >= all_three_each
    # the set is informative: the clearly worse hypothesis is always excluded, the one that is
    # 0.03 worse most of the time, the one that is 0.014 worse only occasionally
    assert kept_each[5] == 0
    assert kept_each[4] / R < 0.7 < kept_each[3] / R < 0.99
    assert np.all(kept_all >= kept_each)


def test_confidence_set_coverage_with_tied_non_binary_scores():
    rng = np.random.default_rng(779)
    n, R = 200, 300
    lost = worse_kept = 0
    for _ in range(R):
        base = rng.random(n)
        S = np.column_stack(
            [
                np.clip(base + 0.2 * rng.standard_normal(n), 0, 1),
                np.clip(base + 0.2 * rng.standard_normal(n), 0, 1),  # same distribution: a tie
                0.5 * base,
            ]
        )
        keep = I.best_confidence_set(S, ALPHA, cover="all")
        lost += not keep[:2].all()
        worse_kept += keep[2]
    assert lost / R <= ALPHA + mc_margin(ALPHA, R)
    assert worse_kept == 0  # mean 0.25 against 0.5: excluded every time


# ---------------------------------------------------------------------------
# components: core, hull, necessity values
# ---------------------------------------------------------------------------


def test_core_hull_and_certified_components():
    membership = np.array(
        [[1, 1, 0, 0], [1, 0, 1, 0], [1, 1, 1, 0], [0, 1, 1, 0]], dtype=bool
    )
    core, hull = I.core_and_hull(membership, np.array([True, False, True, False]))
    assert list(core) == [True, True, False, False] and list(hull) == [True, True, True, False]
    core, hull = I.core_and_hull(membership, np.ones(4, dtype=bool))
    assert not core.any() and list(hull) == [True, True, True, False]
    core, hull = I.core_and_hull(membership, np.array([False, True, False, False]))
    np.testing.assert_array_equal(core, membership[1])
    np.testing.assert_array_equal(hull, membership[1])
    with pytest.raises(ValueError):
        I.core_and_hull(membership, np.zeros(4, dtype=bool))
    with pytest.raises(ValueError):
        I.core_and_hull(membership, np.ones(3, dtype=bool))
    # hypotheses 0 and 2 are perfect; 1 and 3 fail on 10 instances that the others solve:
    # p = 2^-10 is below 0.05 / 3 and below the default core threshold 0.05 / (3 * 3)
    # (three components belong to some but not all hypotheses), so exactly {0, 2} survives
    S = np.ones((30, 4))
    S[:10, [1, 3]] = 0.0
    out = I.certified_components(S, membership, ALPHA)
    assert list(out["keep"]) == [True, False, True, False] and out["set_size"] == 2
    assert list(out["core"]) == [True, True, False, False]
    assert list(out["hull"]) == [True, True, True, False]
    assert list(out["excluded"]) == [False, False, False, True]
    assert out["identified"] == pytest.approx(0.75)  # two necessary, one dispensable, one open


def test_necessity_values_formula_and_edge_cases():
    rng = np.random.default_rng(7)
    membership = np.array(
        [[1, 1, 0, 1], [1, 0, 1, 1], [0, 1, 1, 1], [1, 1, 1, 1], [1, 0, 0, 1], [0, 1, 0, 1]],
        dtype=bool,
    )
    theta = np.array([0.9, 0.8, 0.7, 0.95, 0.6, 0.5])
    binary = (rng.random((150, 6)) < theta).astype(float)
    graded = np.clip(rng.random((150, 6)) * 2 * theta, 0, 1)
    for S in (binary, graded):
        out = I.necessity_values(S, membership, ALPHA)
        L, U = E.exact_union_lcb(S, ALPHA / 2), E.exact_union_ucb(S, ALPHA / 2)
        est = S.mean(0)
        for j in range(3):
            w = membership[:, j]
            assert out["lower"][j] == pytest.approx(L[w].max() - U[~w].max(), rel=1e-12)
            assert out["upper"][j] == pytest.approx(U[w].max() - L[~w].max(), rel=1e-12)
            assert out["point"][j] == pytest.approx(est[w].max() - est[~w].max(), rel=1e-12)
            assert out["lower"][j] <= out["point"][j] <= out["upper"][j]
        # a component that every candidate contains has no defined necessity value
        assert all(np.isnan(out[k][3]) for k in ("lower", "upper", "point"))
    # restricting the class changes both the bounds (Bonferroni over 3) and the maxima
    S = (rng.random((150, 6)) < theta).astype(float)
    cand = np.array([True, True, True, False, False, False])
    out = I.necessity_values(S, membership, ALPHA, candidates=cand)
    L, U = E.exact_union_lcb(S[:, :3], ALPHA / 2), E.exact_union_ucb(S[:, :3], ALPHA / 2)
    w = membership[:3, 0]
    assert out["lower"][0] == pytest.approx(L[w].max() - U[~w].max(), rel=1e-12)
    np.testing.assert_array_equal(
        out["point"], I.necessity_values(S, membership, ALPHA, candidates=[0, 1, 2])["point"]
    )
    one = I.necessity_values(S, membership, ALPHA, candidates=np.array([True] + [False] * 5))
    assert np.all(np.isnan(one["lower"]))  # a class of one: every component is in all or in none
    # membership must describe the columns of S (a shorter matrix used to truncate S silently)
    for bad in (membership[:5], np.vstack([membership, membership[:1]]), membership[:, 0]):
        with pytest.raises(ValueError):
            I.necessity_values(S, bad, ALPHA)
    with pytest.raises(ValueError):
        I.necessity_values(S, membership, ALPHA, candidates=np.array([True, False]))


def test_necessity_intervals_cover_simultaneously():
    rng = np.random.default_rng(8)
    membership = np.array(
        [[1, 1, 0], [1, 0, 1], [0, 1, 1], [1, 1, 1], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 0]],
        dtype=bool,
    )
    # additive toy model: component 0 is worth 0.2, component 1 is worth 0.15, component 2 nothing
    theta = 0.5 + 0.2 * membership[:, 0] + 0.15 * membership[:, 1]
    nu = np.array(
        [theta[membership[:, j]].max() - theta[~membership[:, j]].max() for j in range(3)]
    )
    np.testing.assert_allclose(nu, [0.2, 0.15, 0.0])
    R, miss, sure = 300, 0, np.zeros(3)
    for _ in range(R):
        S = (rng.random((400, 1)) < theta[None, :]).astype(float)  # nested (comonotone) circuits
        out = I.necessity_values(S, membership, ALPHA)
        miss += bool(np.any((out["lower"] > nu + 1e-12) | (out["upper"] < nu - 1e-12)))
        sure += out["lower"] > 0
    assert miss / R <= ALPHA + mc_margin(ALPHA, R)
    # at n = 400 the two useful components are certified necessary most of the time, the
    # useless one never
    assert sure[0] / R > 0.9 and sure[1] / R > 0.5 and sure[2] == 0


# ---------------------------------------------------------------------------
# dominance (intersection--union) p-value, Theorem F
# ---------------------------------------------------------------------------


def test_dominance_pvalue_closed_forms_and_edge_cases():
    # the reference wins all 10 instances against both alternatives
    p, worst = I.dominance_pvalue(np.ones(10), np.zeros((10, 2)))
    assert p == pytest.approx(2.0**-10, rel=1e-12) and worst == 0
    assert isinstance(p, float) and isinstance(worst, int)
    # the maximum over the alternatives, attained by the best substitute
    ref = np.r_[np.ones(12), np.zeros(4)]
    alt = np.column_stack(
        [
            np.zeros(16),  # beaten 12 : 0   -> 2^-12
            np.r_[np.ones(4), np.zeros(8), np.ones(2), np.zeros(2)],  # beaten 8 : 2
            ref,  # identical                -> 1
        ]
    )
    p, worst = I.dominance_pvalue(ref, alt[:, :2])
    assert worst == 1 and p == pytest.approx(stats.binom.sf(7, 10, 0.5), rel=1e-12)
    assert I.dominance_pvalue(ref, alt[:, 0]) == (pytest.approx(2.0**-12, rel=1e-12), 0)  # 1-D
    assert I.dominance_pvalue(ref, alt) == (1.0, 2)  # an identical alternative can never be beaten
    # it is the last column of the matrix of paired p-values
    P = I.mcnemar_pvalues(np.column_stack([alt, ref]))
    assert I.dominance_pvalue(ref, alt[:, :2])[0] == pytest.approx(P[:2, -1].max(), rel=1e-12)
    # no alternative: necessity is relative to the rivals supplied, so there is nothing to certify
    with pytest.raises(ValueError):
        I.dominance_pvalue(ref, np.zeros((16, 0)))
    with pytest.raises(ValueError):
        I.dominance_pvalue(ref, [])
    # bounded scores: same construction with the finite-sample paired p-values
    rng = np.random.default_rng(9)
    refc = np.clip(0.8 + 0.1 * rng.standard_normal(300), 0, 1)
    altc = np.clip(np.array([0.5, 0.6]) + 0.1 * rng.standard_normal((300, 2)), 0, 1)
    p, worst = I.dominance_pvalue(refc, altc)
    Pc = I.bounded_paired_pvalues(np.column_stack([altc, refc]))
    assert worst == 1 and p == pytest.approx(Pc[1, -1], rel=1e-12) and p < 0.01
    # binary data may be sent through the bounded test on request
    pb, wb = I.dominance_pvalue(ref, alt[:, :2], method="bounded")
    Pb = I.bounded_paired_pvalues(np.column_stack([alt[:, :2], ref]))
    assert wb == 1 and pb == pytest.approx(Pb[1, -1], rel=1e-12)


def test_dominance_pvalue_rejects_malformed_input():
    rng = np.random.default_rng(10)
    ref = (rng.random(40) < 0.9).astype(float)
    alt = (rng.random((40, 3)) < 0.6).astype(float)
    # a matrix with the wrong number of rows used to be reshaped (scrambled) silently
    for bad in (alt.T, np.ones((80, 1)), np.ones(39), np.ones((40, 2, 2))):
        with pytest.raises(ValueError):
            I.dominance_pvalue(ref, bad)
    # forcing the exact binomial test on non-binary scores used to return NaN or nonsense
    with pytest.raises(ValueError):
        I.dominance_pvalue(ref, alt * 0.5, method="mcnemar")
    with pytest.raises(ValueError):
        I.dominance_pvalue(ref * 0.5, alt, method="mcnemar")
    with pytest.raises(ValueError):
        I.dominance_pvalue(ref * 3.0, alt)  # scores outside [0, 1]
    with pytest.raises(ValueError):
        I.dominance_pvalue(ref, alt, method="sign")
    with pytest.raises(ValueError):
        I.dominance_pvalue(np.array([1.0]), np.array([[0.5]]))  # bounded test with n = 1


def test_dominance_test_size_under_the_union_null_with_one_exact_tie():
    """Theorem F.  One alternative is exactly as faithful as the reference (it agrees with it on
    70% of the instances), five others are far worse.  The maximum p-value is then the p-value
    of the tied comparison, whose rejection probability is known exactly."""
    n, R, theta = 200, 3000, 0.8
    exact = exact_tie_rejection_probability(n, 0.3 * 2 * theta * (1 - theta), ALPHA)
    assert exact <= ALPHA
    rng = np.random.default_rng(4242)
    rej = rej_if_min = 0
    for r in range(R):
        ref = rng.random(n) < theta
        tied = np.where(rng.random(n) < 0.7, ref, rng.random(n) < theta)
        others = rng.random((n, 5)) < 0.5
        alt = np.column_stack([others[:, :2], tied, others[:, 2:]]).astype(float)
        p, worst = I.dominance_pvalue(ref.astype(float), alt)
        rej += p <= ALPHA
        assert worst == 2  # the tied alternative is named as the best substitute
        if r < 300:  # the wrong way to combine: "some alternative is significantly worse"
            rej_if_min += I.mcnemar_pvalues(np.column_stack([alt, ref]))[:-1, -1].min() <= ALPHA
    assert rej / R <= ALPHA + mc_margin(ALPHA, R)
    assert mc_close(rej / R, exact, R)
    assert rej_if_min / 300 > 0.99
    # power: a reference that beats every alternative by 0.2 is recognised
    hits = 0
    for _ in range(200):
        ref = (rng.random(n) < 0.9).astype(float)
        hits += I.dominance_pvalue(ref, (rng.random((n, 6)) < 0.7).astype(float))[0] <= ALPHA
    assert hits / 200 > 0.95


# ---------------------------------------------------------------------------
# swap neighbourhoods, gaps and the sample-size formula
# ---------------------------------------------------------------------------


def test_swap_neighbourhood():
    circuit, pool = {1, 2, 3}, range(8)  # five components outside the circuit
    assert I.swap_neighbourhood(circuit, pool, 2, r=0) == [frozenset({1, 3})]
    for r in range(0, 7):
        out = I.swap_neighbourhood(circuit, pool, 2, r=r)
        assert len(out) == sum(math.comb(5, k) for k in range(r + 1)) == len(set(out))
        assert all(isinstance(c, frozenset) and 2 not in c and {1, 3} <= c for c in out)
        assert all(len(c) <= 2 + r for c in out)
    assert I.swap_neighbourhood(circuit, pool, 2, r=1) == [
        frozenset({1, 3}), frozenset({0, 1, 3}), frozenset({1, 3, 4}), frozenset({1, 3, 5}),
        frozenset({1, 3, 6}), frozenset({1, 3, 7})]
    # the dropped component is never added back, and a repeated pool entry is used once
    assert I.swap_neighbourhood({1, 2}, [1, 2, 3], 1, r=1) == [frozenset({2}), frozenset({2, 3})]
    assert I.swap_neighbourhood({1}, [5, 5, 6, 5], 1, r=2) == [
        frozenset(), frozenset({5}), frozenset({6}), frozenset({5, 6})]
    assert I.swap_neighbourhood({"a", "b"}, iter(["a", "c"]), "a", r=3) == [
        frozenset({"b"}), frozenset({"b", "c"})]
    with pytest.raises(ValueError):
        I.swap_neighbourhood(circuit, pool, 9)


def test_gap_and_discordance():
    S = np.column_stack([two_columns(6, 2, both=10, neither=2), np.full(20, 0.5)])
    gap, disc = I.gap_and_discordance(S, ref=1)
    # column 0 against the reference (column 1): 6 losses and 2 wins out of 20
    np.testing.assert_allclose(gap, [(6 - 2) / 20, 0.0, 0.8 - 0.5])
    np.testing.assert_allclose(disc, [(6 + 2) / 20, 0.0, 0.5])
    rng = np.random.default_rng(11)
    T = (rng.random((200, 9)) < rng.uniform(0.3, 0.9, 9)).astype(float)
    for ref in (0, 4):
        gap, disc = I.gap_and_discordance(T, ref)
        assert np.all(np.abs(gap) <= disc + 1e-12)  # |gap| <= discordance, always
        np.testing.assert_allclose(disc, (T != T[:, [ref]]).mean(0))
        np.testing.assert_allclose(gap, T[:, ref].mean() - T.mean(0))


def test_identification_sample_size_formula():
    def formula(d, gap, m, alpha, beta):
        l, L = math.log((m - 1) / alpha), math.log(2 / beta)
        return 2 * d / gap**2 * (math.sqrt(l) + math.sqrt(L)) ** 2 + 2 / gap * (
            math.sqrt(l * L) + 2 * L / 3
        )

    assert I.identification_sample_size(0.1, 0.05, 100) == pytest.approx(
        formula(0.1, 0.05, 100, 0.05, 0.1), rel=1e-12
    )
    assert I.identification_sample_size(0.1, 0.05, 100) == pytest.approx(1880.55, abs=0.01)
    assert I.identification_sample_size(0.3, 0.3, 2, 0.01, 0.2) == pytest.approx(
        formula(0.3, 0.3, 2, 0.01, 0.2), rel=1e-12
    )
    base = I.identification_sample_size(0.2, 0.05, 50)
    assert I.identification_sample_size(0.4, 0.05, 50) > base  # more disagreement
    assert 3.5 * base < I.identification_sample_size(0.2, 0.025, 50) < 4 * base  # ~ 1 / gap^2
    assert I.identification_sample_size(0.2, 0.05, 5000) > base  # larger class, but only ...
    assert I.identification_sample_size(0.2, 0.05, 5000) < 2.5 * base  # ... logarithmically
    assert I.identification_sample_size(0.2, 0.05, 50, beta=0.01) > base
    # two regimes of the reading after Theorem D: n ~ log m / gap^2 for d ~ 1, and
    # n ~ log m / (rho^2 d) when gap = rho d
    assert I.identification_sample_size(0.01, 0.005, 50) == pytest.approx(
        10 * I.identification_sample_size(0.1, 0.05, 50), rel=1e-12
    )
    # a class of one has no competitor; it is treated like a class of two
    assert I.identification_sample_size(0.1, 0.05, 1) == I.identification_sample_size(0.1, 0.05, 2)
    # a class too large for a float (all subsets of 2000 components) is handled in log space
    huge = I.identification_sample_size(0.1, 0.05, 2**2000)
    l, L = 2000 * math.log(2) - math.log(0.05), math.log(20)
    first = 2 * 0.1 / 0.05**2 * (math.sqrt(l) + math.sqrt(L)) ** 2
    second = 2 / 0.05 * (math.sqrt(l * L) + 2 * L / 3)
    assert huge == pytest.approx(first + second, rel=1e-9)
    for d, gap in [(0.1, 0.2), (0.1, 0.0), (0.1, -0.05), (1.5, 0.5)]:
        with pytest.raises(ValueError):
            I.identification_sample_size(d, gap, 10)


def _easy_hard(rng, n, d, gap):
    """The construction in the proof of Theorem D.3, m = 2: an instance is 'hard' with
    probability 2 d; on hard instances the best hypothesis succeeds with probability
    1/2 + gap / (2 d), the competitor with probability 1/2, independently."""
    hard = rng.random(n) < 2 * d
    S = np.ones((n, 2))
    S[hard, 0] = rng.random(int(hard.sum())) < 0.5 + gap / (2 * d)
    S[hard, 1] = rng.random(int(hard.sum())) < 0.5
    return S


def test_sample_size_formula_delivers_the_promised_power():
    """Theorem D.2: with n at least the formula, a competitor at discordance d and gap Delta
    survives in the confidence set with probability at most beta."""
    rng = np.random.default_rng(12)
    d, gap, beta = 0.2, 0.1, 0.1
    g, disc = I.gap_and_discordance(_easy_hard(rng, 200_000, d, gap), 0)
    assert g[1] == pytest.approx(gap, abs=0.005) and disc[1] == pytest.approx(d, abs=0.005)
    n = math.ceil(I.identification_sample_size(d, gap, 2, ALPHA, beta))
    assert n == 580
    R = 400
    survive = {}
    for frac in (1.0, 0.1):
        kept = 0
        for _ in range(R):
            kept += I.best_confidence_set(_easy_hard(rng, int(n * frac), d, gap), ALPHA)[1]
        survive[frac] = kept / R
    assert survive[1.0] <= beta
    assert survive[0.1] > 0.3  # and a tenth of it is clearly not enough
