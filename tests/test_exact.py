"""Tests for :mod:`psf.exact` (Theorems B and C of ``notes/theory_v2.md``).

Three kinds of test:

* **closed forms** -- values that can be written down by hand;
* **edge cases** -- ``x = 0``, ``x = n``, ``n = 1``, ``m = 1``, degenerate
  inputs, invalid levels, and error budgets far below double precision;
* **validity** -- exact enumeration over the binomial sample space wherever it
  is small enough (no Monte-Carlo error at all), seeded Monte Carlo otherwise.

Monte-Carlo replications are laid out as *columns* of one score matrix (with
``family_size`` keeping the per-replication correction), so that a whole
simulation is a single vectorised call.  A Monte-Carlo frequency whose true
value is at most ``p`` is allowed to exceed ``p`` by three binomial standard
errors, ``mc_margin(p, R)``; where the true value is known exactly the frequency
must lie within four standard errors of it, ``mc_close``.
"""

from __future__ import annotations

import math
import os
import sys
import warnings

import numpy as np
import pytest
from scipy import stats

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from psf import bounds as B  # noqa: E402
from psf import exact as E  # noqa: E402

ALPHA = 0.05


def mc_margin(p: float, R: int) -> float:
    """Three standard errors of a frequency over ``R`` replications with true value ``p``."""
    return 3.0 * math.sqrt(p * (1.0 - p) / R)


def mc_close(freq: float, exact: float, R: int) -> bool:
    """Is a Monte-Carlo frequency within four standard errors of its exactly known value?"""
    return abs(freq - exact) <= 4.0 * math.sqrt(exact * (1.0 - exact) / R)


# ---------------------------------------------------------------------------
# Clopper--Pearson: closed forms, defining equations, exactness
# ---------------------------------------------------------------------------


def test_clopper_pearson_closed_forms():
    for n in (1, 2, 10, 2000):
        for d in (0.2, 0.05, 1e-3, 1e-9):
            assert E.clopper_pearson_lcb(0, n, d) == 0.0  # no success certifies nothing
            assert E.clopper_pearson_ucb(n, n, d) == 1.0
            assert E.clopper_pearson_lcb(n, n, d) == pytest.approx(d ** (1 / n), rel=1e-12)
            assert E.clopper_pearson_ucb(0, n, d) == pytest.approx(1 - d ** (1 / n), rel=1e-10)
    # a single observation: a success certifies delta, a failure caps theta at 1 - delta
    assert E.clopper_pearson_lcb(1, 1, 0.05) == pytest.approx(0.05, rel=1e-12)
    assert E.clopper_pearson_ucb(0, 1, 0.05) == pytest.approx(0.95, rel=1e-12)
    # n = 2, x = 1:  P(X >= 1) = 1 - (1 - p)^2 = delta   and   P(X <= 1) = 1 - p^2 = delta
    assert E.clopper_pearson_lcb(1, 2, 0.05) == pytest.approx(1 - math.sqrt(0.95), rel=1e-12)
    assert E.clopper_pearson_ucb(1, 2, 0.05) == pytest.approx(math.sqrt(0.95), rel=1e-12)
    # the "rule of three": no failure in n trials caps the failure rate near 3 / n
    assert 1 - E.clopper_pearson_lcb(300, 300, 0.05) == pytest.approx(3 / 300, rel=0.01)


def test_clopper_pearson_is_vectorised_and_checks_its_arguments():
    L = E.clopper_pearson_lcb([0, 5, 10], 10, [0.05, 0.01, 0.001])
    assert L.shape == (3,)
    assert L[0] == 0.0 and L[2] == pytest.approx(0.001**0.1, rel=1e-12)
    assert L[1] == pytest.approx(float(E.clopper_pearson_lcb(5, 10, 0.01)), rel=1e-14)
    assert E.clopper_pearson_lcb(3, [5, 10], 0.05).shape == (2,)
    assert E.clopper_pearson_ucb(np.array([[1], [2]]), 10, [0.05, 0.01, 0.2]).shape == (2, 3)
    for bad_x in (-1, 11):
        with pytest.raises(ValueError):
            E.clopper_pearson_lcb(bad_x, 10, 0.05)
        with pytest.raises(ValueError):
            E.clopper_pearson_ucb(bad_x, 10, 0.05)
    # degenerate sample size
    assert E.clopper_pearson_lcb(0, 0, 0.05) == 0.0 and E.clopper_pearson_ucb(0, 0, 0.05) == 1.0
    # delta = 0 asks for certainty
    assert E.clopper_pearson_lcb(5, 10, 0.0) == 0.0 and E.clopper_pearson_ucb(5, 10, 0.0) == 1.0


def test_clopper_pearson_solves_the_binomial_tail_equations():
    rng = np.random.default_rng(0)
    n = rng.integers(1, 400, size=400)
    x = rng.integers(0, n + 1)
    d = 10.0 ** rng.uniform(-6, -0.31, size=400)  # delta between 1e-6 and 0.49
    L, U = E.clopper_pearson_lcb(x, n, d), E.clopper_pearson_ucb(x, n, d)
    assert np.all((0 <= L) & (L <= x / n) & (x / n <= U) & (U <= 1))
    pos = x > 0
    np.testing.assert_allclose(stats.binom.sf(x[pos] - 1, n[pos], L[pos]), d[pos], rtol=1e-7)
    top = (x < n) & (U < 1 - 1e-6)  # nearer to 1 the tail is too sensitive to one ulp of U
    np.testing.assert_allclose(stats.binom.cdf(x[top], n[top], U[top]), d[top], rtol=1e-6)
    # the upper bound is the mirror image of the lower bound
    np.testing.assert_allclose(U, 1 - E.clopper_pearson_lcb(n - x, n, d), rtol=0, atol=1e-15)
    # both are monotone in the number of successes
    xs = np.arange(51)
    assert np.all(np.diff(E.clopper_pearson_lcb(xs, 50, 0.01)) > 0)
    assert np.all(np.diff(E.clopper_pearson_ucb(xs, 50, 0.01)) > 0)


def test_single_hypothesis_coverage_is_exact_by_enumeration():
    """P(theta < L(X)) and P(theta > U(X)) summed over the whole sample space: never above
    delta, and equal to delta just inside each jump of the Clopper--Pearson bound."""
    for n in (1, 2, 7, 30):
        xs = np.arange(n + 1)
        for d in (0.2, 0.05, 0.001):
            Lcp, Ucp = E.clopper_pearson_lcb(xs, n, d), E.clopper_pearson_ucb(xs, n, d)
            Lkl, Ukl = E.kl_lcb(xs / n, n, d), E.kl_ucb(xs / n, n, d)
            thetas = np.concatenate(
                [np.linspace(0.001, 0.999, 500), Lcp[1:] * (1 - 1e-9), Ucp[:-1] * (1 + 1e-9)]
            )
            pmf = stats.binom.pmf(xs[None, :], n, thetas[:, None])

            def miss_low(L):
                return (pmf * (L[None, :] > thetas[:, None])).sum(axis=1)

            def miss_up(U):
                return (pmf * (U[None, :] < thetas[:, None])).sum(axis=1)

            for worst in (miss_low(Lcp).max(), miss_up(Ucp).max()):
                assert worst <= d * (1 + 1e-7)
                assert worst >= d * (1 - 1e-5)  # exact, not merely conservative
            assert miss_low(Lkl).max() <= d * (1 + 1e-9)
            assert miss_up(Ukl).max() <= d * (1 + 1e-9)
            # the KL form is never tighter than the exact one (Theorem B)
            assert np.all(Lkl <= Lcp + 1e-12) and np.all(Ukl >= Ucp - 1e-12)


# ---------------------------------------------------------------------------
# KL (Chernoff--Hoeffding) bounds
# ---------------------------------------------------------------------------


def test_kl_bernoulli_closed_forms_and_conventions():
    assert E.kl_bernoulli(0.5, 0.25) == pytest.approx(0.5 * math.log(4 / 3), rel=1e-12)
    assert E.kl_bernoulli(1.0, 0.3) == pytest.approx(-math.log(0.3), rel=1e-12)
    assert E.kl_bernoulli(0.0, 0.3) == pytest.approx(-math.log(0.7), rel=1e-12)
    q = np.array([0.0, 0.0, 1.0, 1.0, 0.5, 0.5, 0.3])
    p = np.array([0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.3])
    np.testing.assert_array_equal(
        E.kl_bernoulli(q, p), [0.0, np.inf, np.inf, 0.0, np.inf, np.inf, 0.0]
    )
    rng = np.random.default_rng(1)
    a, b = rng.random(1000), rng.random(1000)
    assert np.all(E.kl_bernoulli(a, b) >= 0.0)
    # Pinsker: kl(q || p) >= 2 (q - p)^2
    assert np.all(E.kl_bernoulli(a, b) >= 2 * (a - b) ** 2 - 1e-12)


def test_kl_bounds_closed_forms():
    for n in (1, 5, 50, 2000):
        for d in (0.2, 0.05, 1e-6):
            eps = math.log(1 / d) / n
            # perfect and hopeless samples: kl(1 || p) = -log p, kl(0 || p) = -log(1 - p)
            assert E.kl_lcb(1.0, n, d) == pytest.approx(d ** (1 / n), rel=1e-12)
            assert E.kl_ucb(0.0, n, d) == pytest.approx(1 - d ** (1 / n), rel=1e-10)
            assert E.kl_lcb(0.0, n, d) == 0.0 and E.kl_ucb(1.0, n, d) == 1.0
            # mean one half: kl(1/2 || p) = -log(4 p (1 - p)) / 2, a quadratic in p
            x = math.exp(-2 * eps)
            root = 0.5 * x / (1 + math.sqrt(1 - x))
            got = float(E.kl_lcb(0.5, n, d))
            assert got <= root * (1 + 1e-12)  # never on the optimistic side of the root
            # 60 bisection steps on [0, 1/2] resolve the root to about 4e-19 in absolute terms
            assert got == pytest.approx(root, rel=1e-9, abs=1e-18)
            assert float(E.kl_ucb(0.5, n, d)) == pytest.approx(1 - root, rel=1e-12)
    # delta and log_delta are two spellings of the same level
    assert E.kl_lcb(0.7, 40, 0.01) == pytest.approx(
        float(E.kl_lcb(0.7, 40, log_delta=math.log(0.01))), rel=1e-13
    )
    assert E.kl_ucb(0.7, 40, 0.01) == pytest.approx(
        float(E.kl_ucb(0.7, 40, log_delta=math.log(0.01))), rel=1e-13
    )
    for f in (E.kl_lcb, E.kl_ucb):
        with pytest.raises(ValueError):
            f(0.5, 10)
        with pytest.raises(ValueError):
            f(0.5, 10, 0.05, log_delta=-3.0)


def test_kl_inversion_returns_the_conservative_end_of_the_bracket():
    rng = np.random.default_rng(2)
    mean = rng.uniform(0.02, 0.98, 500)
    n = rng.integers(2, 2000, 500)
    d = 10.0 ** rng.uniform(-8, -0.5, 500)
    eps = np.log(1 / d) / n
    L, U = E.kl_lcb(mean, n, d), E.kl_ucb(mean, n, d)
    assert np.all((0 <= L) & (L <= mean) & (mean <= U) & (U <= 1))
    # the returned point is outside the region {p : kl(mean || p) <= eps} (or on its edge) ...
    assert np.all(E.kl_bernoulli(mean, L) >= eps * (1 - 1e-9))
    assert np.all(E.kl_bernoulli(mean, U) >= eps * (1 - 1e-9))
    # ... but only just: a step of 1e-9 back towards the mean is inside
    assert np.all(E.kl_bernoulli(mean, np.minimum(L + 1e-9, mean)) <= eps)
    assert np.all(E.kl_bernoulli(mean, np.maximum(U - 1e-9, mean)) <= eps)
    # a level so strict that the root is below the resolution of the bisection gives 0, not garbage
    assert E.kl_lcb(0.5, 10, log_delta=-1e6) == 0.0
    assert E.kl_ucb(0.5, 10, log_delta=-1e6) == 1.0
    assert E.kl_lcb(1.0, 10, log_delta=-np.inf) == 0.0


def test_kl_bounds_broadcast_like_the_clopper_pearson_ones():
    # a scalar mean with several levels or sample sizes used to raise
    deltas = np.array([0.05, 0.01])
    L = E.kl_lcb(0.9, 100, delta=deltas)
    assert L.shape == (2,)
    assert L[0] == E.kl_lcb(0.9, 100, 0.05) and L[1] == E.kl_lcb(0.9, 100, 0.01)
    U = E.kl_ucb(0.9, np.array([10, 100]), delta=0.05)
    assert U.shape == (2,) and U[0] > U[1]
    assert E.kl_lcb(np.array([0.9, 0.8]), 100, 0.05).shape == (2,)


def test_kl_bounds_reject_a_mean_outside_the_unit_interval():
    # a "mean" of 1.2 used to be clipped to 1 and certified as if the sample were perfect
    for bad in (1.2, -0.3, np.array([0.5, 1.01])):
        with pytest.raises(ValueError):
            E.kl_lcb(bad, 10, 0.05)
        with pytest.raises(ValueError):
            E.kl_ucb(bad, 10, 0.05)
    # rounding noise around the end points is still tolerated
    assert E.kl_lcb(1.0 + 2e-16, 10, 0.05) == E.kl_lcb(1.0, 10, 0.05)
    assert E.kl_ucb(-1e-17, 10, 0.05) == E.kl_ucb(0.0, 10, 0.05)


def test_invalid_levels_give_nan_never_the_point_estimate():
    """A NaN or out-of-range level used to make the bisection return the sample mean, the
    most optimistic value there is."""
    with np.errstate(invalid="ignore"):
        for bad in (float("nan"), 2.0, -0.1):
            assert np.isnan(E.kl_lcb(0.9, 100, delta=bad))
            assert np.isnan(E.kl_ucb(0.9, 100, delta=bad))
            assert np.isnan(E.clopper_pearson_lcb(90, 100, bad))
            assert np.isnan(E.clopper_pearson_ucb(90, 100, bad))
        assert np.isnan(E.kl_lcb(0.9, 100, log_delta=float("nan")))
        assert np.isnan(E.kl_lcb(float("nan"), 100, 0.05))
        # only the offending entry is affected
        out = E.kl_lcb(np.array([0.9, 0.9]), 100, delta=np.array([np.nan, 0.05]))
        assert np.isnan(out[0]) and out[1] == E.kl_lcb(0.9, 100, 0.05)
    S = (np.random.default_rng(3).random((50, 4)) < 0.8).astype(float)
    for method in ("cp", "kl"):
        with pytest.raises(ValueError):
            E.exact_union_lcb(S, log_prior=np.array([np.nan, -2.0, -2.0, -2.0]), method=method)
        with pytest.raises(ValueError):
            E.exact_union_ucb(S, log_prior=np.array([np.nan, -2.0, -2.0, -2.0]), method=method)


def test_theorem_B_ordering_and_fast_rate_relaxation():
    """L_CP >= L_kl >= thetahat - sqrt(2 (1 - thetahat) l / n) - 2 l / n, and a hypothesis that
    is perfect on the sample is certified at exp(-l / n) >= 1 - l / n."""
    rng = np.random.default_rng(4)
    n = rng.integers(1, 3000, 600)
    x = rng.integers(0, n + 1)
    x[:100] = n[:100]  # plenty of perfect samples
    l = rng.uniform(0.7, 60.0, 600)  # l = log(1 / (alpha pi(c)))
    d = np.exp(-l)
    that = x / n
    Lcp, Lkl = E.clopper_pearson_lcb(x, n, d), E.kl_lcb(that, n, log_delta=-l)
    Ucp, Ukl = E.clopper_pearson_ucb(x, n, d), E.kl_ucb(that, n, log_delta=-l)
    assert np.all(Lkl <= Lcp + 1e-12)
    assert np.all(Ukl >= Ucp - 1e-12)
    assert np.all(that - np.sqrt(2 * (1 - that) * l / n) - 2 * l / n <= Lkl + 1e-12)
    perfect = x == n
    np.testing.assert_allclose(Lcp[perfect], np.exp(-l[perfect] / n[perfect]), rtol=1e-10)
    # (the bisection resolves a root to about 1e-18 in absolute terms, hence the atol)
    np.testing.assert_allclose(
        Lkl[perfect], np.exp(-l[perfect] / n[perfect]), rtol=1e-10, atol=1e-17
    )
    assert np.all(Lcp[perfect] >= 1 - l[perfect] / n[perfect] - 1e-12)
    assert E.perfect_score_lcb(2000, 0.05, -39.25) == pytest.approx(
        math.exp((math.log(0.05) - 39.25) / 2000), rel=1e-14
    )
    assert E.perfect_score_lcb(7, 0.05) == pytest.approx(0.05 ** (1 / 7), rel=1e-14)
    # log-space: a prior mass of exp(-1e4) is no problem
    assert E.perfect_score_lcb(10**6, 0.05, -1e4) == pytest.approx(math.exp(-0.010003), rel=1e-6)


def test_numbers_quoted_in_the_theory_notes():
    # Theorem B: perfect circuits of 10 and of 72 of the 144 heads, n = 2000, size-stratified prior
    lp = B.size_stratified_log_prior(np.array([10, 72]), 144)
    S = np.ones((2000, 2))
    L = E.exact_union_lcb(S, 0.05, log_prior=lp)
    assert L[0] == pytest.approx(0.979, abs=5e-4) and L[1] == pytest.approx(0.949, abs=5e-4)
    np.testing.assert_allclose(L, [E.perfect_score_lcb(2000, 0.05, v) for v in lp], rtol=1e-12)
    old = B.occam_lcb(S, lp, 0.05)  # the empirical-Bernstein Occam bound of the first version
    assert old[0] == pytest.approx(0.950, abs=5e-4) and old[1] == pytest.approx(0.877, abs=1e-3)
    # Theorem C: 15 IOI frames, the 59 templates needed for 0.95, and the cost of a search
    assert E.template_ceiling(15) == pytest.approx(0.82, abs=5e-3)
    assert E.templates_needed(0.95) == 59
    assert E.template_ceiling(58) < 0.95 <= E.template_ceiling(59)
    assert E.template_ceiling(30, 0.05, 840) == pytest.approx(0.72, abs=5e-3)
    for G in (50, 100, 1000):  # alpha^(1/G) ~ 1 - 3.0 / G at alpha = 0.05
        assert 1 - E.template_ceiling(G) == pytest.approx(3.0 / G, rel=0.04)


# ---------------------------------------------------------------------------
# simultaneous bounds over a class
# ---------------------------------------------------------------------------


def test_union_bound_levels_and_priors():
    rng = np.random.default_rng(5)
    S = (rng.random((80, 6)) < 0.85).astype(float)
    x, n, m = S.sum(0), 80, 6
    # default: uniform prior over the columns
    np.testing.assert_allclose(
        E.exact_union_lcb(S, ALPHA), E.clopper_pearson_lcb(x, n, ALPHA / m), rtol=1e-13
    )
    np.testing.assert_allclose(
        E.exact_union_ucb(S, ALPHA), E.clopper_pearson_ucb(x, n, ALPHA / m), rtol=1e-13
    )
    # family_size overrides the number of columns (S may hold a subset of the class searched)
    np.testing.assert_allclose(
        E.exact_union_lcb(S, ALPHA, family_size=1000),
        E.clopper_pearson_lcb(x, n, ALPHA / 1000),
        rtol=1e-13,
    )
    # a uniform log-prior is the same thing as the default
    np.testing.assert_allclose(
        E.exact_union_lcb(S, ALPHA, log_prior=np.full(m, -math.log(m))),
        E.exact_union_lcb(S, ALPHA),
        rtol=1e-12,
    )
    # a non-uniform prior moves budget between hypotheses
    lp = np.log(np.array([0.5, 0.25, 0.125, 0.0625, 0.03125, 0.03125]))
    np.testing.assert_allclose(
        E.exact_union_lcb(S, ALPHA, log_prior=lp),
        E.clopper_pearson_lcb(x, n, ALPHA * np.exp(lp)),
        rtol=1e-12,
    )
    # method="kl" is the Chernoff--Hoeffding form at the same levels, never above the exact one
    Lkl = E.exact_union_lcb(S, ALPHA, method="kl")
    np.testing.assert_allclose(Lkl, E.kl_lcb(x / n, n, ALPHA / m), rtol=1e-13)
    assert np.all(Lkl <= E.exact_union_lcb(S, ALPHA, method="cp"))
    assert np.all(E.exact_union_ucb(S, ALPHA, method="kl") >= E.exact_union_ucb(S, ALPHA))
    # a hypothesis with prior mass zero gets the trivial bounds
    lp0 = np.array([-np.inf, -1.8, -1.8, -1.8, -1.8, -1.8])
    assert E.exact_union_lcb(S, ALPHA, log_prior=lp0)[0] == 0.0
    assert E.exact_union_ucb(S, ALPHA, log_prior=lp0)[0] == 1.0


def test_union_bound_argument_checks():
    S = (np.random.default_rng(6).random((30, 3)) < 0.7).astype(float)
    for bad_alpha in (0.0, 1.0, -0.1, 1.5):
        with pytest.raises(ValueError):
            E.exact_union_lcb(S, alpha=bad_alpha)
    with pytest.raises(ValueError):  # a prior with total mass 3
        E.exact_union_lcb(S, log_prior=np.zeros(3))
    with pytest.raises(ValueError):
        E.exact_union_lcb(S, log_prior=np.full(2, -3.0))
    with pytest.raises(ValueError):
        E.exact_union_lcb(S, family_size=0)
    with pytest.raises(ValueError):
        E.exact_union_lcb(S, method="wald")
    with pytest.raises(ValueError):
        E.exact_union_lcb(S[:, 0])  # one-dimensional
    for bad in (S * 2.0, S - 0.5):
        with pytest.raises(ValueError):
            E.exact_union_lcb(bad)
        with pytest.raises(ValueError):
            E.exact_union_ucb(bad)


def test_non_binary_scores_never_reach_the_binomial_bound():
    rng = np.random.default_rng(7)
    S = rng.random((60, 4))
    assert not E.is_binary(S) and E.is_binary((S > 0.5).astype(float)) and E.is_binary(S > 0.5)
    for f in (E.exact_union_lcb, E.exact_union_ucb):
        with pytest.raises(ValueError):
            f(S, method="cp")
        np.testing.assert_array_equal(f(S), f(S, method="kl"))  # "auto" switches to KL
    # boolean and integer matrices are binary scores like any other
    for as_other in (S > 0.5, (S > 0.5).astype(int)):
        np.testing.assert_array_equal(
            E.exact_union_lcb(as_other), E.exact_union_lcb((S > 0.5).astype(float), method="cp")
        )
    # one fractional score is enough
    T = (S > 0.5).astype(float)
    T[0, 0] = 0.5
    with pytest.raises(ValueError):
        E.exact_union_lcb(T, method="cp")
    np.testing.assert_array_equal(E.exact_union_lcb(T), E.exact_union_lcb(T, method="kl"))


def test_union_bound_edge_cases():
    # n = 1: a single success among m = 2 hypotheses certifies alpha / 2, a failure nothing
    np.testing.assert_allclose(E.exact_union_lcb(np.array([[1.0, 0.0]]), ALPHA), [0.025, 0.0])
    np.testing.assert_allclose(E.exact_union_ucb(np.array([[1.0, 0.0]]), ALPHA), [1.0, 0.975])
    # x = 0 and x = n in the same matrix, n = 40, m = 3
    S = np.column_stack([np.zeros(40), np.ones(40), np.r_[np.ones(20), np.zeros(20)]])
    L, U = E.exact_union_lcb(S, ALPHA), E.exact_union_ucb(S, ALPHA)
    assert L[0] == 0.0 and U[1] == 1.0
    assert L[1] == pytest.approx((ALPHA / 3) ** (1 / 40), rel=1e-12)
    assert U[0] == pytest.approx(1 - (ALPHA / 3) ** (1 / 40), rel=1e-12)
    assert L[2] == pytest.approx(1 - U[2], rel=1e-12)  # symmetric at x = n / 2
    # all-equal columns get equal bounds
    Seq = np.repeat(S[:, [2]], 5, axis=1)
    assert np.ptp(E.exact_union_lcb(Seq, ALPHA)) == 0.0
    assert np.ptp(E.exact_union_lcb(Seq * 0.5, ALPHA)) == 0.0
    # m = 1 is the held-out bound
    one = S[:, [2]]
    assert E.exact_union_lcb(one, ALPHA)[0] == E.exact_heldout_lcb(one[:, 0], ALPHA)


def test_heldout_bound():
    for n in (1, 7, 40):
        for x in range(n + 1):
            s = np.r_[np.ones(x), np.zeros(n - x)]
            assert E.exact_heldout_lcb(s, ALPHA) == pytest.approx(
                float(E.clopper_pearson_lcb(x, n, ALPHA)), rel=1e-13, abs=0.0
            )
    # perfect on the held-out set: alpha^(1/n), strictly below the point estimate (a t interval
    # would return exactly 1 here)
    assert E.exact_heldout_lcb(np.ones(40)) == pytest.approx(0.05 ** (1 / 40), rel=1e-12)
    assert E.exact_heldout_lcb(np.ones(1)) == pytest.approx(0.05, rel=1e-12)
    assert E.exact_heldout_lcb(np.zeros(5)) == 0.0
    # not binary: the KL bound
    assert E.exact_heldout_lcb(np.full(40, 0.5)) == pytest.approx(
        float(E.kl_lcb(0.5, 40, 0.05)), rel=1e-13
    )
    assert isinstance(E.exact_heldout_lcb(np.ones(3)), float)
    # one hypothesis only: a column or a row is fine, a matrix is not (it used to be pooled
    # into a single sample of n * m observations)
    s = np.r_[np.ones(18), np.zeros(2)]
    assert E.exact_heldout_lcb(s[:, None]) == E.exact_heldout_lcb(s)
    assert E.exact_heldout_lcb(s[None, :]) == E.exact_heldout_lcb(s)
    with pytest.raises(ValueError):
        E.exact_heldout_lcb(np.ones((20, 3)))


def test_levels_far_below_double_precision():
    """Occam priors over huge classes: the per-hypothesis level alpha * pi(c) underflows.

    SciPy's beta quantile returns NaN or garbage (with a RuntimeWarning) from about
    log(delta) = -190 downwards; none of that may reach the caller."""
    rng = np.random.default_rng(8)
    theta = np.array([1.0, 0.99, 0.9, 0.5, 0.05, 0.0])
    S = (rng.random((300, 6)) < theta).astype(float)
    mean, n = S.mean(0), 300
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        prev_L = prev_U = None
        for lp in (-2.0, -30.0, -100.0, -189.0, -191.0, -300.0, -640.0, -649.0, -651.0, -800.0,
                   -5000.0, -1e6):
            prior = np.full(6, lp)
            L = E.exact_union_lcb(S, ALPHA, log_prior=prior)
            U = E.exact_union_ucb(S, ALPHA, log_prior=prior)
            assert np.all(np.isfinite(L)) and np.all((0 <= L) & (L <= mean))
            assert np.all(np.isfinite(U)) and np.all((mean <= U) & (U <= 1))
            ld = math.log(ALPHA) + lp
            # never looser than the KL form at the same level, which is the documented fallback
            assert np.all(L >= E.kl_lcb(mean, n, log_delta=ld) - 1e-15)
            assert np.all(U <= E.kl_ucb(mean, n, log_delta=ld) + 1e-15)
            if prev_L is not None:  # a stricter level never gives a tighter bound
                assert np.all(L <= prev_L + 1e-12) and np.all(U >= prev_U - 1e-12)
            prev_L, prev_U = L, U
        # a class too large for a float: family_size as a Python integer
        L = E.exact_union_lcb(S, ALPHA, family_size=2**5000)
        ld = math.log(ALPHA) - math.log(2**5000)
        np.testing.assert_array_equal(L, E.kl_lcb(mean, n, log_delta=ld))
        assert L[0] == pytest.approx(math.exp(ld / n), rel=1e-12)  # the perfect column
        assert np.all(np.diff(L) <= 0) and L[-1] == 0.0
        assert E.template_ceiling(30, ALPHA, 2**5000) == pytest.approx(
            math.exp((math.log(ALPHA) - 5000 * math.log(2)) / 30), rel=1e-12
        )
        assert E.templates_needed(0.5, ALPHA, 2**5000) == 5005  # ceil(5000 + log2(20))


def test_clopper_pearson_with_tiny_delta_is_valid_or_falls_back():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        # these used to be NaN (the first two) or about 1e5 times too large (the third)
        for x, n, d in [(4, 5, 1e-131), (3, 5, 1e-109), (2, 5, math.exp(-250)), (6, 200, 1e-150)]:
            L = float(E.clopper_pearson_lcb(x, n, d))
            assert math.isfinite(L) and L >= float(E.kl_lcb(x / n, n, d))
            assert L == 0.0 or stats.binom.logsf(x - 1, n, L) <= math.log(d) + 1e-5
            assert float(E.clopper_pearson_ucb(n - x, n, d)) == 1.0 - L
        # on a grid reaching down to delta = e^-700: whatever is returned satisfies the
        # defining inequality P(Binomial(n, L) >= x) <= delta, and is at least the KL bound
        for n in (5, 20, 100, 2000):
            xs = np.unique(np.r_[np.arange(1, min(n, 12) + 1), n // 2, n - 1, n]).astype(float)
            for ld in (-37.0, -120.0, -190.0, -200.0, -250.0, -400.0, -600.0, -700.0):
                d = math.exp(ld)
                L = E.clopper_pearson_lcb(xs, n, d)
                assert np.all(np.isfinite(L)) and np.all(L >= 0)
                with np.errstate(divide="ignore"):
                    log_tail = stats.binom.logsf(xs - 1, n, L)
                assert np.all(log_tail <= ld + 1e-5), (n, ld)
                assert np.all(L >= E.kl_lcb(xs / n, n, log_delta=ld) - 1e-300), (n, ld)
    # in the range where SciPy is reliable the exact value is returned, not the fallback
    xs = np.arange(1, 100).astype(float)
    for ld in (-3.0, -37.0, -120.0, -180.0):
        L = E.clopper_pearson_lcb(xs, 100, math.exp(ld))
        np.testing.assert_allclose(stats.binom.logsf(xs - 1, 100, L), ld, rtol=1e-9)
        assert np.all(L > E.kl_lcb(xs / 100, 100, log_delta=ld))


def test_upper_bound_stays_exact_for_small_delta():
    """The direct formula beta.ppf(1 - delta, x + 1, n - x) returns exactly 1 once 1 - delta
    rounds to 1 (delta below about 1e-16) and is off in the third decimal just above that."""
    for x, n in [(50, 100), (0, 100), (3, 20), (1990, 2000)]:
        for d in (1e-12, 1.7e-16, 1e-17, 1e-40):
            U = float(E.clopper_pearson_ucb(x, n, d))
            assert U < 1.0
            assert U == pytest.approx(float(stats.beta.isf(d, x + 1.0, n - x)), abs=1e-12)
            assert U <= float(E.kl_ucb(x / n, n, d)) + 1e-15
            # the defining equation P(Binomial(n, U) <= x) = delta
            assert stats.binom.logcdf(x, n, U) == pytest.approx(math.log(d), rel=1e-6)
    # simultaneous version with an Occam prior of exp(-60) per hypothesis
    S = (np.random.default_rng(9).random((50, 4)) < 0.8).astype(float)
    prior = np.full(4, -60.0)
    U = E.exact_union_ucb(S, ALPHA, log_prior=prior)
    assert np.all(U < 1.0)
    assert np.all(U <= E.exact_union_ucb(S, ALPHA, log_prior=prior, method="kl"))
    np.testing.assert_allclose(
        U, 1 - E.exact_union_lcb(1 - S, ALPHA, log_prior=prior), rtol=0, atol=1e-15
    )


def test_simultaneous_bounds_cover_at_the_argmax():
    """Complete null near perfect faithfulness, R replications side by side: the simultaneous
    bound holds at the arg-max; the same bound without the correction does not."""
    rng = np.random.default_rng(20261)
    n, m, R, theta = 150, 40, 1000, 0.9
    S = (rng.random((n, R * m), dtype=np.float32) < theta).astype(np.float64)
    chat = S.mean(0).reshape(R, m).argmax(1)
    rows = np.arange(R)
    miss = {}
    for name, kw in [("cp", {}), ("kl", {"method": "kl"})]:
        L = E.exact_union_lcb(S, ALPHA, family_size=m, **kw).reshape(R, m)
        miss[name] = float(np.mean(L[rows, chat] > theta))
        assert miss[name] <= ALPHA + mc_margin(ALPHA, R), (name, miss[name])
        assert float(np.mean((L > theta).any(1))) <= ALPHA + mc_margin(ALPHA, R)
    assert miss["kl"] <= miss["cp"]
    assert miss["cp"] > 0.005  # exact bounds are not vacuous: the budget is actually used
    unadjusted = E.exact_union_lcb(S, ALPHA, family_size=1).reshape(R, m)
    assert float(np.mean(unadjusted[rows, chat] > theta)) > 0.5


def test_simultaneous_bounds_cover_under_dependence_and_with_an_occam_prior():
    rng = np.random.default_rng(20262)
    n, m, R = 120, 30, 1000
    theta = np.linspace(0.80, 0.97, m)
    # Gaussian copula with a shared per-instance effect: correlation 0.5 between hypotheses
    shared = rng.standard_normal((n, R, 1), dtype=np.float32)
    own = rng.standard_normal((n, R, m), dtype=np.float32)
    z = math.sqrt(0.5) * (shared + own)
    S = (z > stats.norm.ppf(1 - theta)[None, None, :]).astype(np.float64).reshape(n, R * m)
    chat = S.mean(0).reshape(R, m).argmax(1)
    rows = np.arange(R)
    L = E.exact_union_lcb(S, ALPHA, family_size=m).reshape(R, m)
    U = E.exact_union_ucb(S, ALPHA, family_size=m).reshape(R, m)
    assert float(np.mean(L[rows, chat] > theta[chat])) <= ALPHA + mc_margin(ALPHA, R)
    assert float(np.mean((L > theta).any(1))) <= ALPHA + mc_margin(ALPHA, R)
    assert float(np.mean((U < theta).any(1))) <= ALPHA + mc_margin(ALPHA, R)
    unadjusted = E.exact_union_lcb(S, ALPHA, family_size=1).reshape(R, m)
    assert float(np.mean(unadjusted[rows, chat] > theta[chat])) > 0.08
    # Occam version: a size-stratified prior over subsets of 12 components; report the
    # hypothesis with the best certificate
    sizes = np.arange(1, m + 1) % 12 + 1
    lp = B.size_stratified_log_prior(sizes, 12)
    R2, any_miss, sel_miss = 300, 0, 0
    for r in range(R2):
        Lr = E.exact_union_lcb(S[:, r * m : (r + 1) * m], ALPHA, log_prior=lp)
        any_miss += bool((Lr > theta).any())
        j = int(np.argmax(Lr))
        sel_miss += bool(Lr[j] > theta[j])
    assert any_miss / R2 <= ALPHA + mc_margin(ALPHA, R2)
    assert sel_miss <= any_miss


# ---------------------------------------------------------------------------
# p-values for "faithfulness is at most tau"
# ---------------------------------------------------------------------------


def test_binomial_pvalue_closed_forms_and_exact_validity():
    assert E.binomial_pvalue(0, 10, 0.5) == 1.0
    assert E.binomial_pvalue(10, 10, 0.5) == pytest.approx(0.5**10, rel=1e-12)
    assert E.binomial_pvalue(9, 10, 0.5) == pytest.approx(11 / 1024, rel=1e-12)
    np.testing.assert_allclose(
        E.binomial_pvalue(np.array([0, 1, 20]), 20, 0.9), [1.0, 1.0, 0.9**20], rtol=1e-12
    )
    for n, tau in [(1, 0.5), (12, 0.3), (40, 0.9)]:
        xs = np.arange(n + 1)
        p = E.binomial_pvalue(xs, n, tau)
        assert np.all(np.diff(p) <= 0) and p[0] == 1.0 and p[-1] == pytest.approx(tau**n)
        for theta in (0.0, 0.5 * tau, 0.9 * tau, tau):  # the composite null theta <= tau
            pmf = stats.binom.pmf(xs, n, theta)
            for u in np.r_[p, 0.001, 0.01, 0.05, 0.1, 0.5]:
                assert pmf[p <= u].sum() <= u * (1 + 1e-9)
        # at the boundary of the null the p-value is exact: P(p <= p(x)) = p(x)
        pmf = stats.binom.pmf(xs, n, tau)
        for x in xs:
            assert pmf[p <= p[x]].sum() == pytest.approx(p[x], rel=1e-9)
        # duality with the Clopper--Pearson bound: reject at level delta iff L(x) >= tau
        for d in (0.05, 0.01):
            np.testing.assert_array_equal(p <= d, E.clopper_pearson_lcb(xs, n, d) >= tau)


def test_kl_pvalue_closed_forms_and_validity():
    assert E.kl_pvalue(1.0, 10, 0.7) == pytest.approx(0.7**10, rel=1e-12)
    assert E.kl_pvalue(0.7, 10, 0.7) == 1.0 and E.kl_pvalue(0.2, 10, 0.7) == 1.0
    assert E.kl_pvalue(0.75, 40, 0.5) == pytest.approx(
        math.exp(-40 * (0.75 * math.log(1.5) + 0.25 * math.log(0.5))), rel=1e-12
    )
    assert E.kl_pvalue(0.9, 0, 0.5) == 1.0  # no data, no evidence
    for n, tau in [(1, 0.5), (12, 0.3), (40, 0.9)]:
        xs = np.arange(n + 1)
        p = E.kl_pvalue(xs / n, n, tau)
        assert np.all(p >= E.binomial_pvalue(xs, n, tau) - 1e-15)  # never below the exact one
        for theta in (0.5 * tau, tau):
            pmf = stats.binom.pmf(xs, n, theta)
            for u in np.r_[p, 0.001, 0.01, 0.05, 0.1, 0.5]:
                assert pmf[p <= u].sum() <= u * (1 + 1e-9)
        for d in (0.05, 0.01):  # duality with the KL bound
            np.testing.assert_array_equal(p <= d, E.kl_lcb(xs / n, n, d) >= tau)
    # a mean outside [0, 1] used to give kl = inf and therefore a p-value of exactly 0
    for bad in (1.2, -0.1):
        with pytest.raises(ValueError):
            E.kl_pvalue(bad, 10, 0.5)
    assert E.kl_pvalue(float("nan"), 10, 0.5) == 1.0  # missing data never rejects


# ---------------------------------------------------------------------------
# templates as the unit of replication (Theorem C)
# ---------------------------------------------------------------------------


def _all_success(sizes):
    groups = np.repeat(np.arange(len(sizes)), sizes)
    return np.ones((groups.size, 1)), groups


def test_group_means_with_unequal_group_sizes():
    S = np.array([[1.0, 0.0], [0.0, 0.0], [1.0, 1.0], [1.0, 0.5], [0.0, 1.0], [1.0, 0.0]])
    groups = np.array(["b", "a", "b", "c", "b", "c"])
    M, counts, labels = E.group_means(S, groups)
    assert list(labels) == ["a", "b", "c"]
    np.testing.assert_array_equal(counts, [1, 3, 2])
    np.testing.assert_allclose(M, [[0.0, 0.0], [2 / 3, 2 / 3], [1.0, 0.25]])
    M1, _, _ = E.group_means(S[:, 0], groups)  # a single hypothesis as a vector
    assert M1.shape == (3, 1)
    with pytest.raises(ValueError):
        E.group_means(S, groups[:-1])


def test_template_bound_closed_forms():
    # all-success data: the KL bound equals the ceiling alpha^(1/G), whatever the group sizes
    for sizes in ([1, 1], [5, 5, 5], [1, 2, 3, 40, 7], list(range(1, 31))):
        S, groups = _all_success(sizes)
        G = len(sizes)
        L = E.template_lcb(S, groups, ALPHA)[0]
        assert L == pytest.approx(ALPHA ** (1 / G), rel=1e-12)
        assert L == pytest.approx(E.template_ceiling(G), rel=1e-12)
        # after a search over 840 hypotheses on the same templates
        assert E.template_lcb(S, groups, ALPHA, family_size=840)[0] == pytest.approx(
            E.template_ceiling(G, ALPHA, 840), rel=1e-12
        )
    # templates are weighted equally, not prompts: one big perfect template, two small bad ones
    groups = np.repeat([0, 1, 2], [98, 1, 1])
    S = (groups == 0).astype(float)[:, None]
    G, mbar = 3, 1 / 3
    ld = math.log(ALPHA)
    assert S.mean() == 0.98
    assert E.template_lcb(S, groups, ALPHA)[0] == float(E.kl_lcb(mbar, G, log_delta=ld))
    assert E.template_lcb(S, groups, ALPHA, method="hoeffding")[0] == pytest.approx(
        mbar - math.sqrt(-ld / (2 * G)), rel=1e-12
    )
    var = np.var([1.0, 0.0, 0.0], ddof=1)
    Lb = math.log(2) - ld
    eb = mbar - math.sqrt(2 * var * Lb / G) - 7 * Lb / (3 * (G - 1))
    assert E.template_lcb(S, groups, ALPHA, method="bernstein")[0] == pytest.approx(eb, rel=1e-12)
    # "best": the larger of KL and empirical Bernstein, each at alpha / 2
    half_kl = E.template_lcb(S, groups, ALPHA / 2)[0]
    half_eb = E.template_lcb(S, groups, ALPHA / 2, method="bernstein")[0]
    assert E.template_lcb(S, groups, ALPHA, method="best")[0] == pytest.approx(
        max(half_kl, half_eb), rel=1e-12
    )
    # degenerate variance: every template mean equal
    S2, groups2 = np.full((40, 1), 0.5), np.repeat(np.arange(8), 5)
    L8 = math.log(2 / ALPHA)
    assert E.template_lcb(S2, groups2, ALPHA, method="bernstein")[0] == pytest.approx(
        0.5 - 7 * L8 / (3 * 7), rel=1e-12
    )
    # simultaneous over the columns, like exact_union_lcb
    S3 = np.column_stack([np.ones(40), np.ones(40)])
    np.testing.assert_allclose(
        E.template_lcb(S3, groups2, ALPHA), (ALPHA / 2) ** (1 / 8), rtol=1e-12
    )


def test_template_ceiling_binds_every_method():
    """Theorem C.2: on all-success data no valid procedure may report more than alpha^(1/G).
    The KL bound attains the ceiling; Hoeffding, Bernstein and "best" stay below it."""
    rng = np.random.default_rng(10)
    for G in list(range(2, 40)) + [60, 150, 400]:
        S, groups = _all_success(rng.integers(1, 6, size=G))
        ceiling = E.template_ceiling(G, ALPHA)
        assert ceiling == pytest.approx(ALPHA ** (1 / G), rel=1e-14)
        for method in ("kl", "hoeffding", "bernstein", "best"):
            assert E.template_lcb(S, groups, ALPHA, method=method)[0] <= ceiling * (1 + 1e-12)
        assert E.template_lcb(S, groups, ALPHA)[0] == pytest.approx(ceiling, rel=1e-12)
    # templates_needed inverts the ceiling
    for tau in np.linspace(0.05, 0.995, 64):
        for alpha in (0.2, 0.05, 0.001):
            for fam in (1, 7, 840):
                G = E.templates_needed(float(tau), alpha, fam)
                assert G >= 1 and E.template_ceiling(G, alpha, fam) >= tau - 1e-12
                assert G == 1 or E.template_ceiling(G - 1, alpha, fam) < tau
    assert E.templates_needed(0.5, 0.25) == 2  # exactly on the boundary: 0.25^(1/2) = 0.5
    for bad_tau in (0.0, 1.0):
        with pytest.raises(ValueError):
            E.templates_needed(bad_tau)
    with pytest.raises(ValueError):
        E.template_ceiling(0)
    assert E.template_ceiling(1) == pytest.approx(ALPHA, rel=1e-12)


def test_template_functions_edge_cases():
    ones, one_group = np.ones((10, 2)), np.zeros(10)
    # a single template: the lower bound refuses, the p-value is still valid (tau^1)
    for method in ("kl", "hoeffding", "bernstein", "best"):
        with pytest.raises(ValueError):
            E.template_lcb(ones, one_group, ALPHA, method=method)
    np.testing.assert_allclose(E.template_pvalue(ones, one_group, 0.5), [0.5, 0.5])
    # two templates is the minimum
    two = np.repeat([0, 1], 5)
    assert E.template_lcb(ones, two, ALPHA, family_size=1)[0] == pytest.approx(math.sqrt(ALPHA))
    np.testing.assert_allclose(E.template_pvalue(ones, two, 0.5), [0.25, 0.25])
    # p-value closed forms: perfect templates give tau^G; nothing above tau gives 1
    groups = np.repeat(np.arange(6), [1, 2, 3, 4, 5, 6])
    S = np.column_stack([np.ones(21), np.zeros(21), (groups < 3).astype(float)])
    p = E.template_pvalue(S, groups, 0.6)
    assert p[0] == pytest.approx(0.6**6, rel=1e-12) and p[1] == 1.0 and p[2] == 1.0
    assert E.template_pvalue(S, groups, 0.4)[2] == pytest.approx(
        math.exp(-6 * float(E.kl_bernoulli(0.5, 0.4))), rel=1e-12
    )
    # scores outside [0, 1] used to be clipped silently (bound) or to give p = 0 (p-value)
    one_bad_entry = np.r_[np.full(20, 0.5), 1.5][:, None]
    for bad in (np.full((21, 1), 1.5), np.full((21, 1), -0.5), one_bad_entry):
        with pytest.raises(ValueError):
            E.template_lcb(bad, groups, ALPHA)
        with pytest.raises(ValueError):
            E.template_pvalue(bad, groups, 0.5)
    with pytest.raises(ValueError):
        E.template_lcb(S, groups, ALPHA, method="wald")
    with pytest.raises(ValueError):
        E.template_lcb(S, groups[:-1], ALPHA)


def test_template_bound_under_the_adversarial_two_point_mixture_exactly():
    """A template is perfect with probability tau and hopeless otherwise, so theta_new = tau and
    the data are determined by the number of perfect templates, Binomial(G, tau).  The
    miscoverage is then an exact finite sum; for the KL bound its supremum over tau is alpha."""
    for G in (2, 5, 10, 30):
        k = 3
        groups = np.repeat(np.arange(G), k)
        S = np.zeros((G * k, G + 1))  # column b: exactly b perfect templates
        for b in range(G + 1):
            S[: k * b, b] = 1.0
        ceiling = E.template_ceiling(G, ALPHA)
        taus = np.r_[np.linspace(0.001, 0.999, 999), ceiling * (1 - 1e-9)]
        pmf = stats.binom.pmf(np.arange(G + 1)[None, :], G, taus[:, None])
        worst = {}
        for method in ("kl", "hoeffding", "bernstein", "best"):
            L = E.template_lcb(S, groups, ALPHA, family_size=1, method=method)
            assert L[-1] <= ceiling * (1 + 1e-12)
            worst[method] = float((pmf * (L[None, :] > taus[:, None])).sum(1).max())
            assert worst[method] <= ALPHA * (1 + 1e-7), (G, method)
        assert worst["kl"] >= ALPHA * (1 - 1e-6)  # the ceiling is attained: nothing to spare


def _two_stage(rng, sizes, R, draw_mu):
    """R independent replications (columns) of one hypothesis under two-stage sampling:
    template quality mu ~ draw_mu, then Bernoulli(mu) prompts within the template."""
    groups = np.repeat(np.arange(len(sizes)), sizes)
    mu = draw_mu(rng, (len(sizes), R))
    S = (rng.random((groups.size, R)) < mu[groups]).astype(np.float64)
    return S, groups


def test_template_bound_covers_under_two_stage_sampling():
    rng = np.random.default_rng(31415)
    sizes = np.array([3, 5, 8, 8, 10, 12, 15, 20, 20, 25, 30, 40])  # unequal group sizes
    R = 4000
    for a, b in [(2.0, 0.5), (0.5, 0.5)]:
        theta_new = a / (a + b)
        S, groups = _two_stage(rng, sizes, R, lambda g, shape: g.beta(a, b, size=shape))
        for method in ("kl", "hoeffding", "bernstein", "best"):
            L = E.template_lcb(S, groups, ALPHA, family_size=1, method=method)
            assert float(np.mean(L > theta_new)) <= ALPHA + mc_margin(ALPHA, R), method
        # treating the prompts as i.i.d. is what fails: same data, exact binomial bound
        prompt_level = E.exact_union_lcb(S, ALPHA, family_size=1)
        assert float(np.mean(prompt_level > theta_new)) > 0.15
        # the p-value for H0: theta_new <= tau at the boundary tau = theta_new
        p = E.template_pvalue(S, groups, theta_new)
        assert float(np.mean(p <= ALPHA)) <= ALPHA + mc_margin(ALPHA, R)


def test_template_bound_under_the_two_point_mixture_by_simulation():
    rng = np.random.default_rng(27182)
    G, k, R, tau = 10, 20, 4000, 0.74  # tau just below the ceiling 0.05^(1/10) = 0.7411
    ceiling = E.template_ceiling(G, ALPHA)
    assert tau < ceiling < tau + 0.002
    S, groups = _two_stage(
        rng, np.full(G, k), R, lambda g, shape: (g.random(shape) < tau).astype(float)
    )
    L = E.template_lcb(S, groups, ALPHA, family_size=1)
    miss = float(np.mean(L > tau))
    exact = tau**G  # the bound exceeds tau only when all ten templates are perfect
    assert L.max() == pytest.approx(ceiling, rel=1e-12)  # nothing above the ceiling is reported
    assert mc_close(miss, exact, R)
    assert miss <= ALPHA + mc_margin(ALPHA, R)
    # with prompts as the unit, 200 "independent" successes certify far too much
    prompt_level = E.exact_union_lcb(S, ALPHA, family_size=1)
    assert float(np.mean(prompt_level > tau)) > 0.4


def test_theorem_C3_search_on_the_same_templates():
    for m, G in [(840, 30), (20, 10), (2, 5)]:
        eps = 1 - (1 - 2 ** (-1 / m)) ** (1 / G)
        q = (1 - eps) ** G  # one hypothesis perfect on all G templates
        assert 1 - (1 - q) ** m == pytest.approx(0.5, rel=1e-12)
        assert eps >= 1 - (math.log(2) / m) ** (1 / G)
        union = E.template_ceiling(G, ALPHA, m)  # certified for a perfect hypothesis after search
        assert union <= 1 - eps  # valid in the hard instance ...
        assert union >= (1 - eps) * (ALPHA / math.log(2)) ** (1 / G) * (1 - 1e-12)  # ... and tight
    # direct simulation for m = 20, G = 10: each hypothesis fails a template completely with
    # probability eps, independently; report a hypothesis that is perfect on every template
    m, G, R = 20, 10, 4000
    eps = 1 - (1 - 2 ** (-1 / m)) ** (1 / G)
    rng = np.random.default_rng(1618)
    perfect_exists = ((rng.random((R, G, m)) >= eps).all(axis=1)).any(axis=1)
    assert mc_close(float(perfect_exists.mean()), 0.5, R)
    groups = np.repeat(np.arange(G), 2)
    S = np.ones((2 * G, m))
    S[:2, 1:] = 0.0  # hypothesis 0 is perfect, the others fail the first template
    searched = E.template_lcb(S, groups, ALPHA)[0]  # corrected for the m hypotheses
    unadjusted = E.template_lcb(S, groups, ALPHA, family_size=1)[0]
    assert searched <= 1 - eps < unadjusted  # so the unadjusted bound is wrong half of the time


def test_icc_and_design_helpers():
    g = np.array([0, 0, 1, 1, 2, 2])
    # balanced: MSB = 1/2, MSW = 1/6, k0 = 2  ->  (1/2 - 1/6) / (1/2 + 1/6) = 1/2
    assert E.icc_oneway(np.array([1.0, 1.0, 0.0, 0.0, 1.0, 0.0]), g)[0] == pytest.approx(0.5)
    # unequal group sizes (1 and 3): k0 = (4 - 10/4) / 1 = 1.5
    uneq = np.array([0, 1, 1, 1])
    assert E.icc_oneway(np.array([1.0, 0.0, 0.0, 1.0]), uneq)[0] == pytest.approx(0.0, abs=1e-12)
    y = np.array([1.0, 0.0, 0.5, 1.0])  # MSB = 3/16, MSW = 1/4: negative estimate, clipped
    assert E.icc_oneway(y, uneq)[0] == 0.0
    y = np.array([1.0, 0.2, 0.0, 0.1])  # MSB = 0.6075, MSW = 0.01
    assert E.icc_oneway(y, uneq)[0] == pytest.approx((0.6075 - 0.01) / (0.6075 + 0.5 * 0.01))
    # no within-template variance at all -> 1; no variance at all -> 0; several columns at once
    S = np.column_stack([np.repeat([1.0, 0.0, 0.5], 2), np.ones(6), [1.0, 0.0, 1.0, 0.0, 1.0, 0.0]])
    np.testing.assert_allclose(E.icc_oneway(S, g), [1.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        E.icc_oneway(np.ones((10, 1)), np.zeros(10))  # a single template
    with pytest.raises(ValueError):
        E.icc_oneway(np.ones((5, 1)), np.arange(5))  # no replication within templates
    assert E.design_effect(10, 0.2) == pytest.approx(2.8)
    assert E.design_effect(1, 0.9) == 1.0
    # Theorem C.4: k* = sqrt((c_T / c_P) (1 - rho) / rho) minimises the variance for a fixed budget
    assert E.optimal_fills(4.0, 1.0, 0.2) == pytest.approx(4.0)
    c_t, c_p, rho, budget = 30.0, 2.0, 0.15, 10_000.0
    ks = np.linspace(1.0, 60.0, 5901)
    variance = (rho + (1 - rho) / ks) / (budget / (c_t + ks * c_p))  # s_B^2 / G + s_W^2 / (G k)
    assert ks[np.argmin(variance)] == pytest.approx(E.optimal_fills(c_t, c_p, rho), abs=0.02)
    for bad in (0.0, 1.0):
        with pytest.raises(ValueError):
            E.optimal_fills(1.0, 1.0, bad)
