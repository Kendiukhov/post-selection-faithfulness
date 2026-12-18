"""Tests for :mod:`psf.sizing` (Theorem E of ``notes/theory_v2.md``).

* closed forms for the p-values of ``H0: theta <= tau`` and for fixed-sequence
  testing; the ordering convention (first column = candidate expected to be
  most faithful; the walk stops at the first candidate that is not certified);
* the composite null: the level is checked by exact enumeration for values of
  ``theta`` inside the null and on its boundary;
* Monte Carlo (fixed seeds): the certified rule reports a candidate with
  ``theta <= tau`` with probability at most ``alpha`` -- for i.i.d. prompts
  and, with ``groups``, for new templates -- while the naive rule and the
  prompt-level rule on templated data fail far more often.  A frequency whose
  true value is at most ``p`` may exceed ``p`` by three binomial standard
  errors; where the true value is known exactly it must be within four.
"""

from __future__ import annotations

import math
import os
import sys

import numpy as np
import pytest
from scipy import stats

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from psf import exact as E  # noqa: E402
from psf import sizing as Sel  # noqa: E402

ALPHA = 0.05


def mc_margin(p: float, R: int) -> float:
    """Three standard errors of a frequency over ``R`` replications with true value ``p``."""
    return 3.0 * math.sqrt(p * (1.0 - p) / R)


def mc_close(freq: float, exact: float, R: int) -> bool:
    """Is a Monte-Carlo frequency within four standard errors of its exactly known value?"""
    return abs(freq - exact) <= 4.0 * math.sqrt(exact * (1.0 - exact) / R)


def successes(n: int, counts) -> np.ndarray:
    """Binary score matrix with ``counts[k]`` successes (listed first) in column ``k``."""
    return (np.arange(n)[:, None] < np.asarray(counts)[None, :]).astype(float)


def violated(selected, theta, tau) -> bool:
    """The event Theorem E controls: a candidate is reported and its theta is at most tau."""
    return selected is not None and theta[selected] <= tau


# ---------------------------------------------------------------------------
# fixed-sequence testing
# ---------------------------------------------------------------------------


def test_fixed_sequence():
    assert Sel.fixed_sequence([0.01, 0.02, 0.2, 0.001]) == 2  # stops at the first failure ...
    assert Sel.fixed_sequence([0.2, 0.001, 0.001]) == 0  # ... even if it is the very first
    assert Sel.fixed_sequence([0.01, 0.02, 0.03]) == 3
    assert Sel.fixed_sequence([]) == 0
    # p <= alpha rejects, p just above does not
    assert Sel.fixed_sequence([0.05]) == 1 and Sel.fixed_sequence([0.05 + 1e-12]) == 0
    assert Sel.fixed_sequence([0.03, 0.04], alpha=0.035) == 1
    assert Sel.fixed_sequence([0.03, 0.04], alpha=0.01) == 0
    # a missing p-value is not a rejection
    assert Sel.fixed_sequence([0.01, np.nan, 0.01]) == 1
    assert Sel.fixed_sequence([np.nan]) == 0
    out = Sel.fixed_sequence(np.array([0.0, 0.0, 1.0]))
    assert out == 2 and isinstance(out, int)


# ---------------------------------------------------------------------------
# p-values for H0: theta <= tau
# ---------------------------------------------------------------------------


def test_faithfulness_pvalues_closed_forms():
    n, tau = 20, 0.7
    S = successes(n, [20, 0, 19, 14])
    p = Sel.faithfulness_pvalues(S, tau)
    # exact binomial tails P(Binomial(20, 0.7) >= x)
    assert p[0] == pytest.approx(0.7**20, rel=1e-12)
    assert p[1] == 1.0
    assert p[2] == pytest.approx(0.7**20 + 20 * 0.7**19 * 0.3, rel=1e-12)
    assert p[3] == pytest.approx(stats.binom.sf(13, 20, 0.7), rel=1e-12)
    assert p[3] > 0.5  # a sample mean exactly at tau is no evidence that theta > tau
    np.testing.assert_array_equal(p, E.binomial_pvalue(S.sum(0), n, tau))
    # a single hypothesis may be passed as a vector
    assert Sel.faithfulness_pvalues(S[:, 0], tau).shape == (1,)
    assert Sel.faithfulness_pvalues(S[:, 0], tau)[0] == p[0]
    # n = 1: one success gives p = tau, one failure p = 1
    np.testing.assert_allclose(Sel.faithfulness_pvalues(np.array([[1.0, 0.0]]), tau), [tau, 1.0])
    # scores that are not binary: Chernoff--Hoeffding, never the binomial tail
    T = S.copy()
    T[0, 3] = 0.5
    pk = Sel.faithfulness_pvalues(T, tau)
    np.testing.assert_array_equal(pk, E.kl_pvalue(T.mean(0), n, tau))
    assert pk[0] == pytest.approx(0.7**20, rel=1e-12)  # the two coincide for a perfect column
    assert pk[2] > p[2]  # and KL is more conservative elsewhere
    half = np.full((50, 1), 0.9)
    assert Sel.faithfulness_pvalues(half, 0.6)[0] == pytest.approx(
        math.exp(-50 * float(E.kl_bernoulli(0.9, 0.6))), rel=1e-12
    )


def test_faithfulness_pvalues_with_templates():
    groups = np.repeat(np.arange(6), [1, 2, 3, 4, 5, 6])  # unequal group sizes
    perfect_first_three = (groups < 3).astype(float)
    S = np.column_stack([np.ones(21), np.zeros(21), perfect_first_three])
    p = Sel.faithfulness_pvalues(S, 0.4, groups=groups)
    # the unit is the template: G = 6 template means, however many prompts each has
    assert p[0] == pytest.approx(0.4**6, rel=1e-12)
    assert p[1] == 1.0
    assert p[2] == pytest.approx(math.exp(-6 * float(E.kl_bernoulli(0.5, 0.4))), rel=1e-12)
    np.testing.assert_array_equal(p, E.template_pvalue(S, groups, 0.4))
    # read as 21 i.i.d. prompts, the perfect column looks far more convincing than it is
    assert Sel.faithfulness_pvalues(S, 0.4)[0] == pytest.approx(0.4**21, rel=1e-12)
    # a single template still gives a valid (and nearly useless) p-value: tau^1
    one_template = Sel.faithfulness_pvalues(np.ones((9, 2)), 0.4, groups=np.zeros(9))
    np.testing.assert_allclose(one_template, 0.4, rtol=1e-12)


def test_faithfulness_pvalues_argument_checks():
    S = successes(10, [10, 5])
    for bad_tau in (0.0, 1.0, -0.1, 1.5):
        with pytest.raises(ValueError):
            Sel.faithfulness_pvalues(S, bad_tau)
    # scores outside [0, 1]: a column of 1.5 used to get p = 0 and be "certified"
    groups = np.repeat(np.arange(5), 2)
    for bad in (np.full((10, 2), 1.5), np.full((10, 2), -0.5), S + 0.25):
        with pytest.raises(ValueError):
            Sel.faithfulness_pvalues(bad, 0.7)
        with pytest.raises(ValueError):
            Sel.faithfulness_pvalues(bad, 0.7, groups=groups)
        with pytest.raises(ValueError):
            Sel.select_certified(bad, 0.7)
    with pytest.raises(ValueError):
        Sel.faithfulness_pvalues(S, 0.7, groups=groups[:-1])


def test_composite_null_level_by_enumeration():
    """H0: theta <= tau is composite.  For every theta in it -- deep inside and on the boundary
    -- the probability that the test rejects is at most alpha; it is largest at theta = tau."""
    for n, tau in [(30, 0.9), (17, 0.5), (200, 0.95)]:
        xs = np.arange(n + 1)
        p = Sel.faithfulness_pvalues(successes(n, xs), tau)  # one column per possible outcome
        np.testing.assert_allclose(p, stats.binom.sf(xs - 1, n, tau), rtol=1e-12)
        for alpha in (0.2, 0.05, 0.01):
            reject = p <= alpha
            power = [stats.binom.pmf(xs, n, th)[reject].sum() for th in (0.5 * tau, 0.9 * tau, tau)]
            assert power[0] <= power[1] <= power[2] <= alpha
            # rejection is possible at all iff even a perfect sample is convincing: tau^n <= alpha
            assert reject.any() == (tau**n <= alpha)
            if reject.any():
                assert np.all(np.diff(reject.astype(int)) >= 0)  # a one-sided region x >= x_crit
                above = stats.binom.pmf(xs, n, tau + 0.6 * (1 - tau))[reject].sum()
                assert above > power[2] > 0  # power grows on the alternative
            # rejecting means the exact lower confidence bound has reached tau
            np.testing.assert_array_equal(reject, E.clopper_pearson_lcb(xs, n, alpha) >= tau)


# ---------------------------------------------------------------------------
# the certified rule, the naive rule and their ordering convention
# ---------------------------------------------------------------------------


def test_select_certified_ordering_convention():
    n, tau = 40, 0.8
    # candidates in the prescribed order: 40/40, 39/40, 30/40, 40/40 successes
    S = successes(n, [40, 39, 30, 40])
    out = Sel.select_certified(S, tau, ALPHA)
    p = out["pvalues"]
    assert p[0] == pytest.approx(0.8**40, rel=1e-12)
    assert p[1] == pytest.approx(8.8 * 0.8**39, rel=1e-12)  # 0.8^40 + 40 * 0.8^39 * 0.2
    assert p[0] < p[1] < ALPHA < p[2] and p[3] == p[0]
    # the walk stops at the third candidate: the second is reported, the (perfect) fourth is
    # never reached
    assert out["n_certified"] == 2 and out["selected"] == 1
    assert out["tau"] == tau and out["alpha"] == ALPHA
    # the naive rule reports the last column whose sample mean reaches tau
    assert Sel.select_naive(S, tau) == 3
    # the order is part of the procedure: moving the perfect column forward changes the answer
    assert Sel.select_certified(S[:, [3, 0, 1, 2]], tau, ALPHA)["selected"] == 2
    assert Sel.select_certified(S[:, [2, 0, 1, 3]], tau, ALPHA)["selected"] is None
    assert Sel.select_certified(S[:, [2, 0, 1, 3]], tau, ALPHA)["n_certified"] == 0
    # every candidate certified: the last (smallest) one is reported
    assert Sel.select_certified(S[:, [0, 3, 1]], tau, ALPHA)["selected"] == 2
    # a stricter level certifies fewer candidates
    assert Sel.select_certified(S, tau, alpha=1e-3)["selected"] == 0
    assert Sel.select_certified(S, tau, alpha=1e-5)["selected"] is None


def test_select_naive():
    n = 20
    S = successes(n, [20, 14, 13, 16, 3])
    # ">= tau" on the sample mean; 14/20 is exactly 0.7
    assert Sel.select_naive(S, 0.7) == 3
    assert Sel.select_naive(S[:, :3], 0.7) == 1
    assert Sel.select_naive(S[:, :3], 0.7 + 1e-9) == 0
    assert Sel.select_naive(S[:, 1:3], 0.75) is None
    assert Sel.select_naive(S * 0.5, 0.5) == 0  # non-binary scores are just averaged
    # the certified rule does not report a candidate whose sample mean merely equals tau
    assert Sel.select_certified(S[:, [0, 1]], 0.7, ALPHA)["selected"] == 0


def test_selection_edge_cases():
    # K = 1, perfect on n instances: certified iff tau^n <= alpha
    assert Sel.select_certified(np.ones((10, 1)), 0.7, ALPHA)["selected"] == 0  # 0.7^10 = 0.028
    assert Sel.select_certified(np.ones((8, 1)), 0.7, ALPHA)["selected"] is None  # 0.7^8 = 0.058
    assert Sel.select_certified(np.ones(10), 0.7, ALPHA)["selected"] == 0  # as a vector
    # n = 1: a single success certifies theta > tau only for tau <= alpha, in agreement with
    # the Clopper--Pearson bound L(1, 1; alpha) = alpha
    assert Sel.select_certified(np.ones((1, 1)), 0.04, ALPHA)["selected"] == 0
    assert Sel.select_certified(np.ones((1, 1)), 0.06, ALPHA)["selected"] is None
    # x = 0 can never be certified, x = n is the best case
    assert Sel.select_certified(np.zeros((500, 2)), 0.01, ALPHA)["selected"] is None
    # all-equal columns: all certified or none
    same = np.repeat(successes(50, [47]), 4, axis=1)
    assert Sel.select_certified(same, 0.8, ALPHA)["selected"] == 3
    assert Sel.select_certified(same, 0.9, ALPHA)["selected"] is None
    assert Sel.select_naive(same, 0.9) == 3
    # non-binary scores: Chernoff--Hoeffding p-values, same walk
    S = np.column_stack([np.full(60, 0.95), np.full(60, 0.9), np.full(60, 0.5)])
    out = Sel.select_certified(S, 0.7, ALPHA)
    np.testing.assert_array_equal(out["pvalues"], E.kl_pvalue(S.mean(0), 60, 0.7))
    assert out["selected"] == 1


def test_certified_frontier():
    rng = np.random.default_rng(0)
    theta = np.array([0.99, 0.95, 0.9, 0.7])
    S = (rng.random((300, 1)) < theta).astype(float)  # nested candidates
    L = Sel.certified_frontier(S, ALPHA)
    np.testing.assert_array_equal(L, E.exact_union_lcb(S, ALPHA))  # Bonferroni over the columns
    np.testing.assert_array_equal(
        Sel.certified_frontier(S, ALPHA, method="kl"), E.exact_union_lcb(S, ALPHA, method="kl")
    )
    assert Sel.certified_frontier(np.ones((50, 4)), ALPHA)[0] == pytest.approx(
        (ALPHA / 4) ** (1 / 50), rel=1e-12
    )
    with pytest.raises(ValueError):
        Sel.certified_frontier(S * 0.5, ALPHA, method="cp")
    # with template labels: the KL bound on template means, whatever `method` says
    groups = np.repeat(np.arange(10), 30)
    Lg = Sel.certified_frontier(S, ALPHA, groups=groups)
    np.testing.assert_array_equal(Lg, E.template_lcb(S, groups, ALPHA, method="kl"))
    np.testing.assert_array_equal(Lg, Sel.certified_frontier(S, ALPHA, groups=groups, method="cp"))
    assert np.all(Lg <= E.template_ceiling(10, ALPHA, family_size=4) * (1 + 1e-12))
    assert np.all(Lg < L)  # ten templates certify less than three hundred i.i.d. prompts
    with pytest.raises(ValueError):
        Sel.certified_frontier(S, ALPHA, groups=np.zeros(300))  # a single template


# ---------------------------------------------------------------------------
# Monte Carlo: Theorem E and its failure modes
# ---------------------------------------------------------------------------


def test_certified_rule_at_the_boundary_of_the_null():
    """The first candidate has theta exactly tau, so a violation is a rejection of a true
    boundary null: its probability is the attained size of the exact binomial test."""
    n, tau, R = 400, 0.95, 4000
    theta = np.array([tau, 0.90, 0.99])
    x_crit = int(np.flatnonzero(stats.binom.sf(np.arange(n + 1) - 1, n, tau) <= ALPHA)[0])
    exact = float(stats.binom.sf(x_crit - 1, n, tau))
    assert 0.5 * ALPHA < exact <= ALPHA
    rng = np.random.default_rng(5150)
    viol = 0
    for _ in range(R):
        S = (rng.random((n, 3)) < theta).astype(float)
        viol += violated(Sel.select_certified(S, tau, ALPHA)["selected"], theta, tau)
    assert viol / R <= ALPHA + mc_margin(ALPHA, R)
    assert mc_close(viol / R, exact, R)


def test_certified_rule_controls_violations_where_the_naive_rule_does_not():
    """Nested candidates (the larger circuit succeeds wherever the smaller one does), three of
    them just below the target.  No monotonicity is used and no correction for the number of
    candidates is paid."""
    n, tau, R = 400, 0.95, 4000
    theta = np.array([0.995, 0.97, 0.949, 0.948, 0.947, 0.90])
    rng = np.random.default_rng(5151)
    viol_certified = viol_naive = reported = 0
    for _ in range(R):
        S = (rng.random((n, 1)) < theta).astype(float)
        k = Sel.select_certified(S, tau, ALPHA)["selected"]
        reported += k is not None
        viol_certified += violated(k, theta, tau)
        viol_naive += violated(Sel.select_naive(S, tau), theta, tau)
    assert viol_certified / R <= ALPHA + mc_margin(ALPHA, R)
    assert viol_naive / R > 0.3  # close to one half: the selected circuit sits on the boundary
    assert reported / R > 0.9  # the guarantee is not bought by refusing to answer


def test_certified_rule_does_not_skip_a_failed_candidate():
    """The order is fixed in advance.  A good candidate that comes after one below the target
    is reached only if that one is (wrongly) certified, i.e. with probability at most alpha."""
    n, tau, R = 300, 0.9, 2000
    theta = np.array([0.99, 0.89, 0.99, 0.99])  # not monotone
    rng = np.random.default_rng(5152)
    past = viol = 0
    for _ in range(R):
        S = (rng.random((n, 4)) < theta).astype(float)
        k = Sel.select_certified(S, tau, ALPHA)["selected"]
        past += k is not None and k >= 1
        viol += violated(k, theta, tau)
        assert Sel.select_naive(S, tau) is not None
    assert past / R <= ALPHA + mc_margin(ALPHA, R)
    assert viol <= past


def test_template_level_selection_under_the_two_point_mixture():
    """A template is perfect with probability tau and hopeless otherwise, so theta_new = tau: a
    true boundary null.  With template labels the certified rule reports the candidate only
    when all G templates are perfect (probability tau^G <= alpha); reading the prompts as
    i.i.d., or using the naive rule, reports it about half of the time."""
    G, k, R, tau = 10, 20, 4000, 0.74
    assert tau**G <= ALPHA < tau ** (G - 1)
    groups = np.repeat(np.arange(G), k)
    rng = np.random.default_rng(5153)
    perfect = rng.random((G, R)) < tau
    S = np.repeat(perfect, k, axis=0).astype(float)  # R replications as columns
    p_templates = Sel.faithfulness_pvalues(S, tau, groups=groups)
    p_prompts = Sel.faithfulness_pvalues(S, tau)
    viol_templates = float(np.mean(p_templates <= ALPHA))
    assert viol_templates <= ALPHA + mc_margin(ALPHA, R)
    assert mc_close(viol_templates, tau**G, R)
    np.testing.assert_array_equal(p_templates <= ALPHA, perfect.all(axis=0))
    assert float(np.mean(p_prompts <= ALPHA)) > 0.4
    assert float(np.mean(S.mean(0) >= tau)) > 0.4  # the naive rule
    # the same thing through the selection functions, one replication at a time
    for r in range(200):
        col = S[:, [r]]
        with_groups = Sel.select_certified(col, tau, ALPHA, groups=groups)["selected"]
        assert (with_groups == 0) == bool(p_templates[r] <= ALPHA)
        without_groups = Sel.select_certified(col, tau, ALPHA)["selected"]
        assert (without_groups == 0) == bool(p_prompts[r] <= ALPHA)
        assert (Sel.select_naive(col, tau) == 0) == bool(col.mean() >= tau)


def test_certified_frontier_covers_every_candidate_at_once():
    n, R = 200, 600
    theta = np.array([0.99, 0.97, 0.95, 0.9, 0.8, 0.6])
    rng = np.random.default_rng(5154)
    miss = miss_unadjusted = 0
    for _ in range(R):
        S = (rng.random((n, 1)) < theta).astype(float)
        miss += bool(np.any(Sel.certified_frontier(S, ALPHA) > theta))
        miss_unadjusted += bool(np.any(E.exact_union_lcb(S, ALPHA, family_size=1) > theta))
    assert miss / R <= ALPHA + mc_margin(ALPHA, R)
    assert miss_unadjusted >= miss
