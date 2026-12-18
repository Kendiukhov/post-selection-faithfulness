"""Tests for the template-level tools and for the core threshold.

* ``psf.identify.template_paired_pvalues``: closed form for constant
  differences; validity when two circuits are tied over new templates although
  each wins whole templates (the design in which prompt-level tests fail);
* ``psf.identify.certified_components``: with exactly tied best circuits that
  each lack one component, the per-maximiser threshold certifies false
  components far more often than ``alpha`` and the core threshold does not;
* ``psf.exact.product_lcb`` and ``psf.exact.betting_lcb``: values on all-ones
  data, the comparison with the Chernoff--Hoeffding bound, and coverage;
* ``psf.exact.template_ceiling_icc``: its two end points and monotonicity;
* ``psf.sizing``: the monotonised index and the rank rule.

Monte-Carlo frequencies whose true value is at most ``p`` may exceed ``p`` by
three binomial standard errors.
"""

from __future__ import annotations

import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from psf import exact as E  # noqa: E402
from psf import identify as I  # noqa: E402
from psf import sizing as Z  # noqa: E402

ALPHA = 0.05


def mc_margin(p: float, R: int) -> float:
    return 3.0 * math.sqrt(p * (1.0 - p) / R)


# ---------------------------------------------------------------------------
# template-level paired p-values
# ---------------------------------------------------------------------------


def test_template_paired_pvalue_closed_form():
    # column 1 beats column 0 by exactly c on every template: D_g = c
    G, k, c = 12, 10, 0.3
    S = np.zeros((G * k, 2))
    S[:, 0] = np.tile(np.r_[np.ones(5), np.zeros(5)], G)  # template mean 0.5
    S[:, 1] = np.tile(np.r_[np.ones(8), np.zeros(2)], G)  # template mean 0.8
    groups = np.repeat(np.arange(G), k)
    P = I.template_paired_pvalues(S, groups)
    lam = np.array([0.125, 0.25, 0.5, 1.0])
    e = np.mean((1.0 + lam * c) ** G)
    assert P[0, 1] == pytest.approx(1.0 / e, rel=1e-10)
    assert P[1, 0] == 1.0 and P[0, 0] == 1.0 and P[1, 1] == 1.0
    # the labels of the templates do not matter, only the grouping
    P2 = I.template_paired_pvalues(S, np.repeat(np.arange(G)[::-1] * 7 + 3, k))
    np.testing.assert_allclose(P, P2)
    with pytest.raises(ValueError):
        I.template_paired_pvalues(S, groups[:-1])
    with pytest.raises(ValueError):
        I.template_paired_pvalues(S, groups, fractions=(0.0, 0.5))


def test_template_level_test_is_valid_where_the_prompt_level_test_is_not():
    # On each template one of two circuits succeeds on every prompt and the other fails on
    # every prompt, each with probability 1/2: the two are tied over new templates.
    rng = np.random.default_rng(0)
    G, k, R = 15, 20, 1500
    groups = np.repeat(np.arange(G), k)
    rej_prompt = rej_template = 0
    for _ in range(R):
        win = rng.random(G) < 0.5
        S = np.column_stack([np.repeat(win, k), np.repeat(~win, k)]).astype(float)
        rej_prompt += I.mcnemar_pvalues(S)[0, 1] <= ALPHA
        rej_template += I.template_paired_pvalues(S, groups)[0, 1] <= ALPHA
    # exact value for the prompt-level test: P(Bin(15, 1/2) >= 12) = 0.0176 would need 12 wins
    # of 15 templates at k = 20 the test already rejects with 9 wins: 0.304
    assert rej_prompt / R > 0.2
    assert rej_template / R <= ALPHA + mc_margin(ALPHA, R)


def test_confidence_set_with_groups_keeps_a_template_level_best():
    rng = np.random.default_rng(1)
    G, k, m, R = 40, 6, 5, 300
    groups = np.repeat(np.arange(G), k)
    miss = 0
    for _ in range(R):
        # template effects shared by all circuits, plus independent noise: all tied
        mu = rng.beta(8, 2, size=(G, 1)) * np.ones((1, m))
        S = (rng.random((G * k, m)) < np.repeat(mu, k, axis=0)).astype(float)
        keep = I.best_confidence_set(S, ALPHA, groups=groups)
        miss += not keep[0]
    assert miss / R <= ALPHA + mc_margin(ALPHA, R)


# ---------------------------------------------------------------------------
# the core threshold
# ---------------------------------------------------------------------------


def test_core_threshold_controls_false_components_under_exact_ties():
    # N circuits, circuit j lacks component j; all equally faithful.  No component is in
    # every best circuit, so every certified component is false.
    rng = np.random.default_rng(2)
    N, n, R = 12, 400, 600
    member = ~np.eye(N, dtype=bool)
    false = {"each": 0, "core": 0, "all": 0}
    for _ in range(R):
        S = (rng.random((n, N)) < 0.5).astype(float)
        for cover in false:
            out = I.certified_components(S, member, ALPHA, cover=cover)
            false[cover] += bool(out["core"].any())
    assert false["each"] / R > 0.12  # the per-maximiser threshold fails here (about 0.2)
    assert false["core"] / R <= ALPHA + mc_margin(ALPHA, R)
    assert false["all"] / R <= ALPHA + mc_margin(ALPHA, R)
    out = I.certified_components(S, member, ALPHA)
    assert out["cover"] == "core" and out["threshold"] == pytest.approx(ALPHA / (N * (N - 1)))
    # components shared by all hypotheses, or by none, need no witness and are not counted
    member2 = np.column_stack([member, np.ones(N, dtype=bool), np.zeros(N, dtype=bool)])
    assert I.certified_components(S, member2, ALPHA)["threshold"] == pytest.approx(ALPHA / (N * (N - 1)))
    with pytest.raises(ValueError):
        I.certified_components(S, member, ALPHA, cover="some")


# ---------------------------------------------------------------------------
# product and betting bounds
# ---------------------------------------------------------------------------


def test_product_bound_values_and_domination():
    ld = math.log(ALPHA)
    for G in (5, 15, 59):
        cap = ALPHA ** (1.0 / G)
        got = E.product_lcb(np.ones((G, 1)), ld)[0]
        assert cap - cap / 2000 - 1e-12 <= got <= cap  # one grid step below the ceiling
    # fifteen template means of 0.9: 0.715 against 0.622 for the Chernoff-Hoeffding bound
    got = E.product_lcb(np.full((15, 1), 0.9), ld)[0]
    assert got == pytest.approx(0.7145, abs=2e-3)
    assert float(E.kl_lcb(0.9, 15, ALPHA)) == pytest.approx(0.6218, abs=1e-3)
    rng = np.random.default_rng(3)
    for G in (8, 30):
        M = rng.beta(6, 1, size=(G, 200))
        Lp, Lk = E.product_lcb(M, ld), E.kl_lcb(M.mean(0), G, ALPHA)
        assert np.all(Lp >= Lk - ALPHA ** (1.0 / G) / 2000 - 1e-9)
    assert E.product_lcb(np.zeros((10, 1)), ld)[0] == 0.0
    with pytest.raises(ValueError):
        E.product_lcb(np.full((5, 1), 1.2), ld)
    with pytest.raises(ValueError):
        E.product_lcb(np.ones((5, 1)), 0.0)


def test_product_and_betting_bounds_cover():
    rng = np.random.default_rng(4)
    ld = math.log(ALPHA)
    R = 3000
    for (G, k, theta, rho) in ((15, 8, 0.9, 1.0), (30, 4, 0.8, 0.3), (10, 1, 0.5, 0.0)):
        if rho >= 1:
            mu = (rng.random((G, R)) < theta).astype(float)
        elif rho <= 0:
            mu = np.full((G, R), theta)
        else:
            s = 1.0 / rho - 1.0
            mu = rng.beta(theta * s, (1 - theta) * s, size=(G, R))
        M = rng.binomial(k, mu) / k
        for bound in (E.product_lcb, E.betting_lcb):
            miss = np.mean(bound(M, ld) > theta)
            assert miss <= ALPHA + mc_margin(ALPHA, R), (bound.__name__, G, k, theta, rho, miss)


def test_betting_bound_values():
    ld = math.log(ALPHA)
    G = 20
    # all-ones data: K(t) = mean_u (1 + u (1 - t) / t)^G = 1 / alpha at the returned value
    got = E.betting_lcb(np.ones((G, 1)), ld)[0]
    us = np.array([0.125, 0.25, 0.5, 1.0])
    assert np.mean((1 + us * (1 - got) / got) ** G) == pytest.approx(1 / ALPHA, rel=1e-6)
    assert got < ALPHA ** (1 / G)  # below the ceiling: the mixture spreads its stake
    assert E.betting_lcb(np.zeros((G, 1)), ld)[0] == 0.0
    # small-variance observations near one half: far tighter than the Chernoff-Hoeffding bound
    y = np.full((150, 1), 0.53)
    assert E.betting_lcb(y, ld)[0] > 0.515 > float(E.kl_lcb(0.53, 150, ALPHA))
    with pytest.raises(ValueError):
        E.betting_lcb(y, ld, fractions=(1.5,))


def test_template_ceiling_under_bounded_correlation():
    G, k = 15, 67
    assert E.template_ceiling_icc(G, k, 1.0, ALPHA) == pytest.approx(ALPHA ** (1 / G), rel=1e-9)
    assert E.template_ceiling_icc(G, k, 0.0, ALPHA) == pytest.approx(ALPHA ** (1 / (G * k)), rel=1e-9)
    vals = [E.template_ceiling_icc(G, k, r, ALPHA) for r in (0.0, 0.06, 0.5, 1.0)]
    assert vals == sorted(vals, reverse=True)
    assert vals[1] == pytest.approx(0.987, abs=1e-3) and vals[2] == pytest.approx(0.900, abs=1e-3)
    with pytest.raises(ValueError):
        E.template_ceiling_icc(G, k, 1.5)


# ---------------------------------------------------------------------------
# the monotonised index and the rank rule
# ---------------------------------------------------------------------------


def test_kplus_and_rank_rule():
    # columns ordered from the largest circuit (first) to the smallest (last)
    S = np.array([[1, 1, 1, 0], [1, 1, 0, 1], [1, 0, 0, 0], [1, 1, 1, 1], [0, 1, 1, 1]], dtype=float)
    # deepest index d such that columns 0..d all succeed (-1 if the first already fails)
    np.testing.assert_array_equal(Z.deepest_success(S), [2, 1, 0, 3, -1])
    out = Z.select_expected(S, 0.5)
    # rank ceil((5 + 1) * 0.5) = 3: the third largest depth among (2, 1, 0, 3, -1) is 1
    assert out["rank"] == 3 and out["selected"] == 1
    assert Z.select_expected(S, 0.9)["selected"] is None  # rank 6 > n: nothing can be selected
    with pytest.raises(ValueError):
        Z.select_expected(S * 0.5, 0.5)


def test_rank_rule_controls_the_expected_faithfulness_not_the_shortfall():
    rng = np.random.default_rng(5)
    theta = np.r_[0.99, 0.96, 0.93, 0.915, 0.895, 0.89, 0.885, 0.88, 0.60]
    tau, n, R = 0.9, 100, 4000
    mean_theta, short = 0.0, 0
    for _ in range(R):
        u = rng.random(n)
        S = (u[:, None] < theta[None, :]).astype(float)  # monotone path
        sel = Z.select_expected(S, tau)["selected"]
        th = theta[sel] if sel is not None else 1.0  # falling back to the full model
        mean_theta += th
        short += th < tau
    assert mean_theta / R >= tau - 3 * 0.02 / math.sqrt(R)
    assert short / R > 0.2  # the selected circuit is below the target in a large share of samples
