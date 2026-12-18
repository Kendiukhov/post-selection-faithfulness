"""Tests of the first version's library (``psf.bounds``, ``psf.evaluate``,
``psf.adaptive``, ``psf.functional``).

Three kinds of test live here.

* Unit and Monte-Carlo coverage tests of the procedures that have no known
  defect.  The coverage tests are the ones that matter: a bound whose
  implementation is subtly wrong will still return plausible-looking numbers,
  but it will not cover.  Each simulates many independent datasets, applies a
  data-dependent selection rule, and checks the empirical coverage of the
  returned lower bound.
* Tests that PIN the defects found by the audit of 2026-12-18 (items B1 to B15;
  see ``CHANGELOG.md``, "Corrections to the first version").  The defective
  procedures are kept, with unchanged arithmetic, so that the stored results of
  the first version can be reproduced; these tests state what they actually
  return.  A test of this kind fails if somebody "repairs" a legacy procedure
  in place, which would silently change what the first version computes.
* Tests that every defective procedure emits ``KnownDefectWarning`` and that
  the others do not.

An earlier version of this file asserted "at least nominal coverage, minus
three standard errors" for the selective interval, the hybrid interval, the
wild cluster bootstrap and Thresholdout.  A bound that returns ``point - 5``
passes such a test, which is how the defects went unnoticed.

The whole module runs with ``KnownDefectWarning`` turned into an error, so a
call to a defective procedure must be wrapped explicitly, and with the bootstrap
on the NumPy path, so that fixed-seed assertions do not depend on an
accelerator whose random streams differ.
"""

from __future__ import annotations

import contextlib
import json
import os
import sys
import warnings

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from psf import bounds as B  # noqa: E402
from psf import evaluate as EV  # noqa: E402
from psf import exact as E  # noqa: E402
from psf import simulate  # noqa: E402
from psf.adaptive import Thresholdout, greedy_prune, reachable_log_size  # noqa: E402
from psf.bounds import KnownDefectWarning  # noqa: E402
from psf.evaluate import MethodSpec, Selection, default_methods, run_replicates, summarize  # noqa: E402
from psf.functional import (  # noqa: E402
    influence_band,
    ratio_band,
    ratio_influence,
    ratio_point_estimate,
)

ROOT = os.path.join(os.path.dirname(__file__), "..")
ALPHA = 0.05

# a defective procedure may only be called inside ``pytest.warns`` or ``silenced()``
pytestmark = pytest.mark.filterwarnings("error::psf.bounds.KnownDefectWarning")


# Monte-Carlo tolerance: with R replications the standard error of an estimated
# coverage near 0.95 is about sqrt(.95*.05/R); we allow three of them.
def tol(R):
    return 3 * np.sqrt(0.95 * 0.05 / R)


@contextlib.contextmanager
def silenced():
    """Call legacy procedures in a loop without one warning per call."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", KnownDefectWarning)
        yield


@pytest.fixture(autouse=True)
def _numpy_bootstrap_backend(monkeypatch):
    """Keep the bootstrap on the CPU path (see the module docstring)."""
    monkeypatch.setattr(B, "_TORCH_DEVICE", "cpu-numpy")


# ---------------------------------------------------------------------------
# basic sanity
# ---------------------------------------------------------------------------


def test_bounds_are_below_the_point_estimate():
    rng = np.random.default_rng(0)
    S = (rng.random((300, 20)) < 0.7).astype(float)
    mean = S.mean(0)
    for L in [
        B.naive_lcb(S, ALPHA),
        B.hoeffding_lcb(S, ALPHA),
        B.empirical_bernstein_lcb(S, ALPHA),
        B.union_lcb(S, ALPHA),
        B.bootstrap_max_lcb(S, ALPHA, n_boot=500, seed=0),
    ]:
        assert np.all(L <= mean + 1e-12)


def test_union_bound_is_never_worse_than_its_ingredients_by_much():
    rng = np.random.default_rng(1)
    S = (rng.random((500, 50)) < 0.95).astype(float)
    h = B.hoeffding_lcb(S, ALPHA / 2)
    e = B.empirical_bernstein_lcb(S, ALPHA / 2)
    u = B.union_lcb(S, ALPHA)
    assert np.allclose(u, np.maximum(h, e))
    # for scores concentrated near 1, empirical Bernstein should win
    assert e.mean() > h.mean()


def test_hoeffding_matches_closed_form():
    rng = np.random.default_rng(2)
    S = (rng.random((200, 1)) < 0.5).astype(float)
    L = B.hoeffding_lcb(S, 0.05, family_size=10)[0]
    expected = S.mean() - np.sqrt(np.log(10 / 0.05) / (2 * 200))
    assert abs(L - expected) < 1e-12


def test_empirical_bernstein_matches_maurer_pontil():
    """Theorem 4 of Maurer & Pontil (2009), with the unbiased sample variance
    and ln(2/delta) in both terms."""
    rng = np.random.default_rng(3)
    x = rng.random(400)
    L = B.empirical_bernstein_lcb(x[:, None], 0.05, family_size=1)[0]
    n = 400
    V = x.var(ddof=1)
    lg = np.log(2 / 0.05)
    expected = x.mean() - np.sqrt(2 * V * lg / n) - 7 * lg / (3 * (n - 1))
    assert abs(L - expected) < 1e-12


def test_rescaling_is_consistent():
    rng = np.random.default_rng(4)
    x = rng.random((300, 3))
    a = B.empirical_bernstein_lcb(x, ALPHA)
    b = B.empirical_bernstein_lcb(3 * x - 1, ALPHA, lo=-1.0, hi=2.0)
    assert np.allclose(3 * a - 1, b)


def test_occam_prior_must_be_subprobability():
    rng = np.random.default_rng(5)
    S = (rng.random((100, 4)) < 0.5).astype(float)
    with pytest.raises(ValueError):
        B.occam_lcb(S, np.zeros(4), ALPHA)
    lp = np.full(4, -np.log(4))
    B.occam_lcb(S, lp, ALPHA)  # must not raise


def test_size_stratified_prior_sums_to_at_most_one():
    from scipy.special import logsumexp

    sizes = np.arange(0, 9)
    lp = B.size_stratified_log_prior(sizes, 8)
    # one representative per size: total mass = sum_k 1/((N+1) binom(N,k)) <= 1
    assert logsumexp(lp) <= 1e-9


def test_smaller_circuits_get_tighter_occam_bounds():
    rng = np.random.default_rng(6)
    S = (rng.random((2000, 2)) < 0.9).astype(float)
    sizes = np.array([5, 72])
    lp = B.size_stratified_log_prior(sizes, 144)
    L = B.occam_lcb(S, lp, ALPHA)
    assert L[0] > L[1]  # same data, smaller circuit certified higher


def test_reachable_set_size():
    # removing every component from N reaches the whole power set
    assert reachable_log_size(10, 10) == pytest.approx(10 * np.log(2), rel=1e-9)
    assert reachable_log_size(10, 0) == pytest.approx(0.0, abs=1e-12)
    assert reachable_log_size(144, 26) < reachable_log_size(144, 72)


# ---------------------------------------------------------------------------
# Monte-Carlo coverage after selection (procedures without a known defect)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rho", [0.0, 0.6])
def test_valid_bounds_cover_after_argmax_selection(rho):
    """Union bound, bootstrap band and sample splitting with an exact bound on
    the held-out half.  (The hybrid interval used to be in this list; it passed
    because it returns a two-sided band limit.  See the known-defect section.)"""
    R, n, m = 400, 400, 60
    theta = np.full(m, 0.75)
    model = simulate.equicorrelated_bernoulli(theta, rho=rho)
    rng = np.random.default_rng(11)
    cov = {k: 0 for k in ["union", "boot", "split"]}
    for r in range(R):
        S = model.sample(n, rng)
        chat = int(S.mean(0).argmax())
        cov["union"] += B.union_lcb(S, ALPHA)[chat] <= theta[chat]
        cov["boot"] += B.bootstrap_max_lcb(S, ALPHA, n_boot=800, seed=r)[chat] <= theta[chat]
        sp = B.split_lcb(S, ALPHA, seed=r)  # default method: "exact"
        cov["split"] += sp.lcb_selected <= theta[sp.selected]
    for k, c in cov.items():
        assert c / R >= 1 - ALPHA - tol(R), f"{k} under-covers: {c / R:.3f}"


def test_fixed_sigma_bootstrap_undercovers_for_binary_scores():
    """Documents why ``bootstrap_max_lcb`` recomputes the standard deviation:
    holding it fixed (the textbook multiplier bootstrap) loses coverage when the
    scores are binary, because then the sample mean and sample sd are dependent."""
    R, n, m = 300, 400, 60
    theta = np.full(m, 0.75)
    model = simulate.equicorrelated_bernoulli(theta, rho=0.0)
    rng = np.random.default_rng(17)
    cov_t = cov_f = 0
    for r in range(R):
        S = model.sample(n, rng)
        chat = int(S.mean(0).argmax())
        cov_t += B.bootstrap_max_lcb(S, ALPHA, n_boot=800, seed=r)[chat] <= theta[chat]
        cov_f += (
            B.bootstrap_max_lcb(S, ALPHA, n_boot=800, seed=r, recompute_variance=False)[chat]
            <= theta[chat]
        )
    assert cov_t / R >= 1 - ALPHA - tol(R)
    assert cov_f / R < cov_t / R - 0.02


def test_naive_bound_undercovers_this_is_the_point():
    R, n, m = 400, 400, 60
    theta = np.full(m, 0.75)
    model = simulate.equicorrelated_bernoulli(theta, rho=0.0)
    rng = np.random.default_rng(12)
    cov = 0
    for _ in range(R):
        S = model.sample(n, rng)
        chat = int(S.mean(0).argmax())
        cov += B.naive_lcb(S, ALPHA)[chat] <= theta[chat]
    assert cov / R < 0.5, "the naive bound should fail badly here"


def test_naive_bound_is_fine_without_selection_away_from_the_boundary():
    R, n = 600, 400
    theta = np.array([0.75])
    model = simulate.equicorrelated_bernoulli(theta)
    rng = np.random.default_rng(13)
    cov = sum(B.naive_lcb(model.sample(n, rng), ALPHA)[0] <= 0.75 for _ in range(R))
    assert cov / R >= 1 - ALPHA - tol(R)


def test_betting_bound_covers_and_is_valid():
    R, n = 200, 100
    rng = np.random.default_rng(16)
    cov = 0
    for _ in range(R):
        x = (rng.random(n) < 0.9).astype(float)[:, None]
        L = B.wsr_betting_lcb(x, ALPHA, family_size=1, grid=200)[0]
        cov += L <= 0.9
    assert cov / R >= 1 - ALPHA - tol(R)


def test_betting_bound_rounds_down_to_the_grid():
    """Audit item B12 (fixed): the first version returned the smallest grid
    point that was not rejected, which lies above the boundary of the confidence
    set.  The largest rejected grid point is returned now, so a coarse grid can
    only lose, by less than one grid step."""
    x = (np.random.default_rng(5).random(100) < 0.9).astype(float)[:, None]
    fine = B.wsr_betting_lcb(x, ALPHA, family_size=1, grid=4001)[0]
    for grid in (50, 200, 400):
        coarse = B.wsr_betting_lcb(x, ALPHA, family_size=1, grid=grid)[0]
        step = 1.0 / (grid - 1)
        assert fine - step - 1e-3 <= coarse <= fine + 1e-12


# ---------------------------------------------------------------------------
# ratio metric
# ---------------------------------------------------------------------------


def test_ratio_influence_matches_numerical_derivative():
    rng = np.random.default_rng(21)
    n, m = 500, 4
    ldc = rng.normal(2.0, 1.0, size=(n, m))
    lde = rng.normal(0.2, 1.0, size=n)
    ldf = rng.normal(3.0, 1.0, size=n)
    F, psi = ratio_influence(ldc, lde, ldf)
    assert np.allclose(F, ratio_point_estimate(ldc, lde, ldf))
    assert np.allclose(psi.mean(axis=0), 0.0, atol=1e-10)
    # the influence function should predict the effect of deleting one point
    i = 3
    keep = np.arange(n) != i
    F_del = ratio_point_estimate(ldc[keep], lde[keep], ldf[keep])
    predicted = F - psi[i] / (n - 1)
    assert np.allclose(F_del, predicted, atol=5e-3)


def test_influence_band_covers_after_selection():
    """The fixed-variance multiplier band of ``influence_band``.  Until the
    audit this test was named after ``ratio_band``, which it never called
    (audit item B14)."""
    R, n, m = 300, 800, 25
    rng = np.random.default_rng(22)
    truth_shift = np.linspace(0.0, 0.0, m)  # complete null
    cov_boot = cov_naive = 0
    for r in range(R):
        lde = rng.normal(0.2, 0.5, size=n)
        ldf = rng.normal(3.0, 0.5, size=n)
        ldc = rng.normal(2.4, 0.6, size=(n, m)) + truth_shift
        # population values of this generator
        F_true = (2.4 - 0.2) / (3.0 - 0.2)
        F, psi = ratio_influence(ldc, lde, ldf)
        chat = int(np.argmax(F))
        lb, _ = influence_band(F, psi, alpha=ALPHA, n_boot=600, seed=r)
        cov_boot += lb[chat] <= F_true
        from scipy import stats as st

        se = np.sqrt((psi**2).sum(0) / (n * (n - 1)))
        cov_naive += (F - st.norm.ppf(1 - ALPHA) * se)[chat] <= F_true
    assert cov_boot / R >= 1 - ALPHA - tol(R)
    assert cov_naive / R < cov_boot / R


def test_ratio_band_covers_after_selection():
    """``ratio_band`` (bootstrap-t for the ratio) is the procedure behind the
    first paper's ratio results and had no test (audit item B14)."""
    from scipy import stats as st

    R, n, m = 200, 400, 25
    rng = np.random.default_rng(22)
    F_true = (2.4 - 0.2) / (3.0 - 0.2)
    cov_boot = cov_naive = 0
    for r in range(R):
        lde = rng.normal(0.2, 0.5, size=n)
        ldf = rng.normal(3.0, 0.5, size=n)
        ldc = rng.normal(2.4, 0.6, size=(n, m))
        F, lb, q = ratio_band(ldc, lde, ldf, alpha=ALPHA, n_boot=400, seed=r)
        if r == 0:  # same point estimate as the influence-function route
            F_inf, _ = ratio_influence(ldc, lde, ldf)
            assert np.allclose(F, F_inf, atol=1e-12)
            assert np.all(lb < F) and q > st.norm.ppf(1 - ALPHA)
        chat = int(np.argmax(F))
        cov_boot += lb[chat] <= F_true
        _, psi = ratio_influence(ldc, lde, ldf)
        se = np.sqrt((psi**2).sum(0) / (n * (n - 1)))
        cov_naive += (F - st.norm.ppf(1 - ALPHA) * se)[chat] <= F_true
    assert cov_boot / R >= 1 - ALPHA - tol(R)
    assert cov_naive / R < cov_boot / R - 0.2


# ---------------------------------------------------------------------------
# greedy search
# ---------------------------------------------------------------------------


def test_greedy_prune_removes_the_least_useful_component():
    # component j contributes weight j; the greedy pruner should drop them in
    # increasing order of weight
    w = np.array([1.0, 2.0, 3.0, 4.0])

    def score(mask):
        return float((w * mask).sum())

    res = greedy_prune(score, 4, n_rounds=3)
    assert res.removed == [0, 1, 2]
    assert res.n_queries == 1 + 4 + 3 + 2


# ===========================================================================
# Known defects of the first version (audit of 2026-12-18)
# ===========================================================================
#
# Everything below pins a defect, checks a warning, or tests one of the two
# corrected driver options.  The legacy procedures are called inside
# ``pytest.warns`` or ``silenced()``.


def _all_ones_winner(n=250):
    """A winner that is perfect on the sample, and two ordinary columns."""
    S = np.ones((n, 3))
    S[:40, 1] = 0
    S[:60, 2] = 0
    return S


def _audit_b1_matrix():
    """The reproduction of audit item B1: a clear winner, n = 1000, m = 5."""
    rng = np.random.default_rng(0)
    theta = np.array([0.9, 0.5, 0.5, 0.5, 0.5])
    return (rng.random((1000, 5)) < theta).astype(float)


# ---- the warning itself ----------------------------------------------------


def test_known_defect_warning_is_a_user_warning_and_is_exported():
    import psf

    assert issubclass(KnownDefectWarning, UserWarning)
    assert psf.KnownDefectWarning is KnownDefectWarning
    assert "KnownDefectWarning" in B.__all__


_S_SMALL = (np.random.default_rng(100).random((120, 5)) < 0.8).astype(float)
_CL_SMALL = np.repeat(np.arange(12), 10)

DEFECTIVE_CALLS = {
    "conditional_winner_lcb": (lambda: B.conditional_winner_lcb(_S_SMALL), "B1, B2"),
    "hybrid_winner_lcb": (lambda: B.hybrid_winner_lcb(_S_SMALL, n_boot=50), "B1-B3"),
    "cluster_bootstrap_max_lcb": (
        lambda: B.cluster_bootstrap_max_lcb(_S_SMALL, _CL_SMALL, n_boot=50), "B5"),
    "cluster_bootstrap_max_lcb[gaussian]": (
        lambda: B.cluster_bootstrap_max_lcb(_S_SMALL, _CL_SMALL, n_boot=50, multiplier="gaussian"),
        "B5"),
    "multiplicity_factor": (lambda: B.multiplicity_factor(_S_SMALL, n_boot=50), "B8"),
    "effective_num_hypotheses": (lambda: B.effective_num_hypotheses(3.0), "B8"),
    "split_lcb[normal]": (lambda: B.split_lcb(_S_SMALL, method="normal"), "B4"),
    "Thresholdout": (lambda: Thresholdout(), "B9"),
}


@pytest.mark.parametrize("name", sorted(DEFECTIVE_CALLS))
def test_defective_procedures_warn(name):
    fn, item = DEFECTIVE_CALLS[name]
    with pytest.warns(KnownDefectWarning) as rec:
        fn()
    assert len(rec) == 1, "one warning per call (the hybrid must not warn twice)"
    msg = str(rec[0].message)
    assert item in msg and "CHANGELOG.md" in msg
    assert msg.startswith(name.split("[")[0])
    # the warning points at the caller, not into the library
    assert os.path.basename(rec[0].filename) == os.path.basename(__file__)


def test_procedures_without_a_known_defect_do_not_warn():
    rng = np.random.default_rng(101)
    S = (rng.random((150, 6)) < 0.8).astype(float)
    with warnings.catch_warnings():
        warnings.simplefilter("error", KnownDefectWarning)
        B.naive_lcb(S)  # the invalid baseline: documented, used by both versions
        B.hoeffding_lcb(S)
        B.empirical_bernstein_lcb(S)
        B.union_lcb(S)
        B.occam_lcb(S, np.full(6, -np.log(6)))
        B.bootstrap_max_lcb(S, n_boot=50)
        B.floored_bootstrap_lcb(S, n_boot=50)
        for method in ("exact", "empirical_bernstein", "hoeffding", "betting"):
            B.split_lcb(S, method=method)
        th = None
        with silenced():
            th = Thresholdout(budget=1)
        th.query(np.ones(5), np.zeros(5))  # only the constructor warns


def test_default_methods_flag_the_defective_methods():
    specs = {s.name: s for s in default_methods(
        family_size=5, log_prior=np.full(5, -np.log(5)),
        include=("naive", "union-hoeffding", "union-eb", "union-best", "occam", "boot-max",
                 "boot-floored", "boot-max-cluster", "split", "split-eb", "conditional", "hybrid"),
    )}
    flagged = {k: v.known_defect for k, v in specs.items() if v.known_defect}
    assert flagged == {"split": "B4", "conditional": "B1, B2", "hybrid": "B1, B2, B3",
                       "boot-max-cluster": "B5"}
    # ``valid`` still records the claim of the first version (it is stored as
    # ``claims_validity`` in the result files), so it is unchanged
    assert [k for k, v in specs.items() if not v.valid] == ["naive"]


# ---- B1, B2, B3: selective and hybrid intervals ------------------------------


def _stable_truncnorm_lcb(obs, sigma, a, alpha):
    """Lower bound from N(mu, sigma^2) truncated to [a, inf): the inversion that
    ``conditional_winner_lcb`` attempts, done with log survival functions."""
    from scipy.optimize import brentq
    from scipy.special import log_ndtr

    def f(mu):  # log P_mu(X > obs | X > a) - log(alpha), increasing in mu
        return log_ndtr(-(obs - mu) / sigma) - log_ndtr(-(a - mu) / sigma) - np.log(alpha)

    return brentq(f, obs - 50 * sigma, obs + 1e-9)


def test_conditional_winner_lcb_returns_point_minus_five():
    """Audit item B1, the audit's own reproduction."""
    S = _audit_b1_matrix()
    with pytest.warns(KnownDefectWarning, match="conditional_winner_lcb"):
        res = B.conditional_winner_lcb(S, ALPHA)
    assert res.selected == 0 and res.point == pytest.approx(0.902)
    assert res.lcb_selected == pytest.approx(res.point - 5.0, abs=1e-12)
    assert res.lcb_selected == pytest.approx(-4.098, abs=1e-9)
    # ... although the truncated normal it sets up is harmless: the truncation
    # point is 39 standard errors below the observation, and a stable inversion
    # returns the naive bound
    e = res.extra
    assert (res.point - e["Vminus"]) / e["sigma"] > 30
    stable = _stable_truncnorm_lcb(res.point, e["sigma"], e["Vminus"], ALPHA)
    assert stable == pytest.approx(0.8865, abs=2e-4)
    assert stable == pytest.approx(B.naive_lcb(S, ALPHA)[0], abs=1e-4)
    # the half-width of the search is what comes back, whatever it is
    with silenced():
        assert B.conditional_winner_lcb(S, ALPHA, search_halfwidth=2.0).lcb_selected == \
            pytest.approx(res.point - 2.0, abs=1e-12)


def test_conditional_winner_lcb_is_point_minus_five_wherever_it_used_to_be_tested():
    """The design of the removed test ``test_conditional_bound_covers``, which
    asserted coverage of at least 0.95 minus three standard errors.  The bound
    does cover: it is ``point - 5`` in every replication."""
    R, n, m = 60, 500, 12
    theta = np.linspace(0.6, 0.85, m)
    model = simulate.equicorrelated_bernoulli(theta, rho=0.3)
    rng = np.random.default_rng(14)
    with silenced():
        for _ in range(R):
            res = B.conditional_winner_lcb(model.sample(n, rng), ALPHA)
            assert res.lcb_selected == pytest.approx(res.point - 5.0, abs=1e-12)


def test_selective_bounds_certify_a_zero_variance_winner_at_its_point_estimate():
    """Audit item B2."""
    n = 250
    S = _all_ones_winner(n)
    exact = float(E.exact_heldout_lcb(S[:, 0], ALPHA))  # no selection: the best case
    assert exact == pytest.approx(ALPHA ** (1 / n)) and exact < 0.9882
    with pytest.warns(KnownDefectWarning, match="conditional_winner_lcb"):
        c = B.conditional_winner_lcb(S, ALPHA)
    with pytest.warns(KnownDefectWarning, match="hybrid_winner_lcb"):
        h = B.hybrid_winner_lcb(S, ALPHA, n_boot=400)
    assert c.selected == h.selected == 0
    assert c.lcb_selected == pytest.approx(0.999984, abs=1e-6)
    assert h.lcb_selected == pytest.approx(1.0, abs=1e-6)
    # the bootstrap band keeps a floor and stays below the point estimate
    # (0.9923 here; it is asymptotic and not as low as the exact bound)
    boot = B.bootstrap_max_lcb(S, ALPHA, n_boot=400)[0]
    assert 0.98 < boot < 0.995 < c.lcb_selected


def test_selective_bounds_miss_a_near_perfect_winner_far_too_often():
    """Audit item B2 in repeated sampling: best theta 0.995, m = 30, n = 250.
    The audit measured non-coverage of 30.7% for both, at a nominal 5%."""
    R, n, m = 150, 250, 30
    theta = np.full(m, 0.9)
    theta[0] = 0.995
    rng = np.random.default_rng(1)
    miss_c = miss_h = perfect = 0
    with silenced():
        for r in range(R):
            S = (rng.random((n, m)) < theta).astype(float)
            c = B.conditional_winner_lcb(S, ALPHA)
            h = B.hybrid_winner_lcb(S, ALPHA, n_boot=200, seed=r)
            perfect += S[:, c.selected].var() == 0
            miss_c += c.lcb_selected > theta[c.selected]
            miss_h += h.lcb_selected > theta[h.selected]
    assert miss_c == miss_h == perfect  # they miss exactly when the winner is perfect
    assert 0.18 < miss_c / R < 0.42  # 0.995 ** 250 = 0.286


def test_hybrid_winner_lcb_equals_the_two_sided_beta_band():
    """Audit items B1 and B3: the truncated-normal step contributes nothing."""
    S = _audit_b1_matrix()
    n = S.shape[0]
    with pytest.warns(KnownDefectWarning, match="hybrid_winner_lcb"):
        hy = B.hybrid_winner_lcb(S, ALPHA, n_boot=600, seed=1)
    beta = ALPHA / 10
    q_two, _ = B.bootstrap_max_quantile(S, alpha=beta, n_boot=600, seed=1, two_sided=True)
    assert hy.extra["beta"] == pytest.approx(beta) and hy.extra["qhat"] == q_two
    band = hy.point - q_two * S[:, hy.selected].std(ddof=1) / np.sqrt(n)
    assert hy.lcb_selected == pytest.approx(band, abs=1e-12)
    # ... and a two-sided band at beta is wider than the one-sided band at alpha
    one_sided = B.bootstrap_max_lcb(S, ALPHA, n_boot=600, seed=1)[hy.selected]
    assert hy.lcb_selected < one_sided < B.naive_lcb(S, ALPHA)[hy.selected]


def test_hybrid_winner_lcb_fails_with_a_single_feasible_hypothesis():
    """Not in the audit: found while documenting the function."""
    with silenced(), pytest.raises(KeyError):
        B.hybrid_winner_lcb(_S_SMALL, n_boot=50, feasible=np.arange(5) == 2)


# ---- B4: normal-theory intervals at the boundary ------------------------------


def test_naive_bound_fails_near_the_boundary_without_any_selection():
    """Audit item B4.  One fixed Bernoulli(0.995) score, n = 250, no selection:
    the exact coverage of the one-sided t bound is 0.714, because the 28.6% of
    samples without a failure get a zero-width interval."""
    S = (np.random.default_rng(4).random((250, 4000)) < 0.995).astype(float)  # 4000 samples
    cov = np.mean(B.naive_lcb(S, ALPHA) <= 0.995)
    assert 0.67 < cov < 0.76
    assert np.all(B.naive_lcb(S[:, S.min(0) == 1], ALPHA) == 1.0)
    # the exact bound for the same samples
    x = S.sum(0)
    assert np.mean(E.clopper_pearson_lcb(x, 250, ALPHA) <= 0.995) >= 1 - ALPHA


def test_split_normal_certifies_the_point_estimate_when_the_heldout_half_is_perfect():
    """Audit item B4: the first paper's ``split``."""
    S = _all_ones_winner(250)
    with pytest.warns(KnownDefectWarning, match="split_lcb"):
        bad = B.split_lcb(S, ALPHA, method="normal", seed=0)
    good = B.split_lcb(S, ALPHA, seed=0)  # method="exact", the default
    assert bad.selected == good.selected == 0 and bad.extra["n_eval"] == 125
    assert bad.lcb_selected == bad.point == 1.0
    assert good.lcb_selected == pytest.approx(ALPHA ** (1 / 125))  # 0.9763


def test_split_normal_undercovers_near_the_boundary_and_split_exact_does_not():
    """Audit item B4 with no selection at all (a single hypothesis), so that the
    whole shortfall is the t interval: exact coverage 0.714 for 250 held-out
    instances at theta = 0.995."""
    R, n, theta = 400, 500, 0.995
    rng = np.random.default_rng(5)
    cov_normal = cov_exact = 0
    with silenced():
        for r in range(R):
            x = (rng.random((n, 1)) < theta).astype(float)
            cov_normal += B.split_lcb(x, ALPHA, method="normal", seed=r).lcb_selected <= theta
            cov_exact += B.split_lcb(x, ALPHA, method="exact", seed=r).lcb_selected <= theta
    assert cov_normal / R < 0.85
    assert cov_exact / R >= 1 - ALPHA


# ---- B5: wild cluster bootstrap ----------------------------------------------


def _cluster_design(rng, G, per, m, theta):
    """One-way random effects, intra-cluster correlation 0.5 (design E of the
    first paper's synthetic study)."""
    from scipy import stats as st

    n = G * per
    u = rng.normal(0.0, 1.0, size=(G, 1))
    eps = rng.normal(0.0, 1.0, size=(n, m))
    S = ((np.repeat(u, per, axis=0) + eps) > st.norm.ppf(1 - theta) * np.sqrt(2.0)).astype(float)
    return S, np.repeat(np.arange(G), per)


def test_wild_cluster_bootstrap_undercovers_for_skewed_scores():
    """Audit item B5, in the audit's design at theta = 0.9 and G = 25, where it
    measured 0.833 with 400 replications.  The earlier test of this function
    asserted "at least 0.95 minus three standard errors" at theta = 0.7.

    The template-level exact bound, which replaces the cluster band, covers; the
    i.i.d. band, which ignores the clusters, does far worse than either."""
    R, G, per, m, theta = 200, 25, 40, 30, 0.9
    rng = np.random.default_rng(15)
    cov_wild = cov_template = cov_iid = 0
    n_iid = 60  # the i.i.d. band is the expensive one; a subset suffices
    with silenced():
        for r in range(R):
            S, clusters = _cluster_design(rng, G, per, m, theta)
            chat = int(S.mean(0).argmax())
            cov_wild += (
                B.cluster_bootstrap_max_lcb(S, clusters, ALPHA, n_boot=300, seed=r)[chat] <= theta
            )
            cov_template += E.template_lcb(S, clusters, ALPHA)[chat] <= theta
            if r < n_iid:
                cov_iid += B.bootstrap_max_lcb(S, ALPHA, n_boot=300, seed=r)[chat] <= theta
    # under-coverage by more than three Monte-Carlo standard errors (0.795 at this seed)
    assert cov_wild / R < 1 - ALPHA - tol(R), f"wild cluster bootstrap: {cov_wild / R:.3f}"
    assert cov_wild / R > 0.70
    assert cov_template / R >= 1 - ALPHA
    assert cov_iid / n_iid < cov_wild / R - 0.1, "i.i.d. resampling should be worse still"


def test_cluster_band_certifies_a_perfect_column_above_the_template_ceiling():
    """The 1/n floor of the cluster band (listed as suspicious under audit item
    B5).  With G templates no valid procedure can certify more than
    ``alpha ** (1 / G)`` for new templates, however many prompts each has."""
    G, per = 30, 34
    rng = np.random.default_rng(0)
    S = (rng.random((G * per, 6)) < 0.8).astype(float)
    S[:, 0] = 1.0  # perfect on every sampled prompt of every sampled template
    clusters = np.repeat(np.arange(G), per)
    with pytest.warns(KnownDefectWarning, match="cluster_bootstrap_max_lcb"):
        band = B.cluster_bootstrap_max_lcb(S, clusters, ALPHA, n_boot=500, seed=0)[0]
    ceiling = E.template_ceiling(G, ALPHA)
    assert ceiling == pytest.approx(0.905, abs=5e-4)
    assert band > 0.995 > ceiling
    # the replacement attains the ceiling for one pre-specified hypothesis and
    # stays below it when it has to pay for the six columns
    assert E.template_lcb(S[:, [0]], clusters, ALPHA)[0] == pytest.approx(ceiling)
    assert E.template_lcb(S, clusters, ALPHA)[0] < ceiling


# ---- B6: the cluster replicate driver ----------------------------------------


def _draw_indices_v1(n, rng, clusters, G):
    """The cluster sampler of the first version, verbatim, plus the draws."""
    uniq = np.unique(clusters)
    members = {u: np.flatnonzero(clusters == u) for u in uniq}
    chosen = rng.choice(uniq, size=G, replace=True)
    per = int(np.ceil(n / G))
    out = [rng.choice(members[g], size=per, replace=True) for g in chosen]
    return np.concatenate(out)[:n], chosen


def test_legacy_cluster_sampler_is_unchanged_and_merges_repeated_draws():
    """Audit item B6: the default path, which the stored results depend on."""
    clusters = np.repeat(np.arange(30), 20)  # 30 templates, 20 prompts each
    n, G = 1000, 30
    idx = EV._draw_indices(clusters.size, n, np.random.default_rng(3), "cluster", clusters, G)
    ref, chosen = _draw_indices_v1(n, np.random.default_rng(3), clusters, G)
    assert np.array_equal(idx, ref) and idx.size == n
    labels = clusters[idx]  # all the first version could pass to the analysis
    assert np.unique(labels).size == np.unique(chosen).size < G  # repeated draws are merged
    # 34 rows per draw, cut to 1000: the last draw keeps 14
    assert np.all(labels[:986] == np.repeat(chosen[:29], 34))
    assert np.all(labels[986:] == chosen[29]) and labels[986:].size == 14
    # on average about 19 of the 30 draws are distinct: 30 (1 - (29/30)^30) = 19.15
    rng = np.random.default_rng(0)
    distinct = [np.unique(rng.choice(30, size=30)).size for _ in range(2000)]
    assert np.mean(distinct) == pytest.approx(30 * (1 - (29 / 30) ** 30), abs=0.2)


def test_corrected_cluster_sampler_gives_one_cluster_per_draw():
    clusters = np.repeat(np.arange(30), 20)
    n, G = 1000, 30
    idx, draw = EV._draw_cluster_sample(n, np.random.default_rng(3), clusters, G)
    _, chosen = _draw_indices_v1(n, np.random.default_rng(3), clusters, G)
    assert idx.size == draw.size == n
    assert np.array_equal(np.unique(draw), np.arange(G))  # 30 clusters, not about 19
    sizes = np.bincount(draw)
    assert sizes.sum() == n and set(sizes) == {33, 34} and np.all(np.diff(sizes) <= 0)
    for k in range(G):  # every draw holds rows of the template that was drawn
        assert np.all(clusters[idx[draw == k]] == chosen[k])
    # when G divides n the corrected sampler returns the same rows as the
    # legacy one and differs only in the labels
    idx2, draw2 = EV._draw_cluster_sample(900, np.random.default_rng(8), clusters, G)
    legacy = EV._draw_indices(clusters.size, 900, np.random.default_rng(8), "cluster", clusters, G)
    assert np.array_equal(idx2, legacy) and np.all(np.bincount(draw2) == 30)
    # fewer rows than draws: only the first n draws receive a row
    idx3, draw3 = EV._draw_cluster_sample(7, np.random.default_rng(1), clusters, G)
    assert idx3.size == 7 and np.array_equal(draw3, np.arange(7))


def _cluster_pool(seed=2, G=12, per=100, m=8):
    """A pool with a strong template effect, treated as the population."""
    rng = np.random.default_rng(seed)
    base = np.linspace(0.55, 0.85, m)
    shift = rng.normal(0.0, 0.12, size=(G, 1))
    p = np.clip(base[None, :] + shift, 0.02, 0.98)
    pool = (rng.random((G, per, m)) < p[:, None, :]).astype(np.float32).reshape(G * per, m)
    return pool, np.repeat(np.arange(G), per)


def test_run_replicates_cluster_labels():
    """``cluster_labels="pool"`` is the first version (default, warns);
    ``"draw"`` is the correction of audit item B6."""
    pool, tpl = _cluster_pool()
    seen = []

    def record(S, alpha, ctx):
        seen.append(np.asarray(ctx["clusters"]).copy())
        return B.naive_lcb(S, alpha), None

    methods = [MethodSpec("record", record, valid=False)]
    kw = dict(n=240, R=6, methods=methods, selection=Selection("argmax"), seed=7,
              scheme="cluster", clusters=tpl, n_clusters_draw=12)
    with pytest.warns(KnownDefectWarning, match="cluster_labels='pool'"):
        legacy = run_replicates(pool, **kw)
    pool_labels, seen[:] = list(seen), []
    with warnings.catch_warnings():
        warnings.simplefilter("error", KnownDefectWarning)
        fixed = run_replicates(pool, cluster_labels="draw", **kw)
    draw_labels = list(seen)
    assert legacy["_meta"]["cluster_labels"] == "pool"
    assert fixed["_meta"]["cluster_labels"] == "draw"
    # same rows (12 divides 240), hence the same selections and point estimates
    for key in ("selected", "point", "theta_selected", "lcb::record"):
        assert np.array_equal(legacy[key], fixed[key])
    for a, b in zip(pool_labels, draw_labels):
        assert a.size == b.size == 240
        assert np.array_equal(np.unique(b), np.arange(12))  # one cluster per draw
        assert np.all(np.bincount(b) == 20)
        assert np.unique(a).size < 12  # merged (12 distinct of 12 has probability 5e-5)
        # the merged labels are a coarsening of the draws
        assert all(np.unique(a[b == k]).size == 1 for k in range(12))
    with pytest.raises(ValueError):
        run_replicates(pool, cluster_labels="template", **kw)
    with pytest.raises(ValueError):
        run_replicates(pool, **{**kw, "clusters": None})
    # the argument is ignored, and nothing warns, under i.i.d. sampling
    with warnings.catch_warnings():
        warnings.simplefilter("error", KnownDefectWarning)
        iid = run_replicates(pool, n=50, R=2, methods=methods, selection=Selection("argmax"))
    assert iid["_meta"]["cluster_labels"] is None


def test_merging_repeated_draws_widens_the_cluster_band():
    """The consequence of audit item B6 for the first paper's cluster
    experiment: with the same rows, the band computed from the merged labels is
    wider than the band computed from one cluster per draw."""
    pool, tpl = _cluster_pool()
    methods = default_methods(family_size=8, n_boot=200, include=("boot-max-cluster",))
    kw = dict(n=240, R=25, methods=methods, selection=Selection("argmax"), seed=9,
              scheme="cluster", clusters=tpl, n_clusters_draw=12)
    with silenced():
        merged = run_replicates(pool, **kw)
        per_draw = run_replicates(pool, cluster_labels="draw", **kw)
    assert np.array_equal(merged["point"], per_draw["point"])
    width_merged = merged["point"] - merged["lcb::boot-max-cluster"]
    width_draw = per_draw["point"] - per_draw["lcb::boot-max-cluster"]
    assert width_merged.mean() > 1.15 * width_draw.mean()


# ---- B7: bands under a restricted selection -----------------------------------


def _restricted_class(seed=11, n=1000):
    """Ten ordinary circuits that the rule may choose (size <= 3) and forty
    near-perfect ones that it may not (size 20)."""
    rng = np.random.default_rng(seed)
    theta = np.concatenate([np.linspace(0.6, 0.8, 10), np.full(40, 0.998)])
    S = (rng.random((n, 50)) < theta).astype(float)
    sizes = np.concatenate([np.arange(10) % 4, np.full(40, 20)])
    return S, sizes, Selection("argmax_size_le", max_size=3, sizes=sizes)


def test_band_columns_all_is_the_first_version_and_warns():
    """Audit item B7: the default path, which the stored results depend on."""
    S, sizes, sel = _restricted_class()
    (boot,) = default_methods(family_size=50, n_boot=400, include=("boot-max",))
    ctx = {"seed": 1, "selection": sel}
    with pytest.warns(KnownDefectWarning, match="band_columns='all'"):
        lcb, none = boot.fn(S, ALPHA, ctx)
    ref, q = B.bootstrap_max_lcb(S, ALPHA, n_boot=400, seed=1, return_q=True)
    assert none is None and np.array_equal(lcb, ref) and ctx["qhat"] == q
    # with an unrestricted selection there is nothing to warn about
    ctx2 = {"seed": 1, "selection": Selection("argmax")}
    with warnings.catch_warnings():
        warnings.simplefilter("error", KnownDefectWarning)
        lcb2, _ = boot.fn(S, ALPHA, ctx2)
        lcb3, _ = boot.fn(S, ALPHA, {"seed": 1})  # no selection in the context at all
    assert np.array_equal(lcb2, ref) and np.array_equal(lcb3, ref)


def test_band_columns_feasible_calibrates_over_the_columns_the_rule_can_choose():
    S, sizes, sel = _restricted_class()
    mask = sizes <= 3
    methods = {s.name: s for s in default_methods(
        family_size=50, n_boot=400, band_columns="feasible",
        include=("boot-max", "boot-floored", "boot-max-cluster"),
    )}
    clusters = np.repeat(np.arange(25), 40)
    q_all = B.bootstrap_max_quantile(S, ALPHA, n_boot=400, seed=1)[0]
    with warnings.catch_warnings():
        warnings.simplefilter("error", KnownDefectWarning)
        ctx = {"seed": 1, "selection": sel}
        lcb, _ = methods["boot-max"].fn(S, ALPHA, ctx)
        ref, q = B.bootstrap_max_lcb(S[:, mask], ALPHA, n_boot=400, seed=1, return_q=True)
        assert np.array_equal(lcb[mask], ref) and np.all(np.isnan(lcb[~mask]))
        assert ctx["qhat"] == q
        # the confound of the first paper's cluster experiment: the columns the
        # rule cannot choose set the critical value (4.0 against 2.6 here)
        assert q_all > q + 1.0
        fl, _ = methods["boot-floored"].fn(S, ALPHA, {"seed": 1, "selection": sel})
        ref_fl = B.floored_bootstrap_lcb(S[:, mask], ALPHA, family_size=50, n_boot=400, seed=1)
        assert np.array_equal(fl[mask], ref_fl) and np.all(np.isnan(fl[~mask]))
    with silenced():  # the cluster band itself has a known defect (B5)
        ctx = {"seed": 1, "selection": sel, "clusters": clusters}
        cb, _ = methods["boot-max-cluster"].fn(S, ALPHA, ctx)
        ref_cb, qc = B.cluster_bootstrap_max_lcb(
            S[:, mask], clusters, ALPHA, n_boot=400, seed=1, return_q=True
        )
    assert np.array_equal(cb[mask], ref_cb) and np.all(np.isnan(cb[~mask]))
    assert ctx["qhat_cluster"] == qc
    with pytest.raises(ValueError):
        default_methods(band_columns="selected")


def test_run_replicates_with_feasible_bands():
    S, sizes, sel = _restricted_class(n=3000)
    inc = ("naive", "union-eb", "boot-max", "boot-floored", "split-eb")
    kw = dict(n=300, R=8, selection=sel, seed=3)
    with warnings.catch_warnings():
        warnings.simplefilter("error", KnownDefectWarning)
        fixed = run_replicates(
            S, methods=default_methods(family_size=50, n_boot=200, include=inc,
                                       band_columns="feasible"), **kw)
    with pytest.warns(KnownDefectWarning, match="band_columns='all'"):
        legacy = run_replicates(
            S, methods=default_methods(family_size=50, n_boot=200, include=inc), **kw)
    assert np.all(sizes[fixed["selected"]] <= 3)
    for key in ("selected", "point", "lcb::naive", "lcb::union-eb", "lcb::split-eb"):
        assert np.array_equal(fixed[key], legacy[key])  # only the bands change
    assert np.all(np.isfinite(fixed["lcb::boot-max"]))
    # same resamples, fewer columns under the maximum: the critical value can
    # only fall (up to float32 rounding), and here it falls on average by 0.2
    assert np.all(fixed["qhat"] <= legacy["qhat"] + 1e-4)
    assert np.all(fixed["lcb::boot-max"] >= legacy["lcb::boot-max"] - 1e-6)
    assert fixed["qhat"].mean() < legacy["qhat"].mean() - 0.1
    assert fixed["lcb::boot-max"].mean() > legacy["lcb::boot-max"].mean()
    rows = {r["method"]: r for r in summarize(fixed, default_methods(
        family_size=50, include=inc, band_columns="feasible"))}
    assert rows["boot-max"]["mean_width"] > 0 and rows["boot-max"]["claims_validity"]


# ---- B8: the "effective number of hypotheses" --------------------------------


def test_effective_number_of_hypotheses_arithmetic():
    """The formula itself: Bonferroni over 200 independent normal hypotheses
    gives back 200.  (Known defect B8 is the use of the formula as a summary of
    a class, pinned below; the arithmetic is unchanged.)"""
    from scipy import stats

    q_bonf = stats.norm.ppf(1 - ALPHA / 200)
    with pytest.warns(KnownDefectWarning, match="effective_num_hypotheses"):
        assert B.effective_num_hypotheses(q_bonf, ALPHA) == pytest.approx(200, rel=1e-6)
    with silenced():
        assert B.effective_num_hypotheses(1.645, ALPHA) < 2
        # the stored IOI diagnostic at n = 1000: kappa = 3.7221, q_marginal = 1.612
        m_eff = B.effective_num_hypotheses(3.7221 * 1.612, ALPHA, q_marginal=1.612)
    assert 5e7 < m_eff < 2e8  # "effective number" of 840 circuits: about 1.1e8


def test_effective_number_of_hypotheses_is_not_a_property_of_the_class():
    """Audit item B8.  Fifty INDEPENDENT hypotheses with theta = 0.995, four
    samples of 1,000 instances.  The bootstrap critical value sits on a lattice
    (it is 6.0000 in all four samples), the reference column decides
    ``q_marginal``, and "the effective number of hypotheses" of the same class
    comes out as 7, 30,122, 30,122 and 100."""
    m, n = 50, 1000
    out = []
    for seed in range(4):
        S = (np.random.default_rng(seed).random((n, m)) < 0.995).astype(float)
        with pytest.warns(KnownDefectWarning, match="multiplicity_factor"):
            q_max, q_marg, kappa = B.multiplicity_factor(S, ALPHA, n_boot=1000, seed=1)
        with pytest.warns(KnownDefectWarning, match="effective_num_hypotheses"):
            out.append((q_max, q_marg, B.effective_num_hypotheses(q_max, ALPHA, q_marginal=q_marg)))
    q_max, q_marg, m_eff = map(np.array, zip(*out))
    assert np.allclose(q_max, 6.0, atol=1e-3)  # a lattice point, not a multiplicity
    assert np.allclose(m_eff, [7.345, 30121.6, 30121.6, 99.70], rtol=2e-2)
    assert m_eff.min() < m / 5 and m_eff.max() > 500 * m


# ---- B9: Thresholdout ----------------------------------------------------------


def test_thresholdout_spends_its_budget_on_noise():
    """Audit item B9.  Identical training and holdout answers, the parameters
    of the first paper's experiment (threshold 0.04, sigma 0.01), 631 queries:
    the comparison triggers with probability 0.5 exp(-2) = 6.8%, so 42.7
    triggers are expected, against the experiment's budget of 30."""
    same = np.full(250, 0.9)
    spent = []
    for seed in range(5):
        with pytest.warns(KnownDefectWarning, match="Thresholdout"):
            th = Thresholdout(threshold=0.04, sigma=0.01, budget=10**9,
                              rng=np.random.default_rng(seed))
        for _ in range(631):
            th.query(same, same)
        spent.append(th.spent)
    assert min(spent) > 30, spent  # 34, 37, 44, 46, 37
    assert np.mean(spent) == pytest.approx(631 * 0.5 * np.exp(-2.0), abs=6.0)
    # a wide threshold relative to the noise does keep the budget
    # (0.5 exp(-5) = 0.3% per query)
    with silenced():
        quiet = Thresholdout(threshold=0.1, sigma=0.01, budget=5, rng=np.random.default_rng(31))
    for _ in range(20):
        quiet.query(same, same)
    assert quiet.spent == 0


def test_thresholdout_returns_the_training_answer_once_the_budget_is_spent():
    """Audit item B9: no refusal and no signal, where the published mechanism
    stops answering."""
    with silenced():
        th = Thresholdout(threshold=0.05, sigma=0.01, budget=5, rng=np.random.default_rng(32))
    answers = [th.query(np.ones(100), np.zeros(100)) for _ in range(20)]
    assert th.spent == 5 and th.n_queries == 20
    assert all(abs(a) < 0.2 for a in answers[:5])  # noisy holdout answers (the holdout mean is 0)
    assert answers[5:] == [1.0] * 15  # the training answer, exactly, from then on


def test_thresholdout_null_demonstration_is_a_search_on_the_training_data():
    """The removed test ``test_thresholdout_keeps_the_holdout_usable`` showed
    that an analyst who selects through Thresholdout leaves the holdout almost
    unbiased, and credited the mechanism.  In that design the budget of 10 is
    gone within the first few dozen of 400 queries, and 390 of the 400 answers
    are the training answers: the holdout stays unbiased because it is hardly
    consulted (audit item B9)."""
    rng = np.random.default_rng(33)
    n, m, theta = 200, 400, 0.5
    bias_naive, bias_thr = [], []
    for _ in range(10):
        train = (rng.random((n, m)) < theta).astype(float)
        hold = (rng.random((n, m)) < theta).astype(float)
        bias_naive.append(hold.mean(0).max() - theta)  # select on the holdout, report it
        with silenced():
            th = Thresholdout(threshold=0.05, sigma=0.02, budget=10, rng=rng)
        ans, exhausted_at = [], None
        for k in range(m):
            ans.append(th.query(train[:, k], hold[:, k]))
            if exhausted_at is None and th.spent == th.budget:
                exhausted_at = k + 1
        ans = np.array(ans)
        assert th.spent == th.budget and exhausted_at < m // 4
        assert np.sum(ans == train.mean(0)) == m - th.budget
        assert np.array_equal(ans[exhausted_at:], train.mean(0)[exhausted_at:])
        bias_thr.append(hold.mean(0)[int(ans.argmax())] - theta)
    # the numbers the removed test asserted still hold; the reading does not
    assert np.mean(bias_naive) > 0.05 and np.mean(bias_thr) < 0.3 * np.mean(bias_naive)


# ---- B13: absolute floors ------------------------------------------------------


def test_floored_bootstrap_respects_the_score_range():
    """Audit item B13 (fixed): the bootstrap part ignored ``lo`` and ``hi``, so
    the floor ``1 / n`` and the degeneracy test were applied in raw score
    units.  The bound is now equivariant under a change of range."""
    S = (np.random.default_rng(7).random((300, 6)) <
         np.array([1.0, 0.999, 0.99, 0.9, 0.6, 0.3])).astype(float)
    base = B.floored_bootstrap_lcb(S, ALPHA, n_boot=400, seed=3)
    for lo, hi in [(0.0, 100.0), (-1.0, 2.0), (0.0, 0.01)]:
        T = lo + (hi - lo) * S
        got = B.floored_bootstrap_lcb(T, ALPHA, n_boot=400, seed=3, lo=lo, hi=hi)
        assert np.allclose(got, lo + (hi - lo) * base, rtol=0, atol=1e-9 * (hi - lo))
    # what the first version computed for scores in [0, 0.01]: every column has
    # a variance below 1 / n in raw units, so every column got the union bound
    lo, hi = 0.0, 0.01
    T = lo + (hi - lo) * S
    v1 = np.where(T.var(axis=0, ddof=1) <= 1.0 / T.shape[0],
                  B.union_lcb(T, ALPHA / 2, None, lo, hi),
                  B.bootstrap_max_lcb(T, ALPHA / 2, n_boot=400, seed=3))
    assert np.array_equal(v1, B.union_lcb(T, ALPHA / 2, None, lo, hi))
    assert np.max(np.abs(v1 - (lo + (hi - lo) * base))) > 0.02 * (hi - lo)


# ---- the stored results of the first version remain reproducible ---------------


def test_stored_synthetic_results_are_reproduced():
    """The defective procedures are kept so that the first version's stored
    results can be reproduced.  This reruns one configuration of the synthetic
    study (part C: m = 20, rho = 0, n = 1000, 400 replications) for the methods
    that do not use the bootstrap, whose numbers therefore do not depend on the
    accelerator the stored run used, and compares with the stored file."""
    path = os.path.join(ROOT, "results", "synthetic", "synthetic.json")
    if not os.path.exists(path):
        pytest.skip("results/synthetic/synthetic.json is not present")
    fingerprint = np.random.default_rng(0).standard_normal(2)
    if not np.allclose(fingerprint, [0.12573022, -0.13210486], atol=1e-8):
        pytest.skip("this NumPy draws a different random stream from the one that was stored")
    stored = [r for r in json.load(open(path))["C"]["rows"]
              if (r["m"], r["rho"], r["n"], r["shape"]) == (20, 0.0, 1000, "flat")]
    m, n = 20, 1000
    theta = np.full(m, 0.80)
    model = simulate.equicorrelated_bernoulli(theta, rho=0.0)
    inc = ("naive", "union-hoeffding", "union-eb", "union-best", "split", "split-eb",
           "conditional")
    methods = default_methods(family_size=m, n_boot=1200, include=inc)
    with silenced():
        res = run_replicates(
            None, n=n, R=400, methods=methods, selection=Selection("argmax"), alpha=ALPHA,
            seed=0 + m + n, theta=theta, sampler=lambda nn, rr: model.sample(nn, rr),
        )
        rows = summarize(res, methods, ALPHA)
    checked = 0
    for row in rows:
        (ref,) = [r for r in stored if r["method"] == row["method"]]
        for key, val in row.items():
            if isinstance(val, float) and not np.isnan(val):
                assert val == pytest.approx(ref[key], rel=0, abs=1e-10), (row["method"], key)
                checked += 1
        assert row["claims_validity"] == ref["claims_validity"]
    assert checked >= 7 * 8
    by = {r["method"]: r for r in rows}
    # and what was stored is the defect: the selective interval has width 5
    assert by["conditional"]["mean_width"] == pytest.approx(5.0, abs=1e-9)
    assert by["conditional"]["frac_uninformative"] == 1.0
