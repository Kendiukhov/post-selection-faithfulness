"""Exact finite-sample bounds for binary and bounded faithfulness scores.

The bounds in :mod:`psf.bounds` are either distribution-free but loose
(Hoeffding, empirical Bernstein) or tight but asymptotic (the bootstrap band).
Most faithfulness scores used in practice are *binary* -- did the intervened
network agree with the hypothesised algorithm on this instance? -- and for a
binary score the number of successes of a fixed hypothesis is exactly binomial.
That gives bounds that are simultaneously **exact in finite samples** and
**tight near perfect faithfulness**, where the interesting circuits live:

* :func:`clopper_pearson_lcb` -- the exact one-sided binomial bound
  (Clopper and Pearson, 1934);
* :func:`kl_lcb` -- the Chernoff--Hoeffding bound in its Kullback--Leibler form
  (Hoeffding, 1963, Thm. 1), valid for any scores in ``[0, 1]``;
* :func:`exact_union_lcb` -- either of the two applied at level
  ``alpha * pi(c)`` for a prior ``pi`` over the class, i.e. the binomial-tail
  Occam bound of Langford (2005), simultaneous over the class and therefore
  valid for any selection rule.

A hypothesis that is perfect on all ``n`` sampled instances is certified at
``(alpha * pi(c)) ** (1 / n)``, i.e. about ``1 - log(1 / (alpha pi(c))) / n``:
the price of the search enters at the *fast* rate ``log m / n`` rather than
``sqrt(log m / n)``.

The second half of the module treats **templates as the unit of replication**.
If prompts are generated from templates and the claim is about new templates,
the template means are i.i.d. variables in ``[0, 1]`` and every bound above
applies with the number of templates ``G`` in place of the number of prompts.
:func:`template_ceiling` gives the resulting hard limit: no procedure that is
valid for every distribution over templates can certify more than
``alpha ** (1 / G)`` -- roughly ``1 - 3 / G`` at ``alpha = 0.05`` -- however
many prompts are generated per template.
"""

from __future__ import annotations

import math
import warnings
from typing import Optional

import numpy as np
from scipy import stats
from scipy.special import betainc, xlogy

__all__ = [
    "is_binary",
    "clopper_pearson_lcb",
    "clopper_pearson_ucb",
    "kl_bernoulli",
    "kl_lcb",
    "kl_ucb",
    "exact_union_lcb",
    "exact_union_ucb",
    "exact_heldout_lcb",
    "binomial_pvalue",
    "kl_pvalue",
    "perfect_score_lcb",
    "group_means",
    "template_lcb",
    "template_pvalue",
    "template_ceiling",
    "templates_needed",
    "icc_oneway",
    "design_effect",
    "optimal_fills",
    "product_lcb",
    "template_ceiling_icc",
    "betting_lcb",
]

# Below this value of log(delta), delta itself is no longer representable in
# double precision; we then fall back to the KL form, which works with
# log(delta), is valid for every delta and is only slightly more conservative.
# (SciPy's beta quantile already becomes unreliable near log(delta) = -190;
# clopper_pearson_lcb detects that case by itself and falls back in the same way.)
_LOG_DELTA_FLOOR = -650.0


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------


def is_binary(S: np.ndarray) -> bool:
    """True if every entry of ``S`` is exactly 0 or 1."""
    S = np.asarray(S)
    return bool(np.all((S == 0) | (S == 1)))


def _log_level(alpha: float, m: int, family_size: Optional[int], log_prior) -> np.ndarray:
    """Per-hypothesis log error budget ``log(alpha * pi(c))``."""
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie in (0, 1)")
    if log_prior is not None:
        lp = np.asarray(log_prior, dtype=np.float64)
        if lp.shape != (m,):
            raise ValueError("log_prior must have one entry per column")
        if np.any(np.isnan(lp)):  # NaN would slip through the comparison below
            raise ValueError("log_prior must not contain NaN")
        tot = float(np.log(np.sum(np.exp(lp - lp.max()))) + lp.max())
        if tot > 1e-8:
            raise ValueError(f"prior does not sum to <= 1 (logsumexp = {tot:.4f})")
        return math.log(alpha) + lp
    M = m if family_size is None else int(family_size)
    if M < 1:
        raise ValueError("family_size must be >= 1")
    return np.full(m, math.log(alpha) - math.log(M))


# --------------------------------------------------------------------------
# single-proportion bounds
# --------------------------------------------------------------------------


def clopper_pearson_lcb(x, n, delta) -> np.ndarray:
    """Exact one-sided lower confidence bound for a binomial proportion.

    For ``X ~ Binomial(n, theta)``, ``P(theta < L(X)) <= delta`` for every
    ``theta``.  ``L(0) = 0`` and ``L(n) = delta ** (1 / n)``.

    SciPy's beta quantile breaks down when ``delta`` is extremely small (from
    about ``1e-80`` downwards it can return NaN, or a value that is too large).
    The quantile is therefore kept only where the defining inequality
    ``P(Binomial(n, L) >= x) <= delta`` is confirmed; elsewhere the KL bound
    (:func:`kl_lcb`), which is never above the exact one, is returned instead.
    """
    x = np.asarray(x, dtype=np.float64)
    n = np.asarray(n, dtype=np.float64)
    delta = np.asarray(delta, dtype=np.float64)
    if np.any(x < 0) or np.any(x > n):
        raise ValueError("need 0 <= x <= n")
    x, n, delta = np.broadcast_arrays(x, n, delta)
    with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # boost's "root finding gave up"
        out = np.array(stats.beta.ppf(delta, x, n - x + 1.0), dtype=np.float64)
        # P(Binomial(n, p) >= x) is the regularised incomplete beta function I_p(x, n - x + 1)
        bad = (x > 0) & ~(betainc(x, n - x + 1.0, out) <= delta * (1.0 + 1e-6))
        if np.any(bad):
            out[bad] = _kl_invert(x[bad] / n[bad], -np.log(delta[bad]) / n[bad], lower=True)
    return np.where(x <= 0, 0.0, out)


def clopper_pearson_ucb(x, n, delta) -> np.ndarray:
    """Exact one-sided upper confidence bound: ``P(theta > U(X)) <= delta``.

    Computed as ``1 - L(n - x)``, the mirror image of
    :func:`clopper_pearson_lcb`.  (The direct form, the ``1 - delta`` quantile
    of ``Beta(x + 1, n - x)``, degrades as ``1 - delta`` approaches 1 in
    floating point: it is off in the third decimal at ``delta = 2e-16`` and
    returns exactly 1, a vacuous bound, for ``delta`` below ``1.1e-16``.)
    """
    x = np.asarray(x, dtype=np.float64)
    n = np.asarray(n, dtype=np.float64)
    if np.any(x < 0) or np.any(x > n):
        raise ValueError("need 0 <= x <= n")
    return np.asarray(1.0 - clopper_pearson_lcb(n - x, n, delta))


def kl_bernoulli(q, p) -> np.ndarray:
    """Binary relative entropy ``kl(q || p)`` in nats, elementwise, with the
    conventions ``0 log 0 = 0`` and ``kl(q || p) = inf`` when ``p`` is 0 or 1
    and ``q != p``."""
    q = np.asarray(q, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        a = xlogy(q, q) - xlogy(q, p)
        b = xlogy(1.0 - q, 1.0 - q) - xlogy(1.0 - q, 1.0 - p)
        out = a + b
    out = np.where(np.isnan(out), np.inf, out)
    return np.maximum(out, 0.0)


def _kl_invert(mean, eps, lower: bool, iters: int = 60) -> np.ndarray:
    """Solve ``kl(mean || p) = eps`` for ``p`` below (``lower``) or above ``mean``
    by bisection, vectorised.  Returns the *conservative* end of the final
    bracket: the bound is never tighter than the exact root.  ``eps`` that is
    NaN or negative (``delta`` not in ``(0, 1]``) gives NaN, not the mean."""
    mean = np.asarray(mean, dtype=np.float64)
    if np.any(mean < -1e-9) or np.any(mean > 1.0 + 1e-9):  # beyond rounding: not a mean of scores
        raise ValueError("mean must lie in [0, 1]")
    mean, eps = np.broadcast_arrays(np.clip(mean, 0.0, 1.0), np.asarray(eps, dtype=np.float64))
    valid = eps >= 0.0  # False for NaN as well
    if lower:
        lo, hi = np.zeros_like(mean), mean.copy()
        for _ in range(iters):
            mid = 0.5 * (lo + hi)
            inside = kl_bernoulli(mean, mid) <= eps  # mid still inside the confidence region
            hi = np.where(inside, mid, hi)
            lo = np.where(inside, lo, mid)
        return np.where(valid, lo, np.nan)  # lo is (just) outside the region: conservative
    lo, hi = mean.copy(), np.ones_like(mean)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        inside = kl_bernoulli(mean, mid) <= eps
        lo = np.where(inside, mid, lo)
        hi = np.where(inside, hi, mid)
    return np.where(valid, hi, np.nan)


def kl_lcb(mean, n, delta=None, *, log_delta=None) -> np.ndarray:
    """Chernoff--Hoeffding lower confidence bound in KL form.

    For independent ``X_i in [0, 1]`` with common mean ``theta`` (binary or
    not), Hoeffding (1963, Thm. 1) gives
    ``P(Xbar - theta >= t) <= exp(-n kl(theta + t || theta))``.  Inverting,

        L = inf { p <= Xbar : n * kl(Xbar || p) <= log(1 / delta) }

    satisfies ``P(theta < L) <= delta``.  At ``Xbar = 1`` this is
    ``delta ** (1 / n)``, the same value as Clopper--Pearson.  Pass
    ``log_delta`` instead of ``delta`` when ``delta`` would underflow.
    """
    if (delta is None) == (log_delta is None):
        raise ValueError("pass exactly one of delta and log_delta")
    ld = np.log(np.asarray(delta, dtype=np.float64)) if log_delta is None else np.asarray(
        log_delta, dtype=np.float64
    )
    n = np.asarray(n, dtype=np.float64)
    return _kl_invert(mean, -ld / n, lower=True)


def kl_ucb(mean, n, delta=None, *, log_delta=None) -> np.ndarray:
    """Upper counterpart of :func:`kl_lcb`: ``P(theta > U) <= delta``."""
    if (delta is None) == (log_delta is None):
        raise ValueError("pass exactly one of delta and log_delta")
    ld = np.log(np.asarray(delta, dtype=np.float64)) if log_delta is None else np.asarray(
        log_delta, dtype=np.float64
    )
    n = np.asarray(n, dtype=np.float64)
    return _kl_invert(mean, -ld / n, lower=False)


def perfect_score_lcb(n: int, alpha: float = 0.05, log_prior: float = 0.0) -> float:
    """What can be certified for a hypothesis that scored 1 on all ``n``
    instances, at level ``alpha * exp(log_prior)``: ``(alpha pi) ** (1 / n)``."""
    return float(math.exp((math.log(alpha) + log_prior) / n))


# --------------------------------------------------------------------------
# simultaneous (post-selection-valid) exact bounds
# --------------------------------------------------------------------------


def exact_union_lcb(
    S: np.ndarray,
    alpha: float = 0.05,
    family_size: Optional[int] = None,
    log_prior: Optional[np.ndarray] = None,
    method: str = "auto",
) -> np.ndarray:
    """Exact simultaneous lower bound over a pre-specified class.

    With probability at least ``1 - alpha``, ``theta(c) >= L(c)`` for *every*
    column ``c`` at once, hence for a column chosen by any rule whatsoever.

    Each column is bounded at level ``alpha * pi(c)``: uniform ``pi = 1 / M``
    by default (``M = family_size`` or the number of columns), or
    ``pi = exp(log_prior)`` for a prior fixed before seeing the data -- for
    example :func:`psf.bounds.size_stratified_log_prior`, under which a circuit
    of ``k`` out of ``N`` components pays ``log C(N, k)``.

    ``method``:
      ``"cp"``   Clopper--Pearson; requires binary scores.
      ``"kl"``   Chernoff--Hoeffding in KL form; any scores in ``[0, 1]``.
      ``"auto"`` ``"cp"`` when the scores are binary, else ``"kl"``.

    Unlike the empirical-Bernstein bounds of :mod:`psf.bounds` there is no
    additive ``7 log(2 / delta) / (3 (n - 1))`` term, which is what makes these
    bounds usable for near-perfect circuits and for very large classes.
    """
    S = np.asarray(S, dtype=np.float64)
    if S.ndim != 2:
        raise ValueError("S must be a 2-D score matrix (instances x hypotheses)")
    if np.any(S < 0) or np.any(S > 1):
        raise ValueError("scores must lie in [0, 1]")
    n, m = S.shape
    ld = _log_level(alpha, m, family_size, log_prior)
    binary = is_binary(S)
    if method == "auto":
        method = "cp" if binary else "kl"
    mean = S.mean(axis=0)
    if method == "kl":
        return kl_lcb(mean, n, log_delta=ld)
    if method != "cp":
        raise ValueError("method must be 'auto', 'cp' or 'kl'")
    if not binary:
        raise ValueError("Clopper-Pearson needs binary scores; use method='kl'")
    x = S.sum(axis=0)
    out = np.empty(m)
    tiny = ld < _LOG_DELTA_FLOOR
    if np.any(~tiny):
        out[~tiny] = clopper_pearson_lcb(x[~tiny], n, np.exp(ld[~tiny]))
    if np.any(tiny):  # delta underflows: the KL form is still valid
        out[tiny] = kl_lcb(mean[tiny], n, log_delta=ld[tiny])
    return out


def exact_union_ucb(
    S: np.ndarray,
    alpha: float = 0.05,
    family_size: Optional[int] = None,
    log_prior: Optional[np.ndarray] = None,
    method: str = "auto",
) -> np.ndarray:
    """Upper counterpart of :func:`exact_union_lcb` (simultaneous over the class)."""
    S = np.asarray(S, dtype=np.float64)
    if S.ndim != 2:
        raise ValueError("S must be a 2-D score matrix (instances x hypotheses)")
    if np.any(S < 0) or np.any(S > 1):
        raise ValueError("scores must lie in [0, 1]")
    n, m = S.shape
    ld = _log_level(alpha, m, family_size, log_prior)
    binary = is_binary(S)
    if method == "auto":
        method = "cp" if binary else "kl"
    mean = S.mean(axis=0)
    if method == "kl":
        return kl_ucb(mean, n, log_delta=ld)
    if method != "cp":
        raise ValueError("method must be 'auto', 'cp' or 'kl'")
    if not binary:
        raise ValueError("Clopper-Pearson needs binary scores; use method='kl'")
    x = S.sum(axis=0)
    out = np.empty(m)
    tiny = ld < _LOG_DELTA_FLOOR
    if np.any(~tiny):
        out[~tiny] = clopper_pearson_ucb(x[~tiny], n, np.exp(ld[~tiny]))
    if np.any(tiny):
        out[tiny] = kl_ucb(mean[tiny], n, log_delta=ld[tiny])
    return out


def exact_heldout_lcb(scores: np.ndarray, alpha: float = 0.05) -> float:
    """Exact bound for ONE hypothesis fixed independently of ``scores`` -- the
    right tool for a held-out set.  Clopper--Pearson for binary scores, the KL
    bound otherwise.  Unlike a ``t`` interval it does not collapse to the point
    estimate when every held-out instance is a success."""
    s = np.asarray(scores, dtype=np.float64)
    if s.ndim > 1 and s.size != max(s.shape):  # a matrix would be pooled into one long column
        raise ValueError("scores must hold ONE hypothesis: a vector or a single column")
    s = s.reshape(-1, 1)
    return float(exact_union_lcb(s, alpha=alpha, family_size=1)[0])


# --------------------------------------------------------------------------
# p-values for "faithfulness is at most tau"
# --------------------------------------------------------------------------


def binomial_pvalue(x, n, tau) -> np.ndarray:
    """Exact p-value for ``H0: theta <= tau`` from ``x`` successes out of ``n``:
    ``P(Binomial(n, tau) >= x)``."""
    x = np.asarray(x, dtype=np.float64)
    return stats.binom.sf(x - 1, n, tau)


def kl_pvalue(mean, n, tau) -> np.ndarray:
    """Chernoff--Hoeffding p-value for ``H0: theta <= tau`` from the mean of
    ``n`` independent scores in ``[0, 1]``: ``exp(-n kl(mean || tau))`` when
    ``mean > tau`` and 1 otherwise."""
    mean = np.asarray(mean, dtype=np.float64)
    if np.any(mean < 0) or np.any(mean > 1):  # kl would be inf and the p-value 0
        raise ValueError("mean must lie in [0, 1]")
    n = np.asarray(n, dtype=np.float64)
    p = np.exp(-n * kl_bernoulli(mean, tau))
    return np.where(mean > tau, np.minimum(p, 1.0), 1.0)


# --------------------------------------------------------------------------
# templates as the unit of replication
# --------------------------------------------------------------------------


def group_means(S: np.ndarray, groups: np.ndarray):
    """Per-group column means.

    Returns ``(M, counts, labels)`` with ``M`` of shape ``(G, m)``.
    """
    S = np.asarray(S, dtype=np.float64)
    if S.ndim == 1:
        S = S[:, None]
    groups = np.asarray(groups)
    if groups.shape[0] != S.shape[0]:
        raise ValueError("groups must have one entry per row of S")
    labels, inv = np.unique(groups, return_inverse=True)
    G = labels.size
    counts = np.bincount(inv, minlength=G).astype(np.float64)
    sums = np.zeros((G, S.shape[1]))
    np.add.at(sums, inv, S)
    return sums / counts[:, None], counts, labels


def template_lcb(
    S: np.ndarray,
    groups: np.ndarray,
    alpha: float = 0.05,
    family_size: Optional[int] = None,
    log_prior: Optional[np.ndarray] = None,
    method: str = "kl",
) -> np.ndarray:
    """Finite-sample lower bound on faithfulness over NEW templates.

    Model: templates are drawn i.i.d. from a population of templates, and the
    prompts of a template are drawn given the template.  The mean score of
    template ``g`` is then a random variable in ``[0, 1]`` whose expectation is
    ``theta_new(c)``, the faithfulness on a fresh template (each template
    weighted equally), and the ``G`` template means are independent.  Any
    bound for the mean of bounded i.i.d. variables therefore applies with
    ``n = G``.  No assumption is made about how scores vary across templates or
    about the number of prompts per template, which may differ as long as it
    does not depend on the scores.

    ``method``:
      ``"kl"``        Chernoff--Hoeffding (:func:`kl_lcb`).  Attains
                      :func:`template_ceiling` when every template is perfect.
      ``"hoeffding"`` plain Hoeffding.
      ``"bernstein"`` Maurer--Pontil empirical Bernstein; better when template
                      means are tightly clustered away from 1 and ``G`` is large.
      ``"best"``      the larger of ``"kl"`` and ``"bernstein"``, each at half
                      the error budget.
      ``"product"``   the product bound :func:`product_lcb`: never below
                      ``"kl"`` by more than its grid step, and the only one of
                      the three that gains from several prompts per template.

    The bound is simultaneous over the columns of ``S`` at level
    ``alpha * pi(c)``, as in :func:`exact_union_lcb`.
    """
    S = np.asarray(S, dtype=np.float64)
    if np.any(S < 0) or np.any(S > 1):
        raise ValueError("scores must lie in [0, 1]")
    M, _, _ = group_means(S, groups)
    G, m = M.shape
    if G < 2:
        raise ValueError("need at least two templates")
    ld = _log_level(alpha, m, family_size, log_prior)
    mean = M.mean(axis=0)
    if method == "kl":
        return kl_lcb(mean, G, log_delta=ld)
    if method == "product":
        return product_lcb(M, ld)
    if method == "hoeffding":
        return mean - np.sqrt(-ld / (2.0 * G))
    if method == "bernstein":
        L = math.log(2.0) - ld
        var = M.var(axis=0, ddof=1)
        return mean - np.sqrt(2.0 * var * L / G) - 7.0 * L / (3.0 * (G - 1))
    if method == "best":
        ld2 = ld - math.log(2.0)
        a = kl_lcb(mean, G, log_delta=ld2)
        L = math.log(2.0) - ld2
        var = M.var(axis=0, ddof=1)
        b = mean - np.sqrt(2.0 * var * L / G) - 7.0 * L / (3.0 * (G - 1))
        return np.maximum(a, b)
    raise ValueError("method must be 'kl', 'product', 'hoeffding', 'bernstein' or 'best'")


def _kl_first_argument_above(p: np.ndarray, eps: float, iters: int = 60) -> np.ndarray:
    """``q`` in ``(p, 1)`` with ``kl(q || p) = eps`` (needs ``eps < log(1/p)``)."""
    p = np.asarray(p, dtype=np.float64)
    lo, hi = p.copy(), np.ones_like(p)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        above = kl_bernoulli(mid, p) > eps
        hi = np.where(above, mid, hi)
        lo = np.where(above, lo, mid)
    return lo


def product_lcb(M: np.ndarray, log_delta, grid: int = 2000, chunk: int = 32) -> np.ndarray:
    """Product ("betting") lower bound for a common mean of bounded variables.

    ``M`` is ``(G, m)``: for each of ``m`` hypotheses, ``G`` observations in
    ``[0, 1]`` whose conditional means given the earlier ones all equal the
    unknown ``theta`` (independent template means are the case of interest).
    For a candidate value ``t`` and a number ``b(t) > 0`` fixed in advance,

        K(t) = prod_g (1 + b(t) M_g) / (1 + b(t) t) ** G

    has expectation at most one whenever ``theta <= t``, so by Markov's
    inequality ``K(t) >= 1/delta`` has probability at most ``delta`` there.
    The bound returned is the grid point just below the first grid value of
    ``t`` at which ``K(t) < 1/delta``.  It is valid for any grid: if the bound
    exceeds ``theta`` then ``K`` is at least ``1/delta`` at the first grid
    point at or above ``theta``, an event of probability at most ``delta``.

    With ``b(t)`` the Chernoff-optimal tilt for level ``delta`` the bound is,
    up to one grid step, never below the Chernoff--Hoeffding bound
    :func:`kl_lcb` computed from the mean of the ``G`` observations, equals
    ``delta ** (1/G)`` on all-ones data like it, and, unlike it, improves when
    the observations are themselves averages of several prompts.
    """
    M = np.asarray(M, dtype=np.float64)
    if M.ndim == 1:
        M = M[:, None]
    if np.any(M < 0) or np.any(M > 1):
        raise ValueError("observations must lie in [0, 1]")
    G, m = M.shape
    ld = np.broadcast_to(np.asarray(log_delta, dtype=np.float64), (m,))
    if np.any(~np.isfinite(ld)) or np.any(ld >= 0):
        raise ValueError("log_delta must be finite and negative")
    out = np.empty(m)
    for level in np.unique(ld):
        cols = np.flatnonzero(ld == level)
        cap = math.exp(level / G)  # delta ** (1/G): the most that G observations can certify
        t = cap * np.arange(1, grid) / grid  # interior grid points of (0, cap)
        q0 = np.minimum(_kl_first_argument_above(t, -level / G), 1.0 - 1e-12)
        b = np.maximum(q0 * (1.0 - t) / (t * (1.0 - q0)) - 1.0, 0.0)
        denom = G * np.log1p(b * t)
        for s in range(0, cols.size, chunk):
            cc = cols[s : s + chunk]
            logK = np.log1p(b[:, None, None] * M[None, :, cc]).sum(axis=1) - denom[:, None]
            fails = logK < -level  # K(t) < 1/delta: t cannot be ruled out
            first = np.where(fails.any(axis=0), fails.argmax(axis=0), grid - 1)
            out[cc] = np.where(first > 0, cap * (first) / grid, 0.0)  # t[first - 1] = cap * first / grid
    return out


def betting_lcb(Y: np.ndarray, log_delta, fractions=(0.125, 0.25, 0.5, 1.0), iters: int = 60) -> np.ndarray:
    """Lower bound for a common mean of bounded variables by a mixture of bets.

    ``Y`` is ``(G, m)`` with entries in ``[0, 1]`` whose conditional means given
    the earlier rows all equal the unknown ``theta`` (per column).  For a
    candidate value ``t`` and a fraction ``u`` of the largest admissible bet,

        K_u(t) = prod_g ( 1 + u (Y_g - t) / t ),      K(t) = mean_u K_u(t),

    has expectation at most one whenever ``theta <= t`` and is non-increasing
    in ``t``, so ``L = sup{t : K(t) >= 1/delta}`` satisfies
    ``P(theta < L) <= delta`` (Markov), and it is found by bisection.

    Compared with :func:`product_lcb`, whose single bet is tuned for the worst
    case, the mixture gains when the observations have small variance, as
    per-template differences between two similar circuits do, and loses a
    factor ``len(fractions) ** (1/G)`` on all-ones data.
    """
    Y = np.asarray(Y, dtype=np.float64)
    if Y.ndim == 1:
        Y = Y[:, None]
    if np.any(Y < 0) or np.any(Y > 1):
        raise ValueError("observations must lie in [0, 1]")
    G, m = Y.shape
    ld = np.broadcast_to(np.asarray(log_delta, dtype=np.float64), (m,))
    if np.any(~np.isfinite(ld)) or np.any(ld >= 0):
        raise ValueError("log_delta must be finite and negative")
    us = np.asarray(fractions, dtype=np.float64)
    if us.ndim != 1 or us.size == 0 or np.any(us <= 0) or np.any(us > 1):
        raise ValueError("fractions must lie in (0, 1]")

    def log_wealth(t: np.ndarray) -> np.ndarray:
        # (U, G, m) factors; a zero factor (u = 1 and Y_g = 0) gives -inf, as it should
        with np.errstate(divide="ignore"):
            f = np.log(1.0 + us[:, None, None] * (Y[None, :, :] - t[None, None, :]) / t[None, None, :])
        s = f.sum(axis=1)  # (U, m)
        top = s.max(axis=0)
        with np.errstate(invalid="ignore"):
            out = top + np.log(np.exp(s - top[None, :]).mean(axis=0))
        return np.where(np.isfinite(top), out, -np.inf)

    lo = np.zeros(m)  # K(t) -> infinity as t -> 0 unless a column is all zero
    hi = np.ones(m)
    all_zero = (Y.max(axis=0) == 0)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        ok = log_wealth(np.maximum(mid, 1e-300)) >= -ld
        lo = np.where(ok, mid, lo)
        hi = np.where(ok, hi, mid)
    return np.where(all_zero, 0.0, lo)


def template_ceiling_icc(G: int, k: int, icc_max: float, alpha: float = 0.05) -> float:
    """Ceiling on what all-success data can certify about new templates when
    the intra-template correlation is assumed to be at most ``icc_max``.

    With ``G`` templates, ``k`` prompts per template and binary scores, no
    deterministic procedure that is valid for every template law with
    intra-template correlation at most ``icc_max`` can report more than the
    root ``tau`` of

        ( p1 + (1 - p1) (tau (1 - icc_max)) ** k ) ** G = alpha,
        p1 = icc_max tau / (1 - tau (1 - icc_max)),

    on data in which every prompt succeeds.  ``icc_max = 1`` gives
    ``alpha ** (1/G)`` (:func:`template_ceiling`); ``icc_max = 0`` gives
    ``alpha ** (1/(G k))``, the value for independent prompts.  This is an
    upper bound on certificates, not a procedure.
    """
    if not 0.0 <= icc_max <= 1.0:
        raise ValueError("icc_max must lie in [0, 1]")
    if G < 1 or k < 1:
        raise ValueError("G and k must be positive")

    def all_success(tau: float) -> float:
        p1 = icc_max * tau / (1.0 - tau * (1.0 - icc_max)) if tau < 1.0 else 1.0
        return (p1 + (1.0 - p1) * (tau * (1.0 - icc_max)) ** k) ** G

    lo, hi = 0.0, 1.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if all_success(mid) > alpha:
            hi = mid
        else:
            lo = mid
    return float(lo)


def template_pvalue(S: np.ndarray, groups: np.ndarray, tau: float) -> np.ndarray:
    """Finite-sample p-value, per column, for ``H0: theta_new <= tau`` from the
    template means (Chernoff--Hoeffding, ``n = G``)."""
    S = np.asarray(S, dtype=np.float64)
    if np.any(S < 0) or np.any(S > 1):
        raise ValueError("scores must lie in [0, 1]")
    M, _, _ = group_means(S, groups)
    return kl_pvalue(M.mean(axis=0), M.shape[0], tau)


def template_ceiling(G: int, alpha: float = 0.05, family_size: int = 1) -> float:
    """The most that ``G`` templates can certify about new templates.

    Suppose a procedure returns a lower bound that is valid at level
    ``1 - alpha`` for *every* distribution over templates.  Then even when
    every prompt of every one of the ``G`` sampled templates is a success, the
    bound cannot exceed ``alpha ** (1 / G)``: a population in which a fraction
    ``1 - alpha ** (1 / G)`` of templates fail completely produces exactly that
    data with probability ``alpha``.  At ``alpha = 0.05`` the ceiling is about
    ``1 - 3 / G`` (the "rule of three").  The number of prompts per template
    does not appear.

    With ``family_size = m`` the function returns ``(alpha / m) ** (1 / G)``,
    the value certified by the union bound for a hypothesis that is perfect on
    every template after a search over ``m`` hypotheses on the same templates.
    """
    if G < 1:
        raise ValueError("G must be >= 1")
    return float(math.exp((math.log(alpha) - math.log(family_size)) / G))


def templates_needed(tau: float, alpha: float = 0.05, family_size: int = 1) -> int:
    """Smallest number of templates ``G`` for which a hypothesis that is perfect
    on all of them can be certified at ``theta_new >= tau`` (the inverse of
    :func:`template_ceiling`)."""
    if not 0.0 < tau < 1.0:
        raise ValueError("tau must lie in (0, 1)")
    return int(math.ceil((math.log(alpha) - math.log(family_size)) / math.log(tau) - 1e-12))


def icc_oneway(S: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """One-way ANOVA estimate of the intra-template correlation, per column.

    ``rho = (MSB - MSW) / (MSB + (k0 - 1) MSW)`` with ``k0`` the usual
    adjusted mean group size; clipped to ``[0, 1]``.  Columns with no variance
    return 0.
    """
    S = np.asarray(S, dtype=np.float64)
    if S.ndim == 1:
        S = S[:, None]
    M, counts, labels = group_means(S, groups)
    _, inv = np.unique(np.asarray(groups), return_inverse=True)
    n, G = S.shape[0], labels.size
    if G < 2 or n <= G:
        raise ValueError("need at least two templates and some replication within templates")
    grand = S.mean(axis=0)
    ssb = (counts[:, None] * (M - grand) ** 2).sum(axis=0)
    ssw = ((S - M[inv]) ** 2).sum(axis=0)
    msb, msw = ssb / (G - 1), ssw / (n - G)
    k0 = (n - (counts**2).sum() / n) / (G - 1)
    den = msb + (k0 - 1.0) * msw
    with np.errstate(divide="ignore", invalid="ignore"):
        rho = np.where(den > 0, (msb - msw) / den, 0.0)
    return np.clip(rho, 0.0, 1.0)


def design_effect(k: float, icc: float) -> float:
    """Kish's design effect ``1 + (k - 1) * icc`` for ``k`` prompts per template."""
    return float(1.0 + (k - 1.0) * icc)


def optimal_fills(cost_template: float, cost_prompt: float, icc: float) -> float:
    """Prompts per template that minimise the variance of the estimate of
    ``theta_new`` for a fixed budget, when a new template costs
    ``cost_template`` and each prompt costs ``cost_prompt`` (two-stage sampling;
    Cochran, 1977, Sec. 10.6):

        k* = sqrt( (cost_template / cost_prompt) * (1 - icc) / icc ).
    """
    if not 0.0 < icc < 1.0:
        raise ValueError("icc must lie strictly between 0 and 1")
    return float(math.sqrt((cost_template / cost_prompt) * (1.0 - icc) / icc))
