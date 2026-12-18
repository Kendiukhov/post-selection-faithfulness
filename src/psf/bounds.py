"""Confidence bounds for a *selected* hypothesis (library of the first version).

Status
------
An independent audit of the first version (2026-12-18) found several procedures
of this module to be numerically broken or statistically invalid.  They are
kept, with unchanged arithmetic, so that the stored results of the first
version can be reproduced.  Each states its defect at the top of its docstring
and emits :class:`KnownDefectWarning` when it is called:

* ``conditional_winner_lcb``, ``hybrid_winner_lcb``      broken (audit items B1-B3);
* ``cluster_bootstrap_max_lcb``                          under-covers (B5);
* ``multiplicity_factor``, ``effective_num_hypotheses``  not measures of
                                                         multiplicity (B8);
* ``split_lcb(method="normal")``                         invalid for scores near
                                                         0 or 1 (B4).

``naive_lcb`` is the deliberately invalid baseline; for scores near 0 or 1 it
also fails with no selection at all (B4).  The bootstrap band
(``bootstrap_max_lcb``) is asymptotic and has no finite-sample guarantee.  The
second version uses :mod:`psf.exact` (exact simultaneous, held-out and
template-level bounds) and :mod:`psf.identify` (confidence sets for the best
circuit of a class).  Every defect, its evidence and its replacement are listed
in ``CHANGELOG.md`` under "Corrections to the first version".

All estimators in this module operate on a **score matrix**

    S : array of shape (n, m)

where ``S[i, c]`` is the per-instance faithfulness score of circuit hypothesis
``c`` on evaluation instance ``i``.  Scores are assumed to lie in a known
bounded range ``[lo, hi]`` (default ``[0, 1]``).  The population quantity of
interest is

    theta(c) = E_P[ phi(c; Z) ]

and the empirical estimate is the column mean of ``S``.

The distinction that this module exists to make precise:

* ``naive_*``            -- marginal normal-theory bound for a *fixed,
                            pre-specified* c.  INVALID after selection, and
                            invalid without selection for scores near 0 or 1.
* ``union_*``            -- simultaneous over a pre-specified finite class C
                            (finite-sample, distribution-free).
* ``bootstrap_max_*``    -- simultaneous over C via the bootstrap
                            (asymptotic, adapts to correlation across C).
* ``split_*``            -- sample splitting; valid for arbitrary selection
                            when the held-out bound is finite-sample valid
                            (every ``method`` except ``"normal"``).
* ``conditional_*``,
  ``hybrid_*``           -- selective inference conditional on the argmax
                            event.  BROKEN (see above).

Every function returning a *lower confidence bound* (LCB) returns a value L
such that the advertised guarantee is ``P(theta >= L) >= 1 - alpha`` (one-sided).

References for the individual constructions are given in each docstring and
collected in the paper.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Callable, Literal, Optional, Sequence

import numpy as np
from scipy import stats
from scipy.special import log_ndtr

__all__ = [
    "KnownDefectWarning",
    "BoundResult",
    "column_stats",
    "naive_lcb",
    "hoeffding_lcb",
    "empirical_bernstein_lcb",
    "wsr_betting_lcb",
    "bootstrap_max_quantile",
    "bootstrap_max_lcb",
    "cluster_bootstrap_max_lcb",
    "split_lcb",
    "conditional_winner_lcb",
    "hybrid_winner_lcb",
    "effective_num_hypotheses",
    "multiplicity_factor",
    "occam_lcb",
    "union_lcb",
    "size_stratified_log_prior",
    "floored_bootstrap_lcb",
]


# --------------------------------------------------------------------------
# known defects of the first version
# --------------------------------------------------------------------------


class KnownDefectWarning(UserWarning):
    """A procedure of the first version that has a known defect was called.

    An independent audit of the first version (2026-12-18) found several of its
    procedures to be numerically broken or statistically invalid.  They are kept,
    with unchanged arithmetic, so that the stored results of the first version
    can be reproduced, and each emits this warning when it is called.  The
    defects, the evidence and the replacements are listed in ``CHANGELOG.md``
    under "Corrections to the first version"; the docstring of each procedure
    repeats its own entry.

    To silence the warning when the first version is reproduced on purpose::

        import warnings
        from psf import KnownDefectWarning

        warnings.simplefilter("ignore", KnownDefectWarning)
    """


_SEE_CHANGELOG = "See CHANGELOG.md, 'Corrections to the first version'."

_DEFECT_CONDITIONAL = (
    "conditional_winner_lcb is numerically broken (audit items B1, B2): it returns "
    "point - search_halfwidth whenever the standard error is below about 0.13, and it "
    "certifies a winner with zero sample variance at its point estimate. Use "
    "psf.exact.exact_union_lcb, psf.exact.exact_heldout_lcb or "
    "psf.identify.best_confidence_set."
)
_DEFECT_HYBRID = (
    "hybrid_winner_lcb is broken (audit items B1-B3): it returns the lower limit of a "
    "two-sided (1 - beta) bootstrap band, it certifies a winner with zero sample variance "
    "at its point estimate, and it is not the hybrid construction of Andrews, Kitagawa "
    "and McCloskey. Use psf.exact.exact_union_lcb, psf.exact.exact_heldout_lcb or "
    "psf.identify.best_confidence_set."
)
_DEFECT_CLUSTER = (
    "cluster_bootstrap_max_lcb under-covers for skewed scores (audit item B5): a wild "
    "cluster bootstrap with sign-symmetric multipliers cannot reproduce the dependence "
    "between the mean and its standard error (coverage 0.82 to 0.88 at theta = 0.9, "
    "nominal 0.95). Use psf.exact.template_lcb."
)
_DEFECT_KAPPA = (
    "multiplicity_factor: kappa is not a measure of multiplicity (audit item B8): when "
    "columns are near-degenerate the bootstrap critical value sits on a lattice set by "
    "those columns, and it is computed from one sample and one reference column. There is "
    "no replacement; psf.exact.exact_union_lcb states its price of multiplicity explicitly."
)
_DEFECT_MEFF = (
    "effective_num_hypotheses is not a valid summary of a hypothesis class (audit item "
    "B8): with near-degenerate columns it bears no relation to the number of hypotheses "
    "(2e5 to 1.1e8 for the 840 IOI circuits of the first version). There is no "
    "replacement; psf.exact.exact_union_lcb states its price of multiplicity explicitly."
)
_DEFECT_SPLIT_NORMAL = (
    "split_lcb(method='normal') is not valid for scores near 0 or 1 (audit item B4): a t "
    "interval on the held-out half has zero width when the held-out scores do not vary "
    "(stored coverage 0.16 to 0.87 on near-perfect circuits, nominal 0.95). Use "
    "method='exact' (psf.exact.exact_heldout_lcb)."
)


def _warn_known_defect(message: str, stacklevel: int = 3) -> None:
    """Emit :class:`KnownDefectWarning`.

    With the default ``stacklevel`` the warning is attributed to the caller of
    the public function that calls this helper.
    """
    warnings.warn(f"{message} {_SEE_CHANGELOG}", KnownDefectWarning, stacklevel=stacklevel)


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------


_TORCH_DEVICE = None


def _torch_device():
    """Return a torch device for bootstrap matmuls, or ``None`` to use numpy.

    The multiplier bootstrap is a single large mat-mul; on Apple silicon the
    default OpenBLAS build in many environments is capped to a few threads and
    is ~20x slower than the GPU.  Set ``PSF_BOOTSTRAP_BACKEND=numpy`` to force
    the numpy path (results are statistically identical; the random draws
    differ, which is why every experiment records its seed and backend).
    """
    global _TORCH_DEVICE
    import os

    if _TORCH_DEVICE is not None:
        return _TORCH_DEVICE if _TORCH_DEVICE != "cpu-numpy" else None
    backend = os.environ.get("PSF_BOOTSTRAP_BACKEND", "auto").lower()
    if backend == "numpy":
        _TORCH_DEVICE = "cpu-numpy"
        return None
    try:
        import torch

        if torch.cuda.is_available():
            _TORCH_DEVICE = torch.device("cuda")
        elif torch.backends.mps.is_available():
            _TORCH_DEVICE = torch.device("mps")
        else:
            _TORCH_DEVICE = "cpu-numpy"
            return None
    except Exception:  # pragma: no cover
        _TORCH_DEVICE = "cpu-numpy"
        return None
    return _TORCH_DEVICE


def _max_multiplier_draws(
    E: np.ndarray,
    n_boot: int,
    multiplier: str,
    seed: int,
    two_sided: bool,
    batch: int,
) -> np.ndarray:
    """Draw ``n_boot`` copies of ``max_c sum_i xi_i E[i, c]``."""
    n, m = E.shape
    dev = _torch_device()
    if dev is not None:
        import torch

        # Draw the multipliers on the accelerator: generating them on the CPU and
        # copying costs ~25x more than the mat-mul they feed.
        try:
            g = torch.Generator(device=dev)
            g.manual_seed(int(seed))
            gdev = dev
        except (RuntimeError, TypeError):  # pragma: no cover - older torch
            g = torch.Generator(device="cpu").manual_seed(int(seed))
            gdev = torch.device("cpu")
        Et = torch.from_numpy(np.ascontiguousarray(E, dtype=np.float32)).to(dev)
        out = torch.empty(n_boot, dtype=torch.float32, device=dev)
        done = 0
        while done < n_boot:
            b = min(batch, n_boot - done)
            if multiplier == "gaussian":
                xi = torch.randn(b, n, generator=g, device=gdev)
            elif multiplier == "rademacher":
                xi = torch.randint(0, 2, (b, n), generator=g, device=gdev).float() * 2.0 - 1.0
            elif multiplier == "mammen":
                p = (np.sqrt(5.0) + 1.0) / (2.0 * np.sqrt(5.0))
                a = -(np.sqrt(5.0) - 1.0) / 2.0
                bb = (np.sqrt(5.0) + 1.0) / 2.0
                u = torch.rand(b, n, generator=g, device=gdev)
                xi = torch.where(
                    u < p,
                    torch.tensor(a, device=gdev),
                    torch.tensor(bb, device=gdev),
                ).float()
            else:  # pragma: no cover
                raise ValueError(multiplier)
            Z = xi.to(dev) @ Et
            if two_sided:
                Z = Z.abs()
            out[done : done + b] = Z.max(dim=1).values
            done += b
        return out.cpu().numpy().astype(np.float64)

    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot)
    Ef = np.ascontiguousarray(E, dtype=np.float32)
    done = 0
    while done < n_boot:
        b = min(batch, n_boot - done)
        if multiplier == "gaussian":
            xi = rng.standard_normal((b, n), dtype=np.float32)
        elif multiplier == "rademacher":
            xi = rng.integers(0, 2, size=(b, n)).astype(np.float32) * 2.0 - 1.0
        elif multiplier == "mammen":
            p = (np.sqrt(5.0) + 1.0) / (2.0 * np.sqrt(5.0))
            a = -(np.sqrt(5.0) - 1.0) / 2.0
            bb = (np.sqrt(5.0) + 1.0) / 2.0
            u = rng.random((b, n), dtype=np.float32)
            xi = np.where(u < p, a, bb).astype(np.float32)
        else:  # pragma: no cover
            raise ValueError(multiplier)
        Z = xi @ Ef
        draws[done : done + b] = np.max(np.abs(Z), axis=1) if two_sided else np.max(Z, axis=1)
        done += b
    return draws


@dataclass
class BoundResult:
    """Container for a lower confidence bound on a (possibly selected) column."""

    lcb: np.ndarray  # (m,) simultaneous lower bounds, or (1,) for a single column
    selected: int  # index of the reported hypothesis
    lcb_selected: float  # lower bound for the reported hypothesis
    point: float  # point estimate used for the report
    method: str
    alpha: float
    extra: dict

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"BoundResult(method={self.method!r}, selected={self.selected}, "
            f"point={self.point:.4f}, lcb={self.lcb_selected:.4f}, alpha={self.alpha})"
        )


def column_stats(S: np.ndarray, ddof: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Return (mean, unbiased sample variance) for each column of ``S``."""
    S = np.asarray(S, dtype=np.float64)
    mean = S.mean(axis=0)
    var = S.var(axis=0, ddof=ddof)
    return mean, var


def _rescale(S: np.ndarray, lo: float, hi: float) -> np.ndarray:
    if lo == 0.0 and hi == 1.0:
        return np.asarray(S, dtype=np.float64)
    rng = hi - lo
    if rng <= 0:
        raise ValueError("hi must be > lo")
    return (np.asarray(S, dtype=np.float64) - lo) / rng


# --------------------------------------------------------------------------
# marginal (invalid after selection) -- included as the "what people do" baseline
# --------------------------------------------------------------------------


def naive_lcb(S: np.ndarray, alpha: float = 0.05, use_t: bool = True) -> np.ndarray:
    """Marginal one-sided normal/t lower bound, column-wise: the baseline, not a
    valid bound.

    This is the bound implicitly used when a paper reports
    ``score +/- 1.96 * sem`` for the circuit it just searched for.  It fails in
    two separate ways, which the first version did not separate (audit item B4):

    * after selection, because it ignores the search;
    * for a binary score close to 0 or 1, even for a hypothesis fixed in advance
      and with no selection at all.  A column that does not vary on the sample
      gets a zero-width interval, and the normal approximation is poor near the
      boundary.  For a fixed Bernoulli score with ``theta = 0.9978`` (the best
      circuit of the cached IOI matrix) the exact coverage of this bound at
      ``alpha = 0.05`` is 0.42, 0.89 and 0.81 at ``n`` = 250, 1000 and 2000; the
      audit measured 0.428, 0.888 and 0.797 on the cached matrix, against 1.000,
      1.000 and 0.986 for the Clopper--Pearson bound.

    The first paper's headline "59% coverage" at the selected IOI circuit is
    therefore mostly the second failure, not the first (see ``CHANGELOG.md``).
    For a hypothesis fixed in advance use :func:`psf.exact.exact_heldout_lcb`;
    after selection use :func:`psf.exact.exact_union_lcb`.

    No :class:`KnownDefectWarning` is emitted: the function is kept as the
    baseline that both versions compare against, and it is used as such by the
    second version's re-analysis (``experiments/selection_cached.py``).
    """
    S = np.asarray(S, dtype=np.float64)
    n = S.shape[0]
    mean, var = column_stats(S)
    se = np.sqrt(np.maximum(var, 0.0) / n)
    q = stats.t.ppf(1 - alpha, df=n - 1) if use_t else stats.norm.ppf(1 - alpha)
    return mean - q * se


# --------------------------------------------------------------------------
# finite-sample simultaneous bounds (union bound over a pre-specified class)
# --------------------------------------------------------------------------


def hoeffding_lcb(
    S: np.ndarray,
    alpha: float = 0.05,
    family_size: Optional[int] = None,
    lo: float = 0.0,
    hi: float = 1.0,
) -> np.ndarray:
    """Hoeffding + Bonferroni lower bound, simultaneous over ``family_size``
    hypotheses.

    With probability at least ``1 - alpha``, ``theta(c) >= L(c)`` for *every*
    ``c`` in the pre-specified class, hence for any data-dependent selection.

    ``family_size`` defaults to the number of columns of ``S``; pass a larger
    value when ``S`` holds only a subset of the class that was searched.
    """
    X = _rescale(S, lo, hi)
    n, m = X.shape
    M = m if family_size is None else int(family_size)
    delta = alpha / M
    rad = np.sqrt(np.log(1.0 / delta) / (2.0 * n))
    return lo + (hi - lo) * (X.mean(axis=0) - rad)


def empirical_bernstein_lcb(
    S: np.ndarray,
    alpha: float = 0.05,
    family_size: Optional[int] = None,
    lo: float = 0.0,
    hi: float = 1.0,
) -> np.ndarray:
    """Maurer--Pontil empirical Bernstein + Bonferroni.

    For i.i.d. ``X_i in [0, 1]``, Maurer and Pontil (2009, Thm. 4) give, with
    probability at least ``1 - delta``,

        E[X] >= Xbar - sqrt(2 V_n log(2/delta) / n) - 7 log(2/delta) / (3(n-1))

    where ``V_n`` is the unbiased sample variance.  Setting
    ``delta = alpha / |C|`` yields a bound simultaneous over the class, and
    therefore valid post-selection.

    Because faithfulness scores are often near 0 or 1 (small variance), this is
    typically far tighter than Hoeffding.
    """
    X = _rescale(S, lo, hi)
    n, m = X.shape
    if n < 2:
        raise ValueError("empirical Bernstein needs n >= 2")
    M = m if family_size is None else int(family_size)
    delta = alpha / M
    L = np.log(2.0 / delta)
    mean, var = column_stats(X)
    rad = np.sqrt(2.0 * np.maximum(var, 0.0) * L / n) + 7.0 * L / (3.0 * (n - 1))
    return lo + (hi - lo) * (mean - rad)


def occam_lcb(
    S: np.ndarray,
    log_prior: np.ndarray,
    alpha: float = 0.05,
    lo: float = 0.0,
    hi: float = 1.0,
) -> np.ndarray:
    """Prior-weighted (Occam) simultaneous bound.

    Given any probability distribution ``pi`` over the hypothesis class that is
    fixed before seeing the data, applying the empirical-Bernstein bound to
    hypothesis ``c`` at level ``alpha * pi(c)`` and taking a union gives a bound
    that holds simultaneously over the *whole* class, however large:

        theta(c) >= thetahat(c) - sqrt(2 V(c) L_c / n) - 7 L_c / (3(n-1)),
        L_c = log(2 / (alpha pi(c))).

    This is the practical tool for classes such as "all subsets of the 144
    attention heads of GPT-2 small", where a flat union bound is impossible.
    With the natural size-stratified prior it also makes precise a familiar
    intuition: *small circuits are cheaper to certify than large ones*, because
    there are fewer of them.

    ``log_prior`` must satisfy ``logsumexp(log_prior) <= 0``.
    """
    X = _rescale(S, lo, hi)
    n, m = X.shape
    lp = np.asarray(log_prior, dtype=np.float64)
    if lp.shape[0] != m:
        raise ValueError("log_prior must have one entry per column")
    tot = float(np.log(np.sum(np.exp(lp - lp.max()))) + lp.max())
    if tot > 1e-8:
        raise ValueError(f"prior does not sum to <= 1 (logsumexp = {tot:.4f})")
    L = np.log(2.0 / alpha) - lp
    mean, var = column_stats(X)
    rad = np.sqrt(2.0 * np.maximum(var, 0.0) * L / n) + 7.0 * L / (3.0 * (n - 1))
    return lo + (hi - lo) * (mean - rad)


def size_stratified_log_prior(sizes: np.ndarray, n_components: int) -> np.ndarray:
    """Log of the prior ``pi(c) = 1/(N+1) * 1/binom(N, |c|)`` over all subsets of
    ``n_components`` components, restricted to the columns actually evaluated.

    The returned vector is a valid (sub-probability) log-prior over the columns
    because distinct columns are distinct subsets.
    """
    from scipy.special import gammaln

    sizes = np.asarray(sizes, dtype=np.int64)
    N = int(n_components)
    log_binom = gammaln(N + 1) - gammaln(sizes + 1) - gammaln(N - sizes + 1)
    return -np.log(N + 1) - log_binom


def union_lcb(
    S: np.ndarray,
    alpha: float = 0.05,
    family_size: Optional[int] = None,
    lo: float = 0.0,
    hi: float = 1.0,
) -> np.ndarray:
    """Best of Hoeffding and empirical Bernstein, each run at level
    ``alpha / 2`` so that their maximum is still a valid ``1 - alpha`` bound.

    Neither ingredient dominates: Hoeffding is better when scores sit near the
    middle of their range, empirical Bernstein when they concentrate near an
    endpoint (which is the common case for a *faithful* circuit).  Splitting
    the error budget costs only ``log 2`` and removes the need to guess.
    """
    a = hoeffding_lcb(S, alpha / 2, family_size, lo, hi)
    b = empirical_bernstein_lcb(S, alpha / 2, family_size, lo, hi)
    return np.maximum(a, b)


def wsr_betting_lcb(
    S: np.ndarray,
    alpha: float = 0.05,
    family_size: Optional[int] = None,
    lo: float = 0.0,
    hi: float = 1.0,
    grid: int = 400,
    n_perm: int = 1,
    seed: int = 0,
) -> np.ndarray:
    """Waudby-Smith & Ramdas (2024) predictable-plug-in empirical-Bernstein
    confidence *sequence*, evaluated at time ``n`` and Bonferroni-corrected.

    Included because for bounded scores concentrated near an endpoint the
    betting bound can dominate Maurer--Pontil at small ``n``.  This is a
    finite-sample, distribution-free bound.

    ``n_perm``: with ``n_perm == 1`` (default) the rows are used in the order
    given; with ``n_perm > 1`` they are put in ONE random order drawn from
    ``seed``.  Despite the name, nothing is averaged over orderings.  (The
    docstring of the first version described an average and a minimum over
    orderings, neither of which the code computes; audit item B12.)

    The bound is searched on a grid of ``grid`` candidate means and the largest
    rejected grid point is returned, so it is conservative by at most one grid
    step.  The first version returned the smallest candidate that was not
    rejected and was therefore too large by up to one grid step (audit item
    B12: +0.0009 at ``grid = 400``, +0.013 at ``grid = 50``).
    """
    X = _rescale(S, lo, hi)
    n, m = X.shape
    M = m if family_size is None else int(family_size)
    delta = alpha / M
    log_thresh = np.log(1.0 / delta)

    rng = np.random.default_rng(seed)
    order = rng.permutation(n) if n_perm > 1 else np.arange(n)
    Xo = X[order]

    mus = np.linspace(0.0, 1.0, grid)
    out = np.empty(m)
    # running estimates for the predictable plug-in
    idx = np.arange(1, n + 1)[:, None]
    cum = np.cumsum(Xo, axis=0)
    mu_hat = (0.5 + cum) / (1.0 + idx)  # shape (n, m); mean of first t obs
    mu_hat_prev = np.vstack([np.full((1, m), 0.5), mu_hat[:-1]])
    sq = np.cumsum((Xo - mu_hat_prev) ** 2, axis=0)
    sigma_hat = np.sqrt((0.25 + sq) / (1.0 + idx))
    sigma_prev = np.vstack([np.full((1, m), 0.5), sigma_hat[:-1]])

    for j in range(m):
        x = Xo[:, j]
        sp = sigma_prev[:, j]
        lam = np.minimum(
            np.sqrt(2.0 * log_thresh / (np.maximum(sp, 1e-8) ** 2 * n * np.log(1 + n))),
            0.75,
        )
        # capital process for each candidate mu
        # K_t(mu) = sum_{i<=t} log(1 + lam_i (x_i - mu))
        ok = np.ones(grid, dtype=bool)
        for gi, mu in enumerate(mus):
            terms = 1.0 + lam * (x - mu)
            if np.any(terms <= 0):
                ok[gi] = False
                continue
            K = np.cumsum(np.log(terms))
            if np.max(K) >= log_thresh:
                ok[gi] = False
        valid = mus[ok]
        # The smallest grid point that is not rejected lies ABOVE the true
        # boundary of the confidence set, so reporting it would overstate the
        # bound by up to one grid step.  Step down to the largest rejected grid
        # point below it, which is a valid (slightly conservative) lower bound.
        if valid.size:
            k = int(np.argmax(ok))  # index of the first non-rejected grid point
            out[j] = mus[k - 1] if k > 0 else 0.0
        else:
            out[j] = mus[-1]
    return lo + (hi - lo) * out


# --------------------------------------------------------------------------
# multiplier bootstrap simultaneous band  (main proposal)
# --------------------------------------------------------------------------


def _bootstrap_t_draws(
    S: np.ndarray,
    n_boot: int,
    seed: int,
    batch: int = 1024,
    var_floor: float = 1.0,
    ref_col: Optional[int] = None,
    two_sided: bool = False,
) -> np.ndarray:
    """Draws of ``max_c sqrt(n) (thetahat*(c) - thetahat(c)) / sigmahat*(c)``.

    The *variance is recomputed inside every bootstrap replicate*.  This matters:
    for the binary scores that dominate interpretability (interchange accuracy,
    behavioural agreement), the sample mean and the sample standard deviation are
    strongly dependent --- for a score above ``1/2``, an upward deviation of the
    mean comes with a *smaller* standard deviation --- so the studentised maximum
    has a heavier upper tail than a bootstrap that holds ``sigmahat`` fixed can
    reproduce.  Empirically, holding it fixed costs several points of coverage at
    ``n`` in the hundreds; recomputing it restores the nominal level (see
    ``tests/test_bounds.py``).

    The weights are Efron's multinomial resampling weights, so this is exactly
    the *empirical bootstrap* whose validity for studentised high-dimensional
    maxima is established by Chernozhukov, Chetverikov and Kato (2019, Thm. 4.3).
    """
    X = np.asarray(S, dtype=np.float64)
    n, m = X.shape
    mean = X.mean(axis=0)
    # Floor the studentising standard deviation at n^{-1/2}, in the observed
    # statistic and in every replicate alike.  Without a floor a hypothesis that
    # happens to score perfectly on every sampled instance has sigmahat = 0 and
    # would be certified at its point estimate; with this floor its interval has
    # width qhat/n, which is the order of the exact "rule of three" bound.
    floor = var_floor / n
    dev = _torch_device()

    if dev is not None:
        import torch

        try:
            g = torch.Generator(device=dev)
            g.manual_seed(int(seed))
            gdev = dev
        except (RuntimeError, TypeError):  # pragma: no cover
            g = torch.Generator(device="cpu").manual_seed(int(seed))
            gdev = torch.device("cpu")
        A = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32)).to(dev)
        A2 = A * A
        mu = torch.from_numpy(mean.astype(np.float32)).to(dev)
        out = torch.empty(n_boot, dtype=torch.float32, device=dev)
        ref = torch.empty(n_boot, dtype=torch.float32, device=dev)
        done = 0
        while done < n_boot:
            b = min(batch, n_boot - done)
            idx = torch.randint(0, n, (b, n), generator=g, device=gdev)
            w = torch.zeros(b, n, device=gdev)
            w.scatter_add_(1, idx, torch.ones(b, n, device=gdev))
            w = w.to(dev)  # Efron multinomial resampling weights
            ws = w.sum(dim=1, keepdim=True)
            s1 = w @ A
            s2 = w @ A2
            th = s1 / ws
            var = (s2 / ws - th * th) * (ws / (ws - 1.0))
            sd = var.clamp_min(floor).sqrt()
            stat = np.sqrt(n) * (th - mu[None, :]) / sd
            out[done : done + b] = (stat.abs() if two_sided else stat).max(dim=1).values
            if ref_col is not None:
                ref[done : done + b] = stat[:, ref_col]
            done += b
        if ref_col is not None:
            return out.cpu().numpy().astype(np.float64), ref.cpu().numpy().astype(np.float64)
        return out.cpu().numpy().astype(np.float64)

    rng = np.random.default_rng(seed)
    A = np.ascontiguousarray(X, dtype=np.float32)
    A2 = A * A
    draws = np.empty(n_boot)
    refd = np.empty(n_boot)
    done = 0
    while done < n_boot:
        b = min(batch, n_boot - done)
        w = rng.multinomial(n, np.full(n, 1.0 / n), size=b).astype(np.float32)
        ws = w.sum(axis=1, keepdims=True)
        th = (w @ A) / ws
        var = ((w @ A2) / ws - th * th) * (ws / (ws - 1.0))
        sd = np.sqrt(np.maximum(var, floor))
        stat = np.sqrt(n) * (th - mean[None, :]) / sd
        draws[done : done + b] = np.max(np.abs(stat) if two_sided else stat, axis=1)
        if ref_col is not None:
            refd[done : done + b] = stat[:, ref_col]
        done += b
    if ref_col is not None:
        return draws, refd
    return draws


def bootstrap_max_quantile(
    S: np.ndarray,
    alpha: float = 0.05,
    n_boot: int = 2000,
    studentize: bool = True,
    multiplier: Literal["gaussian", "rademacher", "mammen"] = "gaussian",
    seed: int = 0,
    two_sided: bool = False,
    var_floor: float = 1.0,
    batch: int = 4096,
    recompute_variance: bool = True,
) -> tuple[float, np.ndarray]:
    """Multiplier-bootstrap critical value for the max of the studentized
    empirical process over the hypothesis class.

    Let ``e_i(c) = phi(c; Z_i) - thetahat(c)``.  We approximate the
    ``1 - alpha`` quantile of ``max_c sqrt(n) (thetahat(c) - theta(c)) /
    sigmahat(c)`` by the conditional quantile of

        T* = max_c  ( sum_i xi_i e_i(c) ) / ( sqrt(n) sigmahat(c) ),
        xi_i i.i.d. mean-0 variance-1 multipliers.

    Validity in high dimensions (``m`` may greatly exceed ``n``) follows from
    the Gaussian-approximation / multiplier-bootstrap theory of Chernozhukov,
    Chetverikov and Kato (2013, 2017).

    Limits of that statement (audit items B8, B13).  The guarantee is
    asymptotic.  When the class contains near-degenerate columns (binary scores
    with a handful of failures) the floored statistic takes values on a lattice
    and the cited Gaussian approximation does not apply: on one IOI sample
    (n = 1000, 840 circuits) the 0.95 quantile was exactly 5.0000.  Measured
    coverage of the band was at or above nominal there (0.977 to 0.994), but
    nothing guarantees it; :func:`psf.exact.exact_union_lcb` is exact.
    ``var_floor`` is an absolute floor, ``var_floor / n`` on the variance, and
    presumes scores in ``[0, 1]``: for scores in ``[lo, hi]`` rescale them first
    or pass ``var_floor=(hi - lo) ** 2``.

    Returns ``(qhat, boot_draws)``.
    """
    X = np.asarray(S, dtype=np.float64)
    n, m = X.shape
    if studentize and recompute_variance:
        draws = _bootstrap_t_draws(
            X, n_boot, seed, batch=min(batch, 1024), var_floor=var_floor,
            two_sided=two_sided,
        )
        return float(np.quantile(draws, 1 - alpha)), draws
    mean, var = column_stats(X)
    sd = np.sqrt(np.maximum(var, var_floor / n)) if studentize else np.ones(m)
    E = (X - mean) / (np.sqrt(n) * sd)  # (n, m)
    draws = _max_multiplier_draws(E, n_boot, multiplier, seed, two_sided, batch)
    qhat = float(np.quantile(draws, 1 - alpha))
    return qhat, draws


def bootstrap_max_lcb(
    S: np.ndarray,
    alpha: float = 0.05,
    n_boot: int = 2000,
    studentize: bool = True,
    multiplier: str = "gaussian",
    seed: int = 0,
    var_floor: float = 1.0,
    return_q: bool = False,
    recompute_variance: bool = True,
):
    """Simultaneous one-sided lower band ``L(c) = thetahat(c) - qhat *
    sigmahat(c) / sqrt(n)`` valid for all ``c`` in the class at once.

    Because the band covers every column simultaneously, it remains valid for a
    column chosen by *any* rule that uses the same data (argmax, greedy search,
    eyeballing a plot, a Pareto frontier, ...).

    The guarantee is asymptotic, and the floor ``var_floor / n`` presumes scores
    in ``[0, 1]``; see :func:`bootstrap_max_quantile` for both limits (audit
    items B8, B13).  For a finite-sample guarantee use
    :func:`psf.exact.exact_union_lcb`.
    """
    X = np.asarray(S, dtype=np.float64)
    n, m = X.shape
    mean, var = column_stats(X)
    sd = np.sqrt(np.maximum(var, var_floor / n)) if studentize else np.ones(m)
    qhat, _ = bootstrap_max_quantile(
        X, alpha=alpha, n_boot=n_boot, studentize=studentize,
        multiplier=multiplier, seed=seed, var_floor=var_floor,
        recompute_variance=recompute_variance,
    )
    lcb = mean - qhat * sd / np.sqrt(n)
    if return_q:
        return lcb, qhat
    return lcb


def _wild_cluster_t_draws(
    Cs: np.ndarray,
    ng: np.ndarray,
    n: int,
    n_boot: int,
    multiplier: str,
    seed: int,
    se_floor: float,
    batch: int = 256,
) -> np.ndarray:
    """Wild cluster bootstrap-*t* draws of the studentised mean deviation.

    ``Cs[g, c]`` is the sum of the residuals of cluster ``g`` for hypothesis
    ``c``.  Multiplying cluster ``g``'s residuals by a sign ``xi_g`` gives a
    bootstrap sample whose mean deviates by ``D = sum_g xi_g Cs[g] / n``; its
    *recomputed* cluster-robust standard error is

        se*(c)^2 = sum_g ( xi_g Cs[g, c] - n_g D(c) )^2 / n^2 ,

    which is what Cameron, Gelbach and Miller (2008) prescribe -- the variance
    estimate must be recomputed in every replicate, not held fixed.

    KNOWN DEFECT (audit item B5): recomputing the standard error does not help
    here.  Both multipliers are symmetric about zero, so ``xi -> -xi`` flips the
    sign of ``D`` and leaves ``se*`` unchanged: for every column the bootstrap
    law of ``D / se*`` is symmetric and cannot reproduce the skewness of the
    studentised mean of a binary score.  See :func:`cluster_bootstrap_max_lcb`.
    """
    G, m = Cs.shape
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot)
    Cs32 = np.ascontiguousarray(Cs, dtype=np.float64)
    done = 0
    while done < n_boot:
        b = min(batch, n_boot - done)
        if multiplier == "rademacher":
            xi = rng.integers(0, 2, size=(b, G)).astype(np.float64) * 2.0 - 1.0
        elif multiplier == "gaussian":
            xi = rng.standard_normal((b, G))
        else:  # pragma: no cover
            raise ValueError(multiplier)
        D = (xi @ Cs32) / n  # (b, m)
        T = xi[:, :, None] * Cs32[None, :, :]  # (b, G, m)
        R = T - ng[None, :, None] * D[:, None, :]
        se = np.maximum(np.sqrt((R ** 2).sum(axis=1) / (n ** 2)), se_floor)
        draws[done : done + b] = np.max(D / se, axis=1)
        done += b
    return draws


def floored_bootstrap_lcb(
    S: np.ndarray,
    alpha: float = 0.05,
    family_size: Optional[int] = None,
    n_boot: int = 2000,
    seed: int = 0,
    lo: float = 0.0,
    hi: float = 1.0,
    var_floor: float = 1.0,
    return_q: bool = False,
):
    """Bootstrap band where it is valid, finite-sample bound where it is not.

    The bootstrap band is asymptotic and it degenerates in one specific place: a
    hypothesis that scores perfectly on every *sampled* instance has zero sample
    variance, and no resampling of those instances can discover that its
    population value is below one.  We therefore use the (finite-sample) union
    bound for exactly those columns and the bootstrap band for the rest, each at
    level ``alpha / 2``.  Both ingredients are simultaneous over the whole class,
    so a union bound over their two failure events makes the combination valid at
    level ``alpha`` for any data-dependent choice between them -- including this
    one.  The first version recommended it as the default when the class may
    contain hypotheses that are perfect on the sample; the bootstrap part
    remains asymptotic (see :func:`bootstrap_max_quantile`), and
    :func:`psf.exact.exact_union_lcb` is exact and tighter for such hypotheses.

    Scores in a range ``[lo, hi]`` other than ``[0, 1]`` are rescaled to the
    unit interval before either ingredient is computed and the bound is mapped
    back, so that the floor ``var_floor / n`` and the degeneracy test refer to
    the score range.  In the first version the bootstrap part ignored ``lo`` and
    ``hi`` (audit item B13).  Results for the default range ``[0, 1]``, the
    only one the first version's experiments used, are unchanged.
    """
    X = _rescale(S, lo, hi)
    n, _ = X.shape
    var = X.var(axis=0, ddof=1)
    lb, q = bootstrap_max_lcb(
        X, alpha / 2, n_boot=n_boot, seed=seed, var_floor=var_floor, return_q=True
    )
    ub = union_lcb(X, alpha / 2, family_size)
    degenerate = var <= var_floor / n
    out = np.where(degenerate, ub, lb)
    if not (lo == 0.0 and hi == 1.0):
        out = lo + (hi - lo) * out
    return (out, q) if return_q else out


def cluster_bootstrap_max_lcb(
    S: np.ndarray,
    clusters: Sequence[int],
    alpha: float = 0.05,
    n_boot: int = 2000,
    multiplier: str = "rademacher",
    seed: int = 0,
    small_g_correction: bool = True,
    var_floor: float = 1.0,
    return_q: bool = False,
):
    """KNOWN DEFECT (audit item B5): under-covers for skewed scores; do not use
    for a claim about new templates.

    A wild cluster bootstrap with sign-symmetric multipliers (Rademacher by
    default; the Gaussian option is symmetric as well) cannot reproduce the
    dependence between the mean and the standard error of a skewed score: for
    balanced clusters the recomputed standard error is an even function of the
    bootstrap deviation, ``se*^2 = se^2 - D^2 / G``.  This is the failure that
    the first version itself documents for the fixed-variance i.i.d. bootstrap.
    The function is kept, with unchanged arithmetic, only so that the stored
    results of the first version can be reproduced, and it emits
    :class:`KnownDefectWarning` on every call.

    Evidence.  On the first paper's own design (binary scores, intra-cluster
    correlation 0.5, 40 instances per cluster, 30 hypotheses, arg-max
    selection, 400 replications) coverage at a nominal 0.95 was 0.823, 0.833
    and 0.875 for ``G`` = 15, 25 and 50 clusters at ``theta = 0.9``, and 0.925
    to 0.940 at ``theta = 0.7``; a pairs cluster bootstrap-*t* covered 0.953 to
    0.978.  The stored synthetic study (``theta = 0.7``) has 0.910 to 0.957.
    Two further choices are ad hoc: the critical value is inflated by the ratio
    of the ``t_{G-1}`` to the normal quantile, and the standard error is
    floored at ``1 / n`` whatever the number of clusters.  The floor has a
    checkable consequence: a hypothesis that is perfect on every sampled
    instance is certified at about ``1 - qhat / n`` (0.997 for 30 templates and
    1,020 prompts), above the most that ``G`` templates can certify for any
    valid procedure, ``alpha ** (1 / G)`` (0.905 for 30 templates;
    :func:`psf.exact.template_ceiling`).

    Replacement: :func:`psf.exact.template_lcb`, a finite-sample bound in which
    the template means are the independent observations.

    What the code computes.  Intervention instances in mechanistic
    interpretability are rarely i.i.d.: the standard IOI dataset, for example,
    is generated from a handful of sentence templates.  If the target
    population is "new templates" rather than "new fills of these templates",
    the unit of resampling must be the cluster.  The code draws multipliers at
    the cluster level (the wild cluster bootstrap of Cameron, Gelbach and
    Miller, 2008), recomputes the cluster-robust standard error in every
    replicate, and, when ``small_g_correction`` is set, inflates the critical
    value by the ratio of the ``t_{G-1}`` to the normal quantile.  ``var_floor``
    is absolute and presumes scores in ``[0, 1]`` (audit item B13).
    """
    _warn_known_defect(_DEFECT_CLUSTER)
    X = np.asarray(S, dtype=np.float64)
    n, m = X.shape
    cl = np.asarray(clusters)
    uniq, inv = np.unique(cl, return_inverse=True)
    G = uniq.size
    mean = X.mean(axis=0)
    R = X - mean  # residuals (n, m)

    # cluster sums of residuals: (G, m)
    Cs = np.zeros((G, m))
    np.add.at(Cs, inv, R)
    # cluster-robust variance of the mean: (1/n^2) sum_g (sum_{i in g} r_i)^2
    var_mean = (Cs ** 2).sum(axis=0) / (n ** 2)
    # Same floor as the i.i.d. band: a hypothesis that is perfect on every
    # sampled instance has zero cluster-robust variance too, and without a floor
    # its interval would have zero width.  Flooring the standard error at 1/n
    # gives it width qhat/n, the order of the exact "rule of three".
    se_floor = np.sqrt(var_floor) / n
    se = np.maximum(np.sqrt(np.maximum(var_mean, 0.0)), se_floor)

    ng = np.bincount(inv, minlength=G).astype(np.float64)
    draws = _wild_cluster_t_draws(Cs, ng, n, n_boot, multiplier, seed, se_floor)
    qhat = float(np.quantile(draws, 1 - alpha))
    if small_g_correction and G > 1:
        infl = stats.t.ppf(1 - alpha, df=G - 1) / stats.norm.ppf(1 - alpha)
        qhat = qhat * max(1.0, infl)
    lcb = mean - qhat * se
    if return_q:
        return lcb, qhat
    return lcb


def multiplicity_factor(
    S: np.ndarray, alpha: float = 0.05, n_boot: int = 2000, seed: int = 0
) -> tuple[float, float, float]:
    """KNOWN DEFECT (audit item B8): ``kappa`` is not a measure of multiplicity.

    Returns ``(q_max, q_marginal, kappa)`` for the bootstrap-*t*: ``q_max`` is
    the simultaneous critical value, ``q_marginal`` the critical value the same
    bootstrap gives for one reference column (the non-degenerate column of
    median variance, not the arg-max column as the first version's docstring
    said), and ``kappa = q_max / q_marginal``.  The first version read ``kappa``
    as the factor by which searching inflates the interval.

    That reading fails when the class contains near-degenerate columns (binary
    scores with a handful of failures).  The floored statistic of a column with
    ``k`` failures is about ``(k - k*) / sqrt(max(k*, 1))``, with ``k*`` the
    number of failures in the resample, so ``q_max`` sits on a lattice that
    reflects the granularity of those columns, not the number of hypotheses.
    Evidence: on one IOI sample (n = 1000) the 0.95 quantile was exactly
    5.0000; the stored ``kappa`` for the 840 IOI circuits is 3.05 to 3.72,
    above the value 2.34 that 840 independent hypotheses give under Bonferroni.
    The triple is also computed from a single sample and a single reference
    column, and it varies accordingly.

    There is no replacement: the second version does not summarise a class by
    one number.  :func:`psf.exact.exact_union_lcb` states its price of
    multiplicity explicitly (the level ``alpha / m`` or ``alpha * pi(c)``).

    Emits :class:`KnownDefectWarning` on every call; the arithmetic is that of
    the first version.
    """
    _warn_known_defect(_DEFECT_KAPPA)
    X = np.asarray(S, dtype=np.float64)
    n = X.shape[0]
    var = X.var(axis=0, ddof=1)
    # Reference column for the marginal critical value: any *pre-specified*
    # hypothesis would do, but it must not be one whose sample variance is
    # degenerate, or the marginal quantile is zero and the ratio is meaningless.
    ok = np.flatnonzero(var > 1.0 / n)
    if ok.size == 0:
        ref = int(np.argmax(var))
    else:
        ref = int(ok[np.argsort(var[ok])[ok.size // 2]])
    dmax, dref = _bootstrap_t_draws(X, n_boot, seed, ref_col=ref)
    q_max = float(np.quantile(dmax, 1 - alpha))
    q_marg = float(np.quantile(dref, 1 - alpha))
    if not np.isfinite(q_marg) or q_marg < 0.5:
        q_marg = float(stats.norm.ppf(1 - alpha))
    return q_max, q_marg, q_max / q_marg


def effective_num_hypotheses(
    qhat: float, alpha: float = 0.05, q_marginal: Optional[float] = None
) -> float:
    """KNOWN DEFECT (audit item B8): not a valid summary of a hypothesis class.

    Computes ``m_eff = alpha / (1 - Phi(kappa * z_{1-alpha}))`` with
    ``kappa = qhat / q_marginal``, or ``alpha / (1 - Phi(qhat))`` when
    ``q_marginal`` is not given.  The first version reported it as the number of
    *independent* hypotheses that would need the same critical value under a
    normal Bonferroni correction, and argued that it is far below the class
    size because circuit hypotheses are positively correlated.

    The formula attributes the whole excess of the bootstrap critical value over
    the marginal one to multiplicity.  When columns are near-degenerate the
    excess is a lattice effect instead (see :func:`multiplicity_factor`), and
    the result bears no relation to the class.  Evidence: the stored values are
    2.0e5 to 1.1e8 for the 840 IOI circuits and 49 to 864, depending on the
    sample size, for the 435 hypotheses of the equality model; for 50
    independent hypotheses with ``theta = 0.995`` it ranges from 7 to 3.0e4 over
    four samples of 1,000 instances (pinned in ``tests/test_bounds.py``).  The
    README example of the first version called it without ``q_marginal``, which
    adds the non-normality of the studentised statistic to the same number.

    There is no replacement: the second version does not summarise a class by
    one number.  :func:`psf.exact.exact_union_lcb` states its price of
    multiplicity explicitly (the level ``alpha / m`` or ``alpha * pi(c)``).

    Emits :class:`KnownDefectWarning` on every call; the arithmetic is that of
    the first version.
    """
    _warn_known_defect(_DEFECT_MEFF)
    if q_marginal is not None and q_marginal > 0:
        qhat = (qhat / q_marginal) * stats.norm.ppf(1 - alpha)
    tail = stats.norm.sf(qhat)
    if tail <= 0:
        return float("inf")
    return float(alpha / tail)


# --------------------------------------------------------------------------
# sample splitting
# --------------------------------------------------------------------------


def split_lcb(
    S: np.ndarray,
    alpha: float = 0.05,
    frac_select: float = 0.5,
    select_fn: Optional[Callable[[np.ndarray], int]] = None,
    method: str = "exact",
    seed: int = 0,
    lo: float = 0.0,
    hi: float = 1.0,
) -> BoundResult:
    """Select on one half of the instances, bound on the other.

    KNOWN DEFECT of ``method="normal"`` (audit item B4), which is the ``split``
    of the first paper: a ``t`` interval on the held-out half is NOT valid for
    scores near 0 or 1.  A selected circuit that is perfect on the held-out half
    has zero sample variance and is "certified" at its point estimate; no
    selection is involved in this failure.  Evidence: stored coverage of the
    first paper's ``split`` is 0.657 to 0.866 at the IOI arg-max and 0.157 to
    0.837 on the equality model, against a nominal 0.95; with an exact bound
    on the held-out half the re-analysis of the cached IOI matrix measured
    1.000, 0.996 and 0.986 at n = 250, 1000 and 2000.  ``method="normal"`` is
    kept, with unchanged arithmetic, only so that the stored results can be
    reproduced, and it emits :class:`KnownDefectWarning`.  Use the default,
    ``method="exact"`` (:func:`psf.exact.exact_heldout_lcb`).

    With a finite-sample bound on the held-out half the procedure is valid for
    an arbitrary (even adversarial) selection rule and free of any dependence on
    the size of the hypothesis class.  The price is (i) a noisier selection and
    (ii) a wider interval on the smaller evaluation split.  The split is over
    instances; if the claim is about new templates, split and bound by template
    (:func:`psf.exact.template_lcb`).

    ``method`` chooses the bound applied to the held-out half:

    ``"exact"`` (default since the second version; the first version's default
        was ``"empirical_bernstein"``)  Clopper--Pearson for binary scores, the
        Chernoff--Hoeffding KL bound otherwise.  Finite-sample valid.
    ``"empirical_bernstein"``, ``"hoeffding"``, ``"betting"``  finite-sample valid,
        looser.
    ``"normal"``  the ``t`` interval described above.  Invalid near 0 and 1.
    """
    X = np.asarray(S, dtype=np.float64)
    n, m = X.shape
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n1 = int(round(frac_select * n))
    if not (0 < n1 < n):
        raise ValueError("frac_select must leave both splits non-empty")
    sel_idx, eval_idx = perm[:n1], perm[n1:]
    S_sel, S_eval = X[sel_idx], X[eval_idx]

    if select_fn is None:
        chosen = int(np.argmax(S_sel.mean(axis=0)))
    else:
        chosen = int(select_fn(S_sel))

    col = S_eval[:, [chosen]]
    if method == "exact":
        from .exact import exact_heldout_lcb

        L = lo + (hi - lo) * exact_heldout_lcb(_rescale(col, lo, hi), alpha=alpha)
    elif method == "empirical_bernstein":
        L = empirical_bernstein_lcb(col, alpha=alpha, family_size=1, lo=lo, hi=hi)[0]
    elif method == "hoeffding":
        L = hoeffding_lcb(col, alpha=alpha, family_size=1, lo=lo, hi=hi)[0]
    elif method == "normal":
        _warn_known_defect(_DEFECT_SPLIT_NORMAL)
        L = naive_lcb(col, alpha=alpha)[0]
    elif method == "betting":
        L = wsr_betting_lcb(col, alpha=alpha, family_size=1, lo=lo, hi=hi)[0]
    else:  # pragma: no cover
        raise ValueError(method)

    return BoundResult(
        lcb=np.array([L]),
        selected=chosen,
        lcb_selected=float(L),
        point=float(col.mean()),
        method=f"split[{method}]",
        alpha=alpha,
        extra={"n_select": n1, "n_eval": n - n1},
    )


# --------------------------------------------------------------------------
# selective inference conditional on the argmax event (polyhedral / hybrid)
#
# KNOWN DEFECT (audit items B1-B3): both public functions of this section are
# broken.  They are kept, with unchanged arithmetic, only so that the stored
# results of the first version can be reproduced.  Nothing else should be built
# on _truncated_normal_sf or _invert_truncnorm_lower.
# --------------------------------------------------------------------------


def _truncated_normal_sf(x: float, mu: float, sigma: float, a: float, b: float) -> float:
    """P(X > x) for X ~ N(mu, sigma^2) truncated to [a, b].

    KNOWN DEFECT (audit item B1): NOT numerically stable, although the first
    version said so.  The z-scores are clipped to [-40, 40]; when ``mu`` lies
    far below ``a`` all three survival terms underflow to zero and the function
    returns the fallback value 0.5 instead of a number close to 0.  A stable
    version works with differences of log survival functions and no clipping.
    """
    if sigma <= 0:
        return float(x < mu)
    z = np.clip(
        np.array([(a - mu) / sigma, (b - mu) / sigma, (x - mu) / sigma]), -40.0, 40.0
    )
    # log-space survival functions, for stability in the far tail
    lo, hi, xx = log_ndtr(-z)
    # (sf(x) - sf(b)) / (sf(a) - sf(b))
    num = np.exp(xx) - np.exp(hi)
    den = np.exp(lo) - np.exp(hi)
    if den <= 0:
        return 0.5
    return float(np.clip(num / den, 0.0, 1.0))


def _invert_truncnorm_lower(
    obs: float, sigma: float, a: float, b: float, alpha: float,
    lo_search: float, hi_search: float, tol: float = 1e-8,
) -> float:
    """Smallest ``mu`` with ``P_mu(X > obs) >= alpha`` for a truncated normal.

    ``mu -> P_mu(X > obs)`` is increasing, so bisection gives the one-sided
    ``1 - alpha`` lower confidence bound of the selective interval.

    KNOWN DEFECT (audit item B1): because :func:`_truncated_normal_sf` returns
    0.5 at ``lo_search`` when its terms underflow, the first test below succeeds
    and ``lo_search`` itself is returned.  This is how the public functions come
    to return ``point - 5``.
    """
    f = lambda mu: _truncated_normal_sf(obs, mu, sigma, a, b) - alpha
    lo_v, hi_v = lo_search, hi_search
    if f(lo_v) >= 0:
        return lo_v
    if f(hi_v) < 0:
        return hi_v
    for _ in range(200):
        mid = 0.5 * (lo_v + hi_v)
        if f(mid) < 0:
            lo_v = mid
        else:
            hi_v = mid
        if hi_v - lo_v < tol:
            break
    return 0.5 * (lo_v + hi_v)


def conditional_winner_lcb(
    S: np.ndarray,
    alpha: float = 0.05,
    ridge: float = 1e-10,
    search_halfwidth: float = 5.0,
    feasible: Optional[np.ndarray] = None,
) -> BoundResult:
    """KNOWN DEFECT (audit items B1, B2): numerically broken; do not use.

    The function returns ``point - search_halfwidth`` (``point - 5`` by default)
    on essentially every realistic input, and it certifies a winner that has
    zero sample variance at its point estimate.  It is kept, with unchanged
    arithmetic, only so that the stored results of the first version can be
    reproduced, and it emits :class:`KnownDefectWarning` on every call.

    Evidence.  B1: ``_truncated_normal_sf`` clips z-scores at 40 and returns 0.5
    when its terms underflow, so the bisection stops at the lower end of its
    search range whenever the lower truncation point is finite and the standard
    error is below about 0.13.  For
    ``S = (np.random.default_rng(0).random((1000, 5)) < [.9, .5, .5, .5, .5])``
    the result is -4.098, where a stable inversion of the same truncated normal
    gives 0.8865, the value of the naive bound; the stored synthetic study has
    width 5.0000 in all 12 configurations, the three with a clear winner
    included.  B2: only ``ridge = 1e-10`` protects a zero variance, so an
    all-ones winner at n = 250 is certified at 0.999984 (exact binomial bound:
    0.9881); stored coverage at the IOI arg-max is 0.177 at n = 250, against a
    nominal 0.95.  The first paper's statements about this interval (that it
    helps when the winner wins clearly, that it degenerates on near-ties) are
    not supported by its results: the code returned ``point - 5`` with and
    without a clear winner.

    Replacement: :func:`psf.exact.exact_union_lcb` for a bound on the selected
    hypothesis that holds for any selection rule,
    :func:`psf.exact.exact_heldout_lcb` after sample splitting, or
    :func:`psf.identify.best_confidence_set` for the set of hypotheses that may
    be the best.  The second version contains no selective (conditional)
    interval.

    What the code was meant to compute.  Under the normal approximation
    ``thetahat ~ N(theta, Sigma/n)``, the event ``{argmax = chat}`` is the
    polyhedron ``{A thetahat <= 0}`` with rows ``e_j - e_chat``.  Lee, Sun, Sun
    and Taylor (2016) show that ``eta' thetahat`` conditional on this event and
    on the sufficient statistic ``Z`` is a truncated normal; Andrews, Kitagawa
    and McCloskey (2024) use the same construction for inference on the winning
    arm.  Inverting the truncated-normal survival function would give a bound
    with conditional coverage given the selection event under that
    approximation.  With a single feasible hypothesis the function returns
    :func:`naive_lcb`.
    """
    _warn_known_defect(_DEFECT_CONDITIONAL)
    return _conditional_winner_lcb(S, alpha, ridge, search_halfwidth, feasible)


def _conditional_winner_lcb(
    S: np.ndarray,
    alpha: float,
    ridge: float,
    search_halfwidth: float,
    feasible: Optional[np.ndarray],
) -> BoundResult:
    """The arithmetic of :func:`conditional_winner_lcb` (first version, unchanged),
    without the warning, so that :func:`hybrid_winner_lcb` warns once."""
    X = np.asarray(S, dtype=np.float64)
    n, m = X.shape
    mean = X.mean(axis=0)
    # the selection event is "arg-max over the *feasible* hypotheses", so the
    # polyhedron must only contain the comparisons the investigator actually made
    feas = np.ones(m, dtype=bool) if feasible is None else np.asarray(feasible, dtype=bool)
    fidx = np.flatnonzero(feas)
    chat = int(fidx[np.argmax(mean[fidx])])
    Xc = X - mean
    # We only ever need the chat-th column of Sigma = Cov(thetahat), so avoid
    # forming the full m x m matrix (O(n m) instead of O(n m^2)).
    sig_col = (Xc.T @ Xc[:, chat]) / (n - 1) / n  # Sigma[:, chat]
    sig2 = float(sig_col[chat]) + ridge
    sigma = np.sqrt(max(sig2, 1e-300))
    cvec = sig_col / sig2
    obs = float(mean[chat])
    Z = mean - cvec * obs

    # constraints: mean[j] - mean[chat] <= 0 for all j != chat
    others = np.array([j for j in fidx if j != chat])
    if others.size == 0:
        L = naive_lcb(X[:, [chat]], alpha=alpha)[0]
        return BoundResult(np.array([L]), chat, float(L), obs, "conditional", alpha, {})
    Arow_c = cvec[others] - cvec[chat]  # coefficient on the pivot
    resid = Z[others] - Z[chat]  # constant part
    # constraint: resid_j + Arow_c_j * v <= 0
    Vminus, Vplus = -np.inf, np.inf
    pos = Arow_c > 1e-12
    neg = Arow_c < -1e-12
    if np.any(pos):
        Vplus = float(np.min(-resid[pos] / Arow_c[pos]))
    if np.any(neg):
        Vminus = float(np.max(-resid[neg] / Arow_c[neg]))
    zero = ~(pos | neg)
    poly_ok = bool(np.all(resid[zero] <= 1e-12)) if np.any(zero) else True

    if not poly_ok:  # numerically degenerate; fall back
        Vminus, Vplus = -np.inf, np.inf
    Vminus = max(Vminus, -1e6)
    Vplus = min(Vplus, 1e6)

    L = _invert_truncnorm_lower(
        obs, sigma, Vminus, Vplus, alpha,
        lo_search=obs - search_halfwidth, hi_search=obs + 1e-9,
    )
    return BoundResult(
        lcb=np.array([L]),
        selected=chat,
        lcb_selected=float(L),
        point=obs,
        method="conditional",
        alpha=alpha,
        extra={"Vminus": Vminus, "Vplus": Vplus, "sigma": sigma},
    )


def hybrid_winner_lcb(
    S: np.ndarray,
    alpha: float = 0.05,
    beta: Optional[float] = None,
    n_boot: int = 2000,
    seed: int = 0,
    feasible: Optional[np.ndarray] = None,
) -> BoundResult:
    """KNOWN DEFECT (audit items B1, B2, B3): broken; do not use.

    The function returns the lower limit of a TWO-sided ``1 - beta`` bootstrap
    band, ``point - qhat * sd / sqrt(n)`` with ``beta = alpha / 10``, which is
    wider than the one-sided band of :func:`bootstrap_max_lcb`; it certifies a
    winner that has zero sample variance at its point estimate; and it is not
    the hybrid construction of Andrews, Kitagawa and McCloskey (2024).  It is
    kept, with unchanged arithmetic, only so that the stored results of the
    first version can be reproduced, and it emits :class:`KnownDefectWarning`
    on every call.

    Evidence.  B1: the truncated-normal step fails as in
    :func:`conditional_winner_lcb`, so the final ``max`` always selects the band
    limit (the two agreed to 1e-12 in the audit); with a clear winner the
    stored certified values are 0.858 to 0.863, against 0.864 to 0.871 for
    ``bootstrap_max_lcb``.  B2: the band uses a standard-deviation floor of 1e-6
    although ``qhat`` was calibrated with the ``n ** -0.5`` floor, so an
    all-ones winner at n = 250 is certified at 1.000000 (exact binomial bound:
    0.9881); stored coverage at the IOI arg-max is 0.177, 0.469, 0.791 and
    0.983 at n = 250, 500, 1000 and 2000, against a nominal 0.95.  B3: the
    second truncation is centred at the observed value, not at the hypothesised
    mean, so with stable numerics the result would be roughly the larger of the
    beta band and a conditional bound at level ``(alpha - beta) / (1 - beta)``:
    valid by a Bonferroni argument, but not the published construction and not
    for the reason the first paper gave.  The 0.995 quantile that defines the
    band is estimated from the few hundred to one thousand draws of ``n_boot``.
    The function also raises ``KeyError`` when only one hypothesis is feasible.

    Replacement: :func:`psf.exact.exact_union_lcb`,
    :func:`psf.exact.exact_heldout_lcb` after sample splitting, or
    :func:`psf.identify.best_confidence_set`.  The second version contains no
    selective or hybrid interval.

    What the code was meant to compute.  Step 1: a simultaneous ``1 - beta``
    band over the whole class, by bootstrap.  Step 2: condition on the argmax
    event and on the winner's value lying inside the step-1 band, then invert a
    truncated normal at level ``(alpha - beta) / (1 - beta)``.
    """
    _warn_known_defect(_DEFECT_HYBRID)
    X = np.asarray(S, dtype=np.float64)
    n, m = X.shape
    if beta is None:
        beta = alpha / 10.0
    mean = X.mean(axis=0)
    feas = np.ones(m, dtype=bool) if feasible is None else np.asarray(feasible, dtype=bool)
    fidx = np.flatnonzero(feas)
    chat = int(fidx[np.argmax(mean[fidx])])
    # the step-1 region must be TWO-sided at level beta, because step 2 truncates
    # the winner's value from both sides
    qhat, _ = bootstrap_max_quantile(
        X, alpha=beta, n_boot=n_boot, seed=seed, two_sided=True
    )
    sd = np.sqrt(np.maximum(X.var(axis=0, ddof=1), 1e-12))
    sigma = float(sd[chat] / np.sqrt(n))
    obs = float(mean[chat])

    cond = _conditional_winner_lcb(X, alpha, 1e-12, 5.0, feas)
    Vminus = max(cond.extra["Vminus"], obs - qhat * sigma)
    Vplus = min(cond.extra["Vplus"], obs + qhat * sigma)
    sigma_c = cond.extra["sigma"]
    a_star = (alpha - beta) / (1.0 - beta)
    L = _invert_truncnorm_lower(
        obs, sigma_c, Vminus, Vplus, a_star, lo_search=obs - 5.0, hi_search=obs + 1e-9
    )
    # the hybrid bound is by construction no lower than the simultaneous band
    L = max(L, obs - qhat * sigma)
    return BoundResult(
        lcb=np.array([L]),
        selected=chat,
        lcb_selected=float(L),
        point=obs,
        method="hybrid",
        alpha=alpha,
        extra={"beta": beta, "qhat": qhat, "Vminus": Vminus, "Vplus": Vplus},
    )
