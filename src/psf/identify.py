"""Inference about *which* circuit is best -- not only how good it is.

A faithfulness bound answers "how good is the circuit I report?".  It says
nothing about the question a reader of a circuit paper usually cares about
more: *is this the circuit, or one of many that would have done as well?*
This module answers that question with a guarantee.

Everything here consumes the same ``(n, m)`` matrix of per-instance scores as
the rest of the library, and exploits the fact that all hypotheses are scored
on the **same** instances.  Two circuits that agree on an instance carry no
information about which is better; only the instances on which they disagree
do.  For binary scores this reduces every pairwise comparison to an exact
binomial (McNemar) test on the discordant instances, with no asymptotics and
no variance estimate.

* :func:`paired_pvalues`      exact / finite-sample p-values for every ordered
                              pair of hypotheses;
* :func:`best_confidence_set` a confidence set that contains the most faithful
                              hypothesis of a pre-specified class with
                              probability at least ``1 - alpha``;
* :func:`core_and_hull`       the components present in every member of that
                              set and in at least one; what this certifies
                              depends on the threshold of the set and is
                              spelled out in :func:`certified_components`;
* :func:`template_paired_pvalues`  the same comparisons with the template as
                              the unit, for claims about new templates;
* :func:`necessity_values`    simultaneous intervals for how much the best
                              attainable faithfulness drops when a component is
                              forbidden;
* :func:`dominance_pvalue`    is a given circuit better than *every*
                              alternative in a set (for example every circuit
                              obtained by swapping one of its components)?
"""

from __future__ import annotations

import math
from itertools import combinations
from typing import Iterable, Optional

import numpy as np
from scipy import stats

from .exact import exact_union_lcb, exact_union_ucb, is_binary, kl_bernoulli

__all__ = [
    "win_counts",
    "mcnemar_pvalues",
    "bounded_paired_pvalues",
    "template_paired_pvalues",
    "paired_pvalues",
    "best_confidence_set",
    "core_and_hull",
    "certified_components",
    "necessity_values",
    "dominance_pvalue",
    "swap_neighbourhood",
    "gap_and_discordance",
    "identification_sample_size",
]


def _check(S: np.ndarray) -> np.ndarray:
    S = np.asarray(S, dtype=np.float64)
    if S.ndim != 2:
        raise ValueError("S must be a 2-D score matrix (instances x hypotheses)")
    if np.any(S < 0) or np.any(S > 1):
        raise ValueError("scores must lie in [0, 1]")
    return S


# --------------------------------------------------------------------------
# pairwise comparisons on shared instances
# --------------------------------------------------------------------------


def win_counts(S: np.ndarray) -> np.ndarray:
    """``W[a, b]`` = number of instances on which hypothesis ``b`` succeeds and
    hypothesis ``a`` fails (binary scores)."""
    S = _check(S)
    if not is_binary(S):
        raise ValueError("win_counts needs binary scores")
    return (1.0 - S).T @ S


def mcnemar_pvalues(S: np.ndarray) -> np.ndarray:
    """Exact one-sided paired p-values for binary scores.

    ``P[a, b]`` is a valid p-value for ``H0: theta(a) >= theta(b)``; it is small
    when ``b`` is significantly more faithful than ``a``.

    Let ``D`` be the number of instances on which ``a`` and ``b`` disagree and
    ``W`` the number of those that ``b`` wins.  Conditionally on ``D``,
    ``W ~ Binomial(D, pi)`` with ``pi <= 1/2`` exactly when
    ``theta(a) >= theta(b)``, so ``P = Pr(Binomial(D, 1/2) >= W)`` is exact
    (McNemar, 1947, in its exact conditional form).  No variance is estimated
    and nothing is asymptotic.
    """
    W = win_counts(S)
    D = W + W.T
    P = stats.binom.sf(W - 1.0, np.maximum(D, 1.0), 0.5)
    P = np.where(D > 0, P, 1.0)
    np.fill_diagonal(P, 1.0)
    return np.minimum(P, 1.0)


def bounded_paired_pvalues(S: np.ndarray) -> np.ndarray:
    """Finite-sample paired p-values for scores in ``[0, 1]`` that are not binary.

    For the pair ``(a, b)`` put ``Y_i = (S[i, b] - S[i, a] + 1) / 2`` in
    ``[0, 1]``; ``H0: theta(a) >= theta(b)`` is ``E[Y] <= 1/2``.  Two valid
    p-values are combined by Bonferroni (twice the smaller):

    * Chernoff--Hoeffding, ``exp(-n kl(Ybar || 1/2))``;
    * the inversion of the Maurer--Pontil empirical-Bernstein bound, which is
      much sharper when the two hypotheses agree on most instances (small
      variance of the difference).
    """
    S = _check(S)
    n, m = S.shape
    if n < 2:
        raise ValueError("need at least two instances")
    mean = S.mean(axis=0)
    gap = mean[None, :] - mean[:, None]  # [a, b] = mean(b) - mean(a)
    ybar = 0.5 * (gap + 1.0)
    with np.errstate(over="ignore"):
        p_kl = np.where(gap > 0, np.exp(-n * kl_bernoulli(ybar, 0.5)), 1.0)
    C = np.cov(S, rowvar=False, ddof=1).reshape(m, m)
    var_d = np.maximum(np.diag(C)[:, None] + np.diag(C)[None, :] - 2.0 * C, 0.0)
    var_y = var_d / 4.0
    g = np.maximum(gap, 0.0) / 2.0
    a = np.sqrt(2.0 * var_y / n)
    b = 7.0 / (3.0 * (n - 1))
    s = (-a + np.sqrt(a * a + 4.0 * b * g)) / (2.0 * b)
    p_eb = np.where(gap > 0, np.minimum(2.0 * np.exp(-s * s), 1.0), 1.0)
    P = np.minimum(2.0 * np.minimum(p_kl, p_eb), 1.0)
    np.fill_diagonal(P, 1.0)
    return P


def template_paired_pvalues(
    S: np.ndarray, groups: np.ndarray, fractions=(0.125, 0.25, 0.5, 1.0), chunk: int = 64
) -> np.ndarray:
    """Paired p-values with the *template* as the unit of replication.

    ``P[a, b]`` is a valid p-value for ``H0: theta_new(a) >= theta_new(b)``,
    where ``theta_new`` is the faithfulness on a new template (every template
    weighted equally).  For template ``g`` let ``D_g`` be the mean score of
    ``b`` minus the mean score of ``a`` over the prompts of that template, a
    number in ``[-1, 1]`` with expectation ``theta_new(b) - theta_new(a)``.
    For a bet ``lam`` in ``(0, 1]`` the product ``prod_g (1 + lam D_g)`` has
    expectation at most one under ``H0``, and so has its average over the
    fixed grid ``fractions``; by Markov's inequality the reciprocal of that
    average is a p-value.  Nothing is assumed about how the difference varies
    across templates.  The templates must be an i.i.d. sample from the
    population of interest, the prompts of different templates must be drawn
    independently, and the number of prompts per template must not depend on
    the scores.

    The prompt-level tests (:func:`mcnemar_pvalues`) answer a different
    question: they concern new prompts from the *sampled* templates, and on
    prompts generated from a few templates they reject far too often when
    read as statements about new templates.
    """
    S = _check(S)
    groups = np.asarray(groups)
    if groups.shape[0] != S.shape[0]:
        raise ValueError("groups must have one entry per row of S")
    lam = np.asarray(fractions, dtype=np.float64)
    if lam.ndim != 1 or lam.size == 0 or np.any(lam <= 0) or np.any(lam > 1):
        raise ValueError("fractions must lie in (0, 1]")
    labels, inv = np.unique(groups, return_inverse=True)
    G, m = labels.size, S.shape[1]
    M = np.zeros((G, m))
    np.add.at(M, inv, S)
    M /= np.bincount(inv, minlength=G)[:, None]
    P = np.ones((m, m))
    for s in range(0, m, chunk):
        a = slice(s, min(s + chunk, m))
        D = M[:, None, :] - M[:, a, None]  # (G, |a|, m): b minus a
        with np.errstate(divide="ignore"):
            logw = np.log1p(lam[:, None, None, None] * D[None]).sum(axis=1)  # (U, |a|, m)
        top = logw.max(axis=0)
        with np.errstate(invalid="ignore", over="ignore"):
            loge = top + np.log(np.exp(logw - top[None]).mean(axis=0))
        loge = np.where(np.isfinite(top), loge, -np.inf)
        P[a, :] = np.minimum(1.0, np.exp(-np.maximum(loge, -700.0)))
    np.fill_diagonal(P, 1.0)
    return P


def paired_pvalues(S: np.ndarray, method: str = "auto", groups: Optional[np.ndarray] = None) -> np.ndarray:
    """``P[a, b]``: p-value for ``H0: theta(a) >= theta(b)``.

    ``method="mcnemar"`` (binary scores, exact), ``"bounded"`` (any scores in
    ``[0, 1]``, finite-sample), or ``"auto"``.  These treat the instances as
    i.i.d.  With ``groups`` (template labels) the comparison is made on
    template-level differences instead (:func:`template_paired_pvalues`), and
    the hypothesis concerns new templates.
    """
    S = _check(S)
    if groups is not None:
        return template_paired_pvalues(S, groups)
    if method == "auto":
        method = "mcnemar" if is_binary(S) else "bounded"
    if method == "mcnemar":
        return mcnemar_pvalues(S)
    if method == "bounded":
        return bounded_paired_pvalues(S)
    raise ValueError("method must be 'auto', 'mcnemar' or 'bounded'")


# --------------------------------------------------------------------------
# a confidence set for the best hypothesis
# --------------------------------------------------------------------------


def best_confidence_set(
    S: np.ndarray,
    alpha: float = 0.05,
    candidates: Optional[np.ndarray] = None,
    cover: str = "each",
    method: str = "auto",
    return_pvalues: bool = False,
    groups: Optional[np.ndarray] = None,
):
    """Confidence set for the most faithful hypothesis of a pre-specified class.

    A hypothesis is **excluded** when some other hypothesis of the class is
    significantly more faithful, at the Bonferroni-adjusted level given below.
    The hypotheses that survive form the returned set (a boolean mask over the
    columns of ``S``; columns outside ``candidates`` are ``False``).

    Guarantee, for i.i.d. instances and with no further assumption:

    ``cover="each"`` (threshold ``alpha / (m - 1)``)
        every hypothesis ``c*`` that attains ``max_c theta(c)`` is in the set
        with probability at least ``1 - alpha``.  Only the ``m - 1`` comparisons
        that involve ``c*`` can remove it, which is why the correction is
        ``m - 1`` and not the number of pairs.  The statement is about one
        maximiser at a time: if several hypotheses are exactly tied for best,
        the chance of losing at least one of them can exceed ``alpha``.
    ``cover="all"`` (threshold ``alpha / (m (m - 1))``)
        with probability at least ``1 - alpha`` the set contains *all*
        maximisers simultaneously.

    The set is never empty (for ``alpha <= 1/2``): the hypothesis with the
    highest sample mean cannot be significantly beaten, its p-values all exceed
    one half.  ``candidates`` restricts the class, e.g. to the
    circuits within a size budget; the class must be fixed without looking at
    the scores.

    The guarantee concerns new instances from the distribution that was
    sampled.  When the prompts are generated from templates and the claim is
    about new templates, pass the template labels as ``groups``: the
    comparisons are then made on template-level differences
    (:func:`template_paired_pvalues`) and "most faithful" refers to
    ``theta_new``.
    """
    S = _check(S)
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie in (0, 1)")
    m_all = S.shape[1]
    if candidates is None:
        idx = np.arange(m_all)
    else:
        cand = np.asarray(candidates)
        if cand.dtype == bool and cand.shape != (m_all,):
            raise ValueError("a boolean candidates mask needs one entry per column of S")
        idx = np.flatnonzero(cand) if cand.dtype == bool else cand.astype(int)
    m = idx.size
    if m == 0:
        raise ValueError("empty candidate class")
    keep = np.zeros(m_all, dtype=bool)
    if m == 1:
        keep[idx] = True
        return (keep, np.ones((1, 1))) if return_pvalues else keep
    P = paired_pvalues(S[:, idx], method=method, groups=groups)
    if cover == "each":
        thr = alpha / (m - 1)
    elif cover == "all":
        thr = alpha / (m * (m - 1))
    else:
        raise ValueError("cover must be 'each' or 'all'")
    keep[idx] = (P > thr).all(axis=1)
    return (keep, P) if return_pvalues else keep


def core_and_hull(membership: np.ndarray, keep: np.ndarray):
    """Components shared by every member of a confidence set, and components
    used by at least one.

    ``membership`` is an ``(m, N)`` boolean matrix (hypothesis x component) and
    ``keep`` the mask returned by :func:`best_confidence_set`.  Returns
    ``(core, hull)`` as boolean vectors over the ``N`` components.  On the event
    that the confidence set contains a given best hypothesis, that hypothesis
    contains every ``core`` component and no component outside ``hull``.  What
    this certifies about *every* best hypothesis depends on the threshold of
    the set: see :func:`certified_components`.
    """
    membership = np.asarray(membership, dtype=bool)
    keep = np.asarray(keep, dtype=bool)
    if membership.shape[0] != keep.shape[0]:
        raise ValueError("membership needs one row per hypothesis")
    if not keep.any():
        raise ValueError("empty confidence set")
    mem = membership[keep]
    return mem.all(axis=0), mem.any(axis=0)


def certified_components(
    S: np.ndarray,
    membership: np.ndarray,
    alpha: float = 0.05,
    candidates: Optional[np.ndarray] = None,
    cover: str = "core",
    method: str = "auto",
    groups: Optional[np.ndarray] = None,
) -> dict:
    """Confidence set for the best hypothesis plus its component-level summary.

    Returns a dict with the mask ``keep``, the set size, ``core`` (components in
    every surviving hypothesis), ``hull`` (components in at least one),
    ``excluded`` (components in none), ``identified`` (the fraction of
    components whose status is settled) and the per-comparison ``threshold``.

    What ``core`` and ``excluded`` certify, with probability at least
    ``1 - alpha``, depends on ``cover``.  Write ``m`` for the number of
    hypotheses in the class.

    ``cover="each"``  threshold ``alpha / (m - 1)``.  Every ``core`` component
        belongs to *at least one* best hypothesis, and every ``excluded``
        component is missing from at least one.  When several hypotheses are
        tied for best this is weak: with twelve tied hypotheses that each lack
        one component, a component that some best hypothesis lacks is reported
        in ``core`` in about a fifth of samples.
    ``cover="core"``  (default) threshold ``alpha / (q (m - 1))`` with
        ``q = min(m, max(2, N0))`` and ``N0`` the number of components that
        belong to some but not all hypotheses of the class.  Every ``core``
        component belongs to *every* best hypothesis and every ``excluded``
        component to *none*, jointly.  (Per component this is an
        intersection--union test of "some best hypothesis lacks it", followed
        by a Bonferroni correction over components.)
    ``cover="all"``   threshold ``alpha / (m (m - 1))``.  Every best hypothesis
        is in the set; the statements of ``"core"`` follow, and so does every
        statement read off the set, for instance its cut sets.

    Whatever the threshold, the statements are relative to the class supplied:
    "necessary" means that no hypothesis *of this class* that lacks the
    component is best.
    """
    S = _check(S)
    membership = np.asarray(membership, dtype=bool)
    if membership.ndim != 2 or membership.shape[0] != S.shape[1]:
        raise ValueError("membership needs one row per hypothesis (column of S)")
    m_all = S.shape[1]
    if candidates is None:
        idx = np.arange(m_all)
    else:
        cand = np.asarray(candidates)
        if cand.dtype == bool and cand.shape != (m_all,):
            raise ValueError("a boolean candidates mask needs one entry per column of S")
        idx = np.flatnonzero(cand) if cand.dtype == bool else cand.astype(int)
    m = idx.size
    if cover == "core":
        mem = membership[idx]
        n0 = int((mem.any(axis=0) & ~mem.all(axis=0)).sum())
        q = min(m, max(2, n0))
        keep = best_confidence_set(S, alpha / q, candidates, "each", method, groups=groups)
        threshold = alpha / (q * max(m - 1, 1))
    elif cover in ("each", "all"):
        keep = best_confidence_set(S, alpha, candidates, cover, method, groups=groups)
        threshold = alpha / max(m - 1, 1) if cover == "each" else alpha / max(m * (m - 1), 1)
    else:
        raise ValueError("cover must be 'core', 'each' or 'all'")
    core, hull = core_and_hull(membership, keep)
    N = core.size
    return {
        "keep": keep,
        "set_size": int(keep.sum()),
        "core": core,
        "hull": hull,
        "excluded": ~hull,
        "identified": float((core.sum() + (~hull).sum()) / N),
        "threshold": float(threshold),
        "cover": cover,
    }


def necessity_values(
    S: np.ndarray,
    membership: np.ndarray,
    alpha: float = 0.05,
    candidates: Optional[np.ndarray] = None,
) -> dict:
    """Simultaneous confidence intervals for the necessity of each component.

    The *necessity value* of component ``j`` within a class is

        nu_j = max_{c contains j} theta(c)  -  max_{c omits j} theta(c),

    the amount by which the best attainable faithfulness falls when ``j`` is
    forbidden.  Unlike "knock ``j`` out of my circuit", it lets the remaining
    components reorganise, so a component with a backup has ``nu_j`` near zero.

    Intervals are built from a two-sided exact simultaneous band over the class
    (:func:`psf.exact.exact_union_lcb` / ``ucb`` at ``alpha / 2`` each), so all
    of them hold jointly with probability at least ``1 - alpha``.  Components
    that every (or no) candidate contains get ``nan``.
    """
    S = _check(S)
    membership = np.asarray(membership, dtype=bool)
    if membership.ndim != 2 or membership.shape[0] != S.shape[1]:
        raise ValueError("membership needs one row per hypothesis (column of S)")
    m_all, N = membership.shape
    if candidates is None:
        idx = np.arange(m_all)
    else:
        cand = np.asarray(candidates)
        if cand.dtype == bool and cand.shape != (m_all,):
            raise ValueError("a boolean candidates mask needs one entry per column of S")
        idx = np.flatnonzero(cand) if cand.dtype == bool else cand.astype(int)
    Sc, mem = S[:, idx], membership[idx]
    L = exact_union_lcb(Sc, alpha / 2.0)
    U = exact_union_ucb(Sc, alpha / 2.0)
    est = Sc.mean(axis=0)
    lo, hi, point = np.full(N, np.nan), np.full(N, np.nan), np.full(N, np.nan)
    for j in range(N):
        w = mem[:, j]
        if w.all() or not w.any():
            continue
        lo[j] = L[w].max() - U[~w].max()
        hi[j] = U[w].max() - L[~w].max()
        point[j] = est[w].max() - est[~w].max()
    return {"lower": lo, "upper": hi, "point": point}


# --------------------------------------------------------------------------
# is this circuit better than every alternative?
# --------------------------------------------------------------------------


def dominance_pvalue(s_ref: np.ndarray, S_alt: np.ndarray, method: str = "auto"):
    """P-value for ``H0: at least one alternative is as faithful as the reference``.

    Rejecting says the reference circuit is strictly more faithful than *every*
    alternative in ``S_alt`` (columns), e.g. every circuit obtained from it by
    deleting one component and adding at most ``r`` others.  This is an
    intersection--union test: the null is a union of the per-alternative nulls
    ``theta(alt) >= theta(ref)``, so the maximum of the per-alternative
    p-values is itself a valid p-value and **no multiplicity correction is
    needed**, however many alternatives there are.

    Returns ``(p, worst)`` where ``worst`` is the index of the alternative that
    the reference beats least convincingly -- the best available substitute.
    """
    s_ref = np.asarray(s_ref, dtype=np.float64).reshape(-1)
    S_alt = np.asarray(S_alt, dtype=np.float64)
    if S_alt.ndim == 1:  # a single alternative, or none at all
        S_alt = S_alt[:, None] if S_alt.size else S_alt.reshape(s_ref.size, 0)
    if S_alt.ndim != 2 or S_alt.shape[0] != s_ref.size:  # never reshape silently
        raise ValueError("S_alt needs one row per instance of s_ref and one column per alternative")
    S_alt = _check(S_alt)
    if S_alt.shape[1] == 0:
        # necessity is relative to the rivals supplied: with none there is nothing to certify
        raise ValueError("no alternatives: a statement of necessity needs at least one rival")
    A = np.column_stack([S_alt, s_ref])
    if method == "auto":
        method = "mcnemar" if is_binary(A) else "bounded"
    if method == "mcnemar":
        if not is_binary(A):
            raise ValueError("the exact (McNemar) test needs binary scores")
        ref_wins = (s_ref[:, None] * (1.0 - S_alt)).sum(axis=0)
        alt_wins = ((1.0 - s_ref[:, None]) * S_alt).sum(axis=0)
        D = ref_wins + alt_wins
        p = np.where(D > 0, stats.binom.sf(ref_wins - 1.0, np.maximum(D, 1.0), 0.5), 1.0)
    elif method == "bounded":
        P = bounded_paired_pvalues(A)
        p = P[:-1, -1]  # H0: theta(alt) >= theta(ref)
    else:
        raise ValueError("method must be 'auto', 'mcnemar' or 'bounded'")
    worst = int(np.argmax(p))
    return float(min(p[worst], 1.0)), worst


def swap_neighbourhood(
    circuit: Iterable, pool: Iterable, drop, r: int = 1
) -> list[frozenset]:
    """All circuits obtained from ``circuit`` by deleting component ``drop`` and
    adding at most ``r`` components of ``pool`` that are not already in it.

    ``r = 0`` gives the single circuit used by the usual minimality check; larger
    ``r`` lets other components substitute for the deleted one.
    """
    circuit = frozenset(circuit)
    if drop not in circuit:
        raise ValueError("the component to drop is not in the circuit")
    base = circuit - {drop}
    outside = [c for c in dict.fromkeys(pool) if c not in circuit]  # each component once
    out = [base]
    for k in range(1, r + 1):
        out.extend(base | frozenset(add) for add in combinations(outside, k))
    return out


# --------------------------------------------------------------------------
# how many instances does identification take?
# --------------------------------------------------------------------------


def gap_and_discordance(S: np.ndarray, ref: int):
    """For each hypothesis, its faithfulness gap to the reference column
    (``mean(ref) - mean(c)``) and its discordance with it (for binary scores the
    fraction of instances on which the two differ; in general the mean absolute
    difference)."""
    S = _check(S)
    r = S[:, [ref]]
    return (r - S).mean(axis=0), np.abs(r - S).mean(axis=0)


def identification_sample_size(
    discordance: float, gap: float, m: int, alpha: float = 0.05, beta: float = 0.1
) -> float:
    """Number of instances that suffices for the exact confidence set to exclude,
    with probability at least ``1 - beta``, a competitor that differs from the
    best hypothesis on a fraction ``d = discordance`` of instances and is worse
    by ``gap`` (binary scores, class of size ``m``).  With
    ``l = log((m - 1) / alpha)`` and ``L = log(2 / beta)``,

        n >= (2 d / gap^2) * (sqrt(l) + sqrt(L))^2
             + (2 / gap) * (sqrt(l * L) + 2 L / 3).

    Conversely no procedure can single out the best of ``m`` hypotheses with
    probability one half using fewer than ``(d / (10 gap^2)) * log(m / 4)``
    instances in the worst case, so the dependence on ``d / gap^2`` and on
    ``log m`` cannot be improved; both statements are proved in the paper.
    """
    if not 0 < gap <= discordance <= 1:
        raise ValueError("need 0 < gap <= discordance <= 1")
    l = math.log(max(m - 1, 1)) - math.log(alpha)  # in log space: m may exceed the float range
    L = float(np.log(2.0 / beta))
    return float(
        2.0 * discordance / gap**2 * (np.sqrt(l) + np.sqrt(L)) ** 2
        + 2.0 / gap * (np.sqrt(l * L) + 2.0 * L / 3.0)
    )
