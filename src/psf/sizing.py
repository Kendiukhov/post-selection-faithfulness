"""Choosing a circuit so that the claim about it is guaranteed.

Automated circuit discovery returns a *family* of candidate circuits indexed by
a knob -- a pruning threshold, a number of edges, a sparsity penalty -- and the
investigator must pick one.  The usual rule, "the smallest circuit whose
measured faithfulness reaches the target", picks a circuit sitting exactly at
the boundary, so its true faithfulness is below the target about half the time
(and more often when many thresholds are tried).

This module replaces that rule by one with a finite-sample guarantee, following
the *Learn then Test* framework of Angelopoulos, Bates, Candes, Jordan and Lei
(2025) with fixed-sequence testing:

    Order the candidates from the one most likely to be faithful (the largest)
    to the least (the smallest).  Walk down the list, testing
    ``H0: faithfulness <= tau`` with an exact p-value, and stop at the first
    candidate that is not rejected at level ``alpha``.  Report the last
    candidate that was rejected.

Because the hypotheses are tested in a pre-specified order, each test can use
the full level ``alpha``: there is **no multiplicity penalty** however many
candidates the family contains, and nothing is assumed about monotonicity.  The
reported circuit satisfies ``P(theta < tau) <= alpha``.

The candidates and their order must be fixed without looking at the scores used
here -- typically they come from running the discovery method on separate
prompts (or, for a claim about new templates, on separate templates).
"""

from __future__ import annotations

import math

from typing import Optional

import numpy as np

from .exact import (
    binomial_pvalue,
    exact_union_lcb,
    group_means,
    is_binary,
    kl_pvalue,
    template_lcb,
)

__all__ = [
    "fixed_sequence",
    "faithfulness_pvalues",
    "select_certified",
    "select_naive",
    "certified_frontier",
    "deepest_success",
    "select_expected",
]


def fixed_sequence(pvalues: np.ndarray, alpha: float = 0.05) -> int:
    """Number of leading hypotheses rejected by fixed-sequence testing: the
    length of the initial run of p-values that are all ``<= alpha``.

    Family-wise error is controlled at ``alpha`` for any dependence between the
    p-values: to make a false rejection the procedure must reject the *first*
    true null in the sequence, which happens with probability at most ``alpha``.
    """
    p = np.asarray(pvalues, dtype=np.float64).reshape(-1)
    fail = np.flatnonzero(~(p <= alpha))
    return int(fail[0]) if fail.size else int(p.size)


def faithfulness_pvalues(
    S: np.ndarray, tau: float, groups: Optional[np.ndarray] = None
) -> np.ndarray:
    """Per-column finite-sample p-values for ``H0: theta <= tau``.

    Without ``groups``: instances are i.i.d.; exact binomial for binary scores,
    Chernoff--Hoeffding otherwise.  With ``groups`` (template labels): the
    claim is about new templates, and the test uses the template means, which
    are i.i.d. in ``[0, 1]``.
    """
    S = np.asarray(S, dtype=np.float64)
    if S.ndim == 1:
        S = S[:, None]
    if not 0.0 < tau < 1.0:
        raise ValueError("tau must lie in (0, 1)")
    if np.any(S < 0) or np.any(S > 1):  # the tests below assume scores in [0, 1]
        raise ValueError("scores must lie in [0, 1]")
    if groups is not None:
        M, _, _ = group_means(S, groups)
        return kl_pvalue(M.mean(axis=0), M.shape[0], tau)
    n = S.shape[0]
    if is_binary(S):
        return binomial_pvalue(S.sum(axis=0), n, tau)
    return kl_pvalue(S.mean(axis=0), n, tau)


def select_certified(
    S: np.ndarray,
    tau: float,
    alpha: float = 0.05,
    groups: Optional[np.ndarray] = None,
) -> dict:
    """Risk-controlling choice of a circuit from an ordered family.

    ``S`` has one column per candidate, ordered from the candidate expected to
    be most faithful (first; usually the largest circuit) to the least (last;
    the smallest).  The function returns the *last* candidate in the initial
    run of rejections -- the smallest circuit that can be certified -- or
    ``None`` if not even the first candidate can be certified.

    Guarantee: with probability at least ``1 - alpha`` the returned candidate
    (if any) has faithfulness strictly above ``tau`` -- over i.i.d. instances,
    or over new templates when ``groups`` is given.
    """
    p = faithfulness_pvalues(S, tau, groups)
    k = fixed_sequence(p, alpha)
    return {
        "selected": (k - 1) if k > 0 else None,
        "n_certified": k,
        "pvalues": p,
        "tau": tau,
        "alpha": alpha,
    }


def deepest_success(S: np.ndarray) -> np.ndarray:
    """For each instance, the last column index ``d`` such that the instance
    succeeds on columns ``0..d`` (``-1`` if it fails on the first column).

    Columns are ordered from the largest circuit to the smallest.  The
    indicator ``d >= k`` is the *monotonised* score of column ``k``: it never
    exceeds the score itself and equals it when success on a circuit implies
    success on every larger circuit of the path.
    """
    S = np.asarray(S, dtype=np.float64)
    if S.ndim != 2:
        raise ValueError("S must be a 2-D score matrix (instances x candidates)")
    if not is_binary(S):
        raise ValueError("the monotonised index needs binary scores")
    fail = S < 0.5
    first_fail = np.where(fail.any(axis=1), fail.argmax(axis=1), S.shape[1])
    return first_fail.astype(np.int64) - 1


def select_expected(S: np.ndarray, tau: float) -> dict:
    """The usual rule, corrected so that it guarantees something -- in expectation.

    Let ``d_i`` be :func:`deepest_success` of instance ``i`` and select the
    column whose index is the ``r``-th largest of ``d_1, ..., d_n`` with
    ``r = ceil((n + 1) tau)``.  This is split conformal prediction applied to
    the monotonised scores (conformal risk control with a 0--1 loss;
    Angelopoulos et al., 2024), and by exchangeability

        E[ faithfulness of the selected circuit ]  >=  tau ,

    the expectation being over the certification sample, provided the full
    model (which agrees with itself on every instance) is reported when
    nothing can be selected (``selected`` is ``None``: ``r > n``, or too many
    instances fail on the first column).

    This is a statement about the average over repetitions of the whole
    procedure.  It does **not** bound the probability that the selected circuit
    is below the target, which can be close to one half; for that use
    :func:`select_certified`.  Applied to raw sample means instead of
    monotonised scores the rule carries no guarantee at all.
    """
    if not 0.0 < tau < 1.0:
        raise ValueError("tau must lie in (0, 1)")
    d = deepest_success(S)
    n = d.size
    r = int(math.ceil((n + 1) * tau - 1e-12))
    selected = None
    if r <= n:
        k = int(np.sort(d)[::-1][r - 1])
        selected = k if k >= 0 else None
    return {"selected": selected, "rank": r, "depth": d, "tau": tau}


def select_naive(S: np.ndarray, tau: float) -> Optional[int]:
    """What is usually done: the last (smallest) candidate whose *measured*
    faithfulness is at least ``tau``.  No guarantee; included as the baseline."""
    S = np.asarray(S, dtype=np.float64)
    ok = np.flatnonzero(S.mean(axis=0) >= tau)
    return int(ok[-1]) if ok.size else None


def certified_frontier(
    S: np.ndarray,
    alpha: float = 0.05,
    groups: Optional[np.ndarray] = None,
    method: str = "auto",
) -> np.ndarray:
    """Exact lower bounds on the faithfulness of every candidate at once.

    Use this when the whole size/faithfulness curve is reported and the reader
    is invited to pick a point on it: with probability at least ``1 - alpha``
    every reported value is a valid lower bound simultaneously (Bonferroni over
    the columns; Clopper--Pearson or the KL bound per column).  With ``groups``
    the bounds refer to new templates; they are then always the KL bound on the
    template means and ``method`` is ignored.
    """
    S = np.asarray(S, dtype=np.float64)
    if groups is not None:
        return template_lcb(S, groups, alpha=alpha, method="kl")
    return exact_union_lcb(S, alpha=alpha, method=method)
