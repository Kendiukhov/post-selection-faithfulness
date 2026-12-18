"""Reference procedures that the paper compares against.

None of these is new.  They are the existing answers to the questions the paper
asks, implemented on the same score-matrix interface so that the comparisons in
the experiments are like for like.

* :func:`split_confidence_set` -- a confidence set for the best hypothesis that
  pays for multiplicity by *sample splitting* instead of a union bound, after
  the dimension-agnostic construction of Kim and Ramdas (2025): one half of the
  data nominates the strongest rival of each candidate, the other half tests
  the candidate against that single rival.
* :func:`model_confidence_set` -- the bootstrap model confidence set of Hansen,
  Lunde and Nason (2011) with the max-t statistic.
* :func:`inclusion_frequency` -- how often each component belongs to the
  empirically best hypothesis under resampling of the instances: the
  stability-style evidence used by resampling approaches to circuit discovery.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from scipy import stats

from .exact import clopper_pearson_lcb, clopper_pearson_ucb, is_binary

__all__ = ["split_confidence_set", "model_confidence_set", "inclusion_frequency"]


def _cands(S: np.ndarray, candidates) -> np.ndarray:
    if candidates is None:
        return np.arange(S.shape[1])
    c = np.asarray(candidates)
    return np.flatnonzero(c) if c.dtype == bool else c.astype(int)


def _one_sided_pair_p(a: np.ndarray, b: np.ndarray, binary: bool) -> float:
    """p-value for H0: mean(a) >= mean(b) from paired samples; exact for binary."""
    if binary:
        w = float(((a == 0) & (b == 1)).sum())
        d = w + float(((a == 1) & (b == 0)).sum())
        return float(stats.binom.sf(w - 1, d, 0.5)) if d > 0 else 1.0
    diff = b - a
    n = diff.size
    sd = diff.std(ddof=1)
    if sd == 0:
        # all differences equal: the t statistic is undefined; fall back on the sign test,
        # which gives 2^-n when every difference is positive and 1 otherwise
        return float(0.5**n) if diff.mean() > 0 else 1.0
    return float(stats.t.sf(diff.mean() / (sd / np.sqrt(n)), df=n - 1))


def split_confidence_set(
    S: np.ndarray,
    alpha: float = 0.05,
    candidates: Optional[np.ndarray] = None,
    seed: int = 0,
    cross_fit: bool = True,
) -> np.ndarray:
    """Confidence set for the best hypothesis by sample splitting.

    For each candidate ``c``: on one half of the instances find the rival with
    the largest sample mean among the other candidates; on the other half test
    ``H0: theta(c) >= theta(rival)`` with a paired one-sided test (exact
    McNemar for binary scores, a paired t test otherwise) and exclude ``c`` if
    it is rejected.  Because the rival is chosen on independent data, the test
    needs **no multiplicity correction**: each best hypothesis is excluded with
    probability at most ``alpha``.  For binary scores this holds in finite
    samples (exact McNemar test); for other scores the paired t test makes it
    an asymptotic statement, as in Kim and Ramdas (2025).  The coverage is per
    best hypothesis, not joint over tied best hypotheses, and it depends on the
    split: reporting the best of several splits is not valid.  The price is
    that only half of the instances are used for the test.

    With ``cross_fit`` the roles of the two halves are also swapped and each
    test is run at ``alpha / 2``; a candidate is excluded if either rejects.
    """
    S = np.asarray(S, dtype=np.float64)
    n, m_all = S.shape
    idx = _cands(S, candidates)
    keep = np.zeros(m_all, dtype=bool)
    if idx.size == 1:
        keep[idx] = True
        return keep
    binary = is_binary(S[:, idx])
    perm = np.random.default_rng(seed).permutation(n)
    h = n // 2
    halves = [(perm[:h], perm[h:])]
    level = alpha
    if cross_fit:
        halves.append((perm[h:], perm[:h]))
        level = alpha / 2.0
    ok = np.ones(idx.size, dtype=bool)
    X = S[:, idx]
    for a_idx, b_idx in halves:
        mean_a = X[a_idx].mean(axis=0)
        order = np.argsort(-mean_a)
        for k in range(idx.size):
            rival = order[0] if order[0] != k else order[1]
            p = _one_sided_pair_p(X[b_idx, k], X[b_idx, rival], binary)
            if p <= level:
                ok[k] = False
    if not ok.any():
        # every candidate was rejected against the leader of the other half; adding a
        # candidate cannot lower coverage, so return the overall sample leader
        ok[int(np.argmax(X.mean(axis=0)))] = True
    keep[idx] = ok
    return keep


def model_confidence_set(
    S: np.ndarray,
    alpha: float = 0.05,
    candidates: Optional[np.ndarray] = None,
    n_boot: int = 1000,
    seed: int = 0,
) -> np.ndarray:
    """Model confidence set of Hansen, Lunde and Nason (2011), max-t version.

    Sequential elimination: at each step every surviving hypothesis gets the
    statistic ``t_i = (mean of survivors - mean_i) / se_i`` (how much worse it
    is than the average survivor), with ``se_i`` from an i.i.d. bootstrap of the
    instances; the bootstrap distribution of ``max_i t_i`` under the null of
    equal means gives a p-value; if it is below ``alpha`` the hypothesis with
    the largest ``t_i`` is eliminated and the procedure repeats.  The survivors
    contain the best hypotheses with probability at least ``1 - alpha``
    asymptotically.  The guarantee is asymptotic and relies on a consistent
    bootstrap variance, which fails for hypotheses with (near-)zero variance of
    the relative score.
    """
    S = np.asarray(S, dtype=np.float64)
    n, m_all = S.shape
    idx = _cands(S, candidates)
    X = S[:, idx]
    rng = np.random.default_rng(seed)
    # bootstrap means of every column, shared by all elimination steps
    counts = rng.multinomial(n, np.full(n, 1.0 / n), size=n_boot).astype(np.float64)
    boot = counts @ X / n  # (B, m)
    mean = X.mean(axis=0)
    alive = np.ones(idx.size, dtype=bool)
    while alive.sum() > 1:
        a = np.flatnonzero(alive)
        d = mean[a].mean() - mean[a]  # positive = worse than the average survivor
        db = boot[:, a].mean(axis=1, keepdims=True) - boot[:, a]
        se = db.std(axis=0, ddof=1)
        se = np.where(se > 0, se, np.inf)
        t = d / se
        tb = (db - d) / se
        p = float((tb.max(axis=1) >= t.max()).mean())
        if p >= alpha:
            break
        alive[a[int(np.argmax(t))]] = False
    keep = np.zeros(m_all, dtype=bool)
    keep[idx[alive]] = True
    return keep


def inclusion_frequency(
    S: np.ndarray,
    membership: np.ndarray,
    candidates: Optional[np.ndarray] = None,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict:
    """How often each component belongs to the best-scoring hypothesis when the
    instances are resampled.

    This is the resampling ("stability") evidence commonly offered for a
    discovered circuit: re-run the selection on bootstrap copies of the data and
    record which components keep being chosen.  Returned are the inclusion
    frequency of each component and two-sided Clopper--Pearson limits for it
    (over the bootstrap draws, so they describe the resampling distribution of
    the selection, not the population faithfulness of any circuit).

    A component can be selected in every resample and still be dispensable --
    another circuit without it may be statistically indistinguishable from the
    best -- which is the distinction between stability and necessity that the
    confidence set of :mod:`psf.identify` is designed to expose.
    """
    S = np.asarray(S, dtype=np.float64)
    membership = np.asarray(membership, dtype=bool)
    n = S.shape[0]
    idx = _cands(S, candidates)
    X = S[:, idx]
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(n, np.full(n, 1.0 / n), size=n_boot).astype(np.float64)
    boot = counts @ X / n
    # break ties at random so that equal means do not favour low column indices
    boot = boot + 1e-12 * rng.standard_normal(boot.shape)
    win = idx[boot.argmax(axis=1)]
    inc = membership[win].sum(axis=0).astype(np.float64)
    return {
        "frequency": inc / n_boot,
        "lower": clopper_pearson_lcb(inc, n_boot, alpha / 2.0),
        "upper": clopper_pearson_ucb(inc, n_boot, alpha / 2.0),
        "winner_counts": np.bincount(win, minlength=S.shape[1]),
    }
