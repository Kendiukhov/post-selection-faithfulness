"""Adaptive circuit search (library of the first version).

Status
------
An independent audit of the first version (2026-12-18; ``CHANGELOG.md``,
"Corrections to the first version") found that ``Thresholdout`` as implemented
here is not the mechanism of Dwork et al. (2015) and that it spent its whole
budget on noise in the first paper's experiment (audit item B9).  The class is
kept, with unchanged arithmetic, so that the stored result can be reproduced; it
states the defect in its docstring and emits
:class:`psf.bounds.KnownDefectWarning` when an instance is created.  The second
version does not reuse a holdout: it scores the returned circuit once on fresh
prompts (:func:`psf.exact.exact_heldout_lcb`).

Circuit discovery in practice is *sequential*: a greedy pruner asks hundreds or
thousands of questions of the same evaluation set, and each question depends on
the answers to the previous ones.  A union bound over the questions actually
asked is then invalid, because the question set is itself random.  The module
holds:

``greedy_prune``      the search itself (an ACDC-style pruner), instrumented so
                      that queries can be counted and the search replayed under
                      different answering mechanisms;
``Thresholdout``      KNOWN DEFECT (B9), see above;
``reachable_log_size`` the log-cardinality of the set of circuits the search
                      could have returned, which is what a rigorous union bound
                      must pay for.  The function is correct.  The first
                      version's GPT-2 analysis combined it with a Gaussian
                      quantile, which does not give a finite-sample bound (audit
                      item B10, ``experiments/greedy_analysis.py``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

import numpy as np
from scipy.special import gammaln

from .bounds import _warn_known_defect

__all__ = ["Thresholdout", "greedy_prune", "reachable_log_size", "GreedyResult"]

_DEFECT_THRESHOLDOUT = (
    "Thresholdout as implemented here is not the mechanism of Dwork et al. (2015) and "
    "spends its budget on noise (audit item B9): one Laplace(2 sigma) draw per query "
    "replaces the persistent noisy threshold and the per-query noise, and once the budget "
    "is spent the training answer is returned without notice. There is no replacement; "
    "score the returned circuit once on fresh data with psf.exact.exact_heldout_lcb."
)


# ---------------------------------------------------------------------------
# reusable holdout
# ---------------------------------------------------------------------------


@dataclass
class Thresholdout:
    """KNOWN DEFECT (audit item B9): not the Thresholdout of Dwork, Feldman,
    Hardt, Pitassi, Reingold and Roth (*Science* 2015), and it spends its budget
    on noise; do not use.

    Two departures from the published mechanism.  (i) Every comparison uses one
    fresh Laplace(2 sigma) draw.  The published mechanism keeps a noisy
    threshold that persists from query to query and is redrawn only when the
    budget is charged, and adds separate noise to every comparison.  (ii) When
    the budget is spent, :meth:`query` returns the training answer without
    notice, where the published mechanism stops answering.  From that query on,
    a search "through the mechanism" is a search on the training data, and the
    privacy argument that protects the holdout does not apply to this code.

    Evidence.  With the parameters of the first paper's experiment (threshold
    0.04, sigma 0.01, budget 30) a comparison triggers with probability
    ``0.5 * exp(-0.04 / 0.02)`` = 6.8% even when the two answers are identical:
    42.7 expected triggers in the 631 queries of one search, against the budget
    of 30.  The stored experiment has ``thresholdout_budget_spent = 30.0`` in
    all 40 replicates, so its Thresholdout result is an artefact.

    Replacement: none.  The second version does not reuse a holdout; it scores
    the returned circuit once on fresh prompts and bounds it with
    :func:`psf.exact.exact_heldout_lcb`.

    The class is kept, with unchanged arithmetic, so that
    ``experiments/adaptive_study.py`` can be re-run.  Creating an instance emits
    :class:`psf.bounds.KnownDefectWarning`.  ``spent >= budget`` tells whether
    the fallback to training answers is active.

    What the code does.  ``train`` and ``holdout`` are per-instance score vectors
    for the query being asked.  The training answer is reported unless it
    differs from the holdout answer by more than ``threshold`` plus a
    Laplace(2 sigma) draw, in which case the holdout answer plus Laplace(sigma)
    noise is reported and one unit of budget is spent.
    """

    threshold: float = 0.04
    sigma: float = 0.02
    budget: int = 40
    rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(0))
    spent: int = 0
    n_queries: int = 0

    def __post_init__(self) -> None:
        # frames: _warn_known_defect <- __post_init__ <- generated __init__ <- caller
        _warn_known_defect(_DEFECT_THRESHOLDOUT, stacklevel=4)

    def query(self, train_scores: np.ndarray, holdout_scores: np.ndarray) -> float:
        """Answer one adaptive query and return the reported value.

        After ``budget`` triggers this returns the mean of ``train_scores``
        without notice (audit item B9).
        """
        self.n_queries += 1
        a_t = float(np.mean(train_scores))
        a_h = float(np.mean(holdout_scores))
        if self.spent >= self.budget:
            return a_t
        gamma = self.rng.laplace(0.0, 2.0 * self.sigma)
        if abs(a_h - a_t) > self.threshold + gamma:
            self.spent += 1
            return a_h + self.rng.laplace(0.0, self.sigma)
        return a_t


# ---------------------------------------------------------------------------
# greedy pruning search
# ---------------------------------------------------------------------------


@dataclass
class GreedyResult:
    path: list[np.ndarray]  # boolean masks over components, one per round
    reported: list[float]  # answer used by the search at each round
    removed: list[int]
    n_queries: int


def greedy_prune(
    score_fn: Callable[[np.ndarray], float],
    n_components: int,
    n_rounds: Optional[int] = None,
    start_mask: Optional[np.ndarray] = None,
    verbose: bool = False,
) -> GreedyResult:
    """Remove components one at a time, always dropping the one whose removal
    hurts the reported score least.

    ``score_fn(mask) -> float`` is the (possibly noisy, possibly mechanism-
    mediated) answer the searcher receives.  Every call is counted as one query.
    """
    mask = np.ones(n_components, dtype=bool) if start_mask is None else start_mask.copy()
    n_rounds = int(mask.sum()) if n_rounds is None else n_rounds
    path = [mask.copy()]
    reported = [score_fn(mask)]
    removed: list[int] = []
    n_q = 1
    for _ in range(n_rounds):
        alive = np.flatnonzero(mask)
        if alive.size == 0:
            break
        best, best_val = -1, -np.inf
        for j in alive:
            trial = mask.copy()
            trial[j] = False
            v = score_fn(trial)
            n_q += 1
            if v > best_val:
                best, best_val = int(j), v
        mask[best] = False
        removed.append(best)
        path.append(mask.copy())
        reported.append(best_val)
        if verbose:
            print(f"    removed {best}; reported score {best_val:.4f}; |c| = {mask.sum()}")
    return GreedyResult(path=path, reported=reported, removed=removed, n_queries=n_q)


def reachable_log_size(n_components: int, n_rounds: int) -> float:
    """``log |{ subsets reachable by removing at most n_rounds components }|``.

    A union bound that is valid for whatever the greedy search happens to return
    must cover this whole set, not just the queries that were issued.
    """
    N, d = int(n_components), int(min(n_rounds, n_components))
    ks = np.arange(0, d + 1)
    log_binom = gammaln(N + 1) - gammaln(ks + 1) - gammaln(N - ks + 1)
    mx = log_binom.max()
    return float(mx + np.log(np.exp(log_binom - mx).sum()))
