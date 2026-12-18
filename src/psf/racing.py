"""Racing circuits on shared prompts, with a guarantee that holds at any time.

Scoring ``m`` candidate circuits on ``n`` prompts costs ``m * n`` forward
passes, most of them spent on candidates that were clearly beaten after a few
dozen prompts.  A *race* feeds the prompts in batches, compares every pair of
surviving circuits on the prompts both have seen, and stops evaluating a
circuit as soon as some rival has beaten it convincingly.

The comparison is a sequential sign test on the discordant prompts.  For the
ordered pair (a, b) let ``w`` be the number of prompts so far on which ``b``
succeeded and ``a`` failed, and ``l`` the reverse.  Under
``H0: theta(a) >= theta(b)`` each discordant prompt is a ``b``-win with
probability at most 1/2, so for every ``pi > 1/2`` the likelihood ratio
``(2 pi)^w (2 (1 - pi))^l`` is a non-negative supermartingale, and so is its
average over ``pi`` uniform on (1/2, 1],

    M(w, l) = 2^(w + l + 1) * B(w + 1, l + 1) * P( Beta(w + 1, l + 1) > 1/2 ).

By Ville's inequality ``P(sup_t M_t >= 1/a) <= a`` under ``H0``, whatever rule
is used to stop.  Eliminating ``a`` when ``M >= (m - 1) / alpha`` for some
rival, with ``m`` the number of circuits at the start of the race, therefore
removes *each fixed* best circuit with probability at most ``alpha``, at every
sample size simultaneously and for any batch schedule: the surviving set is a
confidence set for the best circuit that is valid under optional stopping.
When several circuits are exactly tied for best the chance of losing at least
one of them can exceed ``alpha``; the threshold ``m (m - 1) / alpha``
(``cover="all"``) keeps all of them jointly, and is the one to use when
statements about components are read off the surviving set.

The guarantees assume that the prompts arrive as an i.i.d. stream (each new
prompt has the population law given the past) and that scores are binary.
Mixtures of likelihood ratios and Ville's inequality are classical (Ville,
1939; Robbins, 1970); racing with elimination goes back to Maron and Moore
(1994); sequential confidence sets for the best model built from pairwise
e-processes are due to Arnold, Gavrilopoulos, Schulz and Ziegel (2024).

:func:`race` replays a race on a stored score matrix and reports how many
forward passes it would have used.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from scipy import stats
from scipy.special import betaln, gammaln, logsumexp

from .exact import is_binary

__all__ = ["log_sign_evalue", "race", "leader_bet_set"]


def log_sign_evalue(w, l) -> np.ndarray:
    """``log M(w, l)`` for the mixture sign-test supermartingale (see module
    docstring); ``w`` counts wins of the challenger, ``l`` wins of the
    defender.  ``M(0, 0) = 1``."""
    w = np.asarray(w, dtype=np.float64)
    l = np.asarray(l, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = (w + l + 1.0) * np.log(2.0) + betaln(w + 1.0, l + 1.0) + stats.beta.logsf(0.5, w + 1.0, l + 1.0)
    bad = ~np.isfinite(out)
    if np.any(bad):
        # the beta tail underflowed (very few wins against very many losses); use the exact
        # finite sum  M(w, l) = w! l! / (w + l + 1)! * sum_{k <= w} binom(w + l + 1, k)
        shape = np.shape(out)
        flat = np.array(out, dtype=np.float64).reshape(-1)
        wb, lb = (np.broadcast_to(x, shape).reshape(-1) for x in (w, l))
        for i in np.flatnonzero(~np.isfinite(flat)):
            wi, li = float(wb[i]), float(lb[i])
            k = np.arange(0.0, wi + 1.0)
            tot = gammaln(wi + li + 2.0)
            flat[i] = (gammaln(wi + 1.0) + gammaln(li + 1.0) - tot
                       + logsumexp(tot - gammaln(k + 1.0) - gammaln(wi + li + 2.0 - k)))
        out = flat.reshape(shape)
    return out


def race(
    S: np.ndarray,
    alpha: float = 0.05,
    batch: int = 16,
    candidates: Optional[np.ndarray] = None,
    order: Optional[np.ndarray] = None,
    seed: int = 0,
    min_alive: int = 1,
    cover: str = "each",
) -> dict:
    """Replay a race over the columns of a binary score matrix.

    Parameters
    ----------
    S
        ``(n, m)`` binary scores (all circuits on the same prompts).
    alpha
        Probability with which a best circuit may be eliminated at any time.
    batch
        Prompts per round.  A circuit eliminated after a round is not evaluated
        on later rounds.
    candidates
        Columns that take part (default: all).
    order
        Order in which the prompts are fed (default: a random permutation).
    min_alive
        Stop when this many circuits are left.
    cover
        ``"each"``: each fixed best circuit survives with probability at least
        ``1 - alpha`` (threshold ``(m - 1) / alpha``).  ``"all"``: all best
        circuits survive jointly (threshold ``m (m - 1) / alpha``).

    Returns a dict with ``alive`` (boolean mask over the columns of ``S``: the
    anytime-valid confidence set at the end), ``eliminated_at`` (number of
    prompts each circuit was evaluated on), ``passes`` (total forward passes
    used), ``passes_full`` (``m * n``, the cost without racing) and
    ``history`` (prompts seen, circuits alive) per round.
    """
    S = np.asarray(S, dtype=np.float64)
    if not is_binary(S):
        raise ValueError("race needs binary scores")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie in (0, 1)")
    if cover not in ("each", "all"):
        raise ValueError("cover must be 'each' or 'all'")
    n, m_all = S.shape
    idx = np.arange(m_all) if candidates is None else (
        np.flatnonzero(candidates) if np.asarray(candidates).dtype == bool else np.asarray(candidates, int)
    )
    m = idx.size
    X = S[:, idx]
    if order is None:
        order = np.random.default_rng(seed).permutation(n)
    # m is the number of circuits at the start; it is not reduced as circuits leave
    thr = np.log((m - 1) * (m if cover == "all" else 1) / alpha) if m > 1 else np.inf
    W = np.zeros((m, m))  # W[a, b] = prompts (seen by both) where b succeeded and a failed
    alive = np.ones(m, dtype=bool)
    seen = np.zeros(m, dtype=np.int64)
    history = []
    for s0 in range(0, n, batch):
        rows = order[s0: s0 + batch]
        a = np.flatnonzero(alive)
        if a.size <= max(min_alive, 1):
            break
        xb = X[np.ix_(rows, a)]
        W[np.ix_(a, a)] += (1.0 - xb).T @ xb
        seen[a] += rows.size
        logM = log_sign_evalue(W[np.ix_(a, a)], W[np.ix_(a, a)].T)
        np.fill_diagonal(logM, -np.inf)
        beaten = (logM >= thr).any(axis=1)
        # Not reachable for alpha < 1: the alive circuit with the most successes has w <= l
        # against every alive rival, hence M <= 1.  Kept as a guard; sparing a circuit can
        # only enlarge the surviving set.
        if beaten.all():
            beaten[int(np.argmax(X[order[: s0 + batch]][:, a].sum(axis=0)))] = False
        alive[a[beaten]] = False
        history.append((int(min(s0 + batch, n)), int(alive.sum())))
    out_alive = np.zeros(m_all, dtype=bool)
    out_alive[idx[alive]] = True
    seen_all = np.zeros(m_all, dtype=np.int64)
    seen_all[idx] = seen
    return {
        "alive": out_alive,
        "eliminated_at": seen_all,
        "passes": int(seen.sum()),
        "passes_full": int(m * n),
        "saving": float(1.0 - seen.sum() / (m * n)),
        "history": history,
    }


def leader_bet_set(
    S: np.ndarray,
    alpha: float = 0.05,
    candidates: Optional[np.ndarray] = None,
    batch: int = 16,
    n_orders: int = 1,
    seed: int = 0,
    return_wealth: bool = False,
    cover: str = "each",
):
    """Confidence set for the best circuit from one predictable bet per candidate.

    For every candidate ``r`` a single wealth process bets, prompt after prompt,
    that the current empirical leader among the *other* candidates beats ``r``.
    Before each batch of prompts the rival ``s`` (the leader so far, or the
    runner-up if ``r`` itself leads) and the stake are fixed from the prompts
    already seen: with ``w`` past prompts won by ``s`` against ``r`` and ``l``
    lost, put ``q = max(1/2, (w + 1/2) / (w + l + 1))``.  On each new prompt
    where the two disagree the wealth is multiplied by ``2 q`` if ``s`` wins and
    by ``2 (1 - q)`` if ``r`` wins; nothing happens when they agree.

    If ``r`` is a best circuit, every rival wins a disagreement with probability
    at most 1/2, so the wealth is a non-negative supermartingale whatever the
    rule that picks the rival and the stake from the past.  By Ville's
    inequality it ever exceeds ``1 / alpha`` with probability at most
    ``alpha``.  The candidates whose wealth never reached ``1 / alpha`` therefore
    form a set that contains *each* best circuit with probability at least
    ``1 - alpha``, at every sample size.  The threshold carries no factor for
    the number of rivals; the price of not knowing which rival to test against
    is paid in the prompts it takes for the leader to settle, and there is no
    guarantee relative to the best rival in hindsight (a uniform average over
    rivals has one, at a cost of at most ``log(m - 1)`` in log-wealth).
    Betting on a plug-in choice made from the past is the non-anticipating
    device of Robbins and Siegmund (1972).

    The coverage is per best circuit.  With several exactly tied best circuits
    at least one of them is lost with probability up to their number times
    ``alpha``; ``cover="all"`` uses the threshold ``m / alpha`` and keeps all of
    them jointly, which is what statements about components need.

    If every wealth crossed the threshold (probability at most ``alpha`` when
    the model holds) the empirical leader is returned instead of an empty set;
    enlarging the set cannot reduce coverage.

    The result depends on the order in which prompts are processed.  With
    ``n_orders > 1`` the *final* wealths of several random orders are averaged
    (an average of e-values is an e-value) and compared with ``1 / alpha``; the
    anytime property is then given up for a more stable answer at the final
    sample size.

    Binary scores only.  Returns the boolean mask of surviving candidates (and
    the log-wealths if ``return_wealth``).
    """
    S = np.asarray(S, dtype=np.float64)
    if not is_binary(S):
        raise ValueError("leader_bet_set needs binary scores")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie in (0, 1)")
    if cover not in ("each", "all"):
        raise ValueError("cover must be 'each' or 'all'")
    n, m_all = S.shape
    idx = np.arange(m_all) if candidates is None else (
        np.flatnonzero(candidates) if np.asarray(candidates).dtype == bool else np.asarray(candidates, int)
    )
    m = idx.size
    keep = np.zeros(m_all, dtype=bool)
    if m == 1:
        keep[idx] = True
        return (keep, np.zeros(1)) if return_wealth else keep
    X = S[:, idx]
    rng = np.random.default_rng(seed)
    thr = np.log((m if cover == "all" else 1.0) / alpha)
    arange = np.arange(m)
    finals, sups = [], []
    for _ in range(max(1, n_orders)):
        order = rng.permutation(n)
        W = np.zeros((m, m))  # W[a, b] = past prompts where b succeeded and a failed
        wins = np.zeros(m)
        logw = np.zeros(m)
        best = np.zeros(m)
        for s0 in range(0, n, batch):
            xb = X[order[s0: s0 + batch]]
            # rival of each candidate, from the past only: the leader, or the runner-up for the leader
            lead = np.argsort(-wins, kind="stable")[:2]
            rival = np.where(arange == lead[0], lead[1], lead[0])
            w_past = W[arange, rival]
            l_past = W[rival, arange]
            q = np.maximum(0.5, (w_past + 0.5) / (w_past + l_past + 1.0))
            xr = xb[:, rival]  # (b, m): the rival's outcomes, column per candidate
            w_b = ((xr == 1) & (xb == 0)).sum(axis=0)
            l_b = ((xr == 0) & (xb == 1)).sum(axis=0)
            logw = logw + w_b * np.log(2.0 * q) + l_b * np.log(2.0 * (1.0 - q))
            best = np.maximum(best, logw)
            W += (1.0 - xb).T @ xb
            wins += xb.sum(axis=0)
        finals.append(logw)
        sups.append(best)
    if n_orders <= 1:
        stat = sups[0]
    else:
        f = np.stack(finals)
        stat = np.log(np.mean(np.exp(f - f.max(axis=0)), axis=0)) + f.max(axis=0)
    keep[idx] = stat < thr
    if not keep.any():
        # every wealth crossed the threshold (probability at most alpha under the model):
        # return the empirical leader instead of an empty set; this cannot reduce coverage
        keep[idx[int(np.argmax(X.mean(axis=0)))]] = True
    return (keep, stat) if return_wealth else keep
