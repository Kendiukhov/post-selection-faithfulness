"""Circuit trials: what a circuit needs, what it can replace, and what the data
cannot tell.

A discovered circuit usually ends as one diagram and one faithfulness number.
The routines here turn the *scores of that circuit and of its rivals on fresh
prompts* into statements with error control:

* for each component, one of three verdicts --
  **necessary**   every rival that avoids the component is worse by more than
                  ``delta``;
  **replaceable** a named rival that avoids it is within ``delta``;
  **unresolved**  the data do not decide, and the number of prompts that would
                  is reported;
* **cut sets** -- sets of components of which every near-best circuit must
  contain at least one (the positive statement that remains when no single
  component is necessary because something else can take over).

Everything is computed from paired comparisons on shared prompts.  Two circuits
that give the same outcome on a prompt contribute nothing to the comparison, so
the information lies entirely in the *discordant* prompts, and the tests below
are exact or finite-sample valid whatever the correlation between circuits.

The incumbent and the rivals must be fixed without looking at the trial scores
(typically on a discovery or screening split).  The two verdicts behave in
opposite ways when the class of rivals grows.  A *necessary* verdict is relative
to the rivals supplied: it says that none of them can stand in, and it can be
overturned by a rival that was not tried.  A *replaceable* verdict names a
witness, so it remains true for every larger class of rivals -- provided the
witness was not chosen on the trial scores (the code corrects for the number of
rivals tried on the trial sample; a rival picked as the best scorer on the trial
prompts and then tested on them without correction is certified falsely far
more often than the nominal level).  Both verdicts are relative to the
incumbent, the tolerance, the score, the intervention and the prompt
distribution.

All guarantees here treat the trial prompts as i.i.d.: they concern new prompts
from the templates that were sampled.  For claims about new templates use the
template-level functions (``groups`` arguments, :func:`template_difference_bounds`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from typing import Optional, Sequence

import numpy as np
from scipy import stats

from .exact import betting_lcb, clopper_pearson_lcb, clopper_pearson_ucb, is_binary

__all__ = [
    "paired_difference_bounds",
    "template_difference_bounds",
    "pvalue_worse_by_more_than",
    "pvalue_within",
    "Verdict",
    "component_verdicts",
    "prompts_to_resolve",
    "minimal_cut_sets",
    "eps_best_set",
    "pairwise_table",
]


# --------------------------------------------------------------------------
# paired differences with a margin
# --------------------------------------------------------------------------


def _counts(a: np.ndarray, b: np.ndarray):
    """(n, n10, n01): instances, a-wins, b-wins, for binary paired columns."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return a.size, float(((a == 1) & (b == 0)).sum()), float(((a == 0) & (b == 1)).sum())


def paired_difference_bounds(a: np.ndarray, b: np.ndarray, alpha: float = 0.05):
    """Finite-sample lower and upper bounds on ``theta(a) - theta(b)``.

    Each bound holds with probability at least ``1 - alpha`` on its own (they
    are two one-sided statements, not a two-sided interval).

    *Binary scores.*  ``theta(a) - theta(b) = p10 - p01`` with ``p10`` the
    probability that ``a`` succeeds where ``b`` fails and ``p01`` the reverse.
    Both counts are binomial, so

        lower = CP_lower(n10; alpha/2) - CP_upper(n01; alpha/2),
        upper = CP_upper(n10; alpha/2) - CP_lower(n01; alpha/2)

    are valid by a union bound over two exact Clopper--Pearson statements.
    Their width is governed by the discordance ``p10 + p01``, not by the
    marginal variances: two circuits that almost always agree are compared
    sharply even if each is far from perfect.

    *Scores in [0, 1] that are not binary.*  The Maurer--Pontil
    empirical-Bernstein bound is applied to ``(a - b + 1) / 2``.
    """
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    if a.shape != b.shape:
        raise ValueError("a and b must be scored on the same instances")
    n = a.size
    if is_binary(a) and is_binary(b):
        _, n10, n01 = _counts(a, b)
        lo = float(clopper_pearson_lcb(n10, n, alpha / 2) - clopper_pearson_ucb(n01, n, alpha / 2))
        hi = float(clopper_pearson_ucb(n10, n, alpha / 2) - clopper_pearson_lcb(n01, n, alpha / 2))
        return lo, hi
    if n < 2:
        return -1.0, 1.0
    y = (a - b + 1.0) / 2.0
    L = np.log(2.0 / alpha)
    rad = np.sqrt(2.0 * y.var(ddof=1) * L / n) + 7.0 * L / (3.0 * (n - 1))
    return float(max(-1.0, 2.0 * (y.mean() - rad) - 1.0)), float(min(1.0, 2.0 * (y.mean() + rad) - 1.0))


def template_difference_bounds(a: np.ndarray, b: np.ndarray, groups: np.ndarray, alpha: float = 0.05):
    """Lower and upper bounds on ``theta_new(a) - theta_new(b)``, the difference
    in faithfulness on a new template, each valid at level ``alpha``.

    The per-template mean differences lie in ``[-1, 1]`` and are independent
    with common mean ``theta_new(a) - theta_new(b)``; each bound is the
    mixture-of-bets bound :func:`psf.exact.betting_lcb` applied to them after
    mapping to ``[0, 1]``.  Returns ``(lower, upper, per_template_differences)``.
    """
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    groups = np.asarray(groups)
    if a.shape != b.shape or groups.shape[0] != a.size:
        raise ValueError("a, b and groups must have one entry per instance")
    _, inv = np.unique(groups, return_inverse=True)
    diff = np.bincount(inv, weights=a - b) / np.bincount(inv)
    la = float(np.log(alpha))
    lo = 2.0 * betting_lcb(((diff + 1.0) / 2.0)[:, None], la)[0] - 1.0
    hi = 1.0 - 2.0 * betting_lcb(((1.0 - diff) / 2.0)[:, None], la)[0]
    return float(lo), float(hi), diff


def _invert(bound_exceeds, lo: float = -230.0, hi: float = 0.0, iters: int = 50) -> float:
    """Smallest level (as a p-value) at which ``bound_exceeds(alpha)`` holds,
    found by bisection on ``log alpha``; ``bound_exceeds`` must be monotone
    (true for large alpha).  Returns 1.0 if it never holds.  Levels below
    ``exp(lo)`` (1e-100) are not explored, and a numerical failure of the bound
    at an extreme level is treated as "does not hold", so the returned p-value
    is never smaller than the exact one."""

    def ok(al: float) -> bool:
        try:
            return bool(bound_exceeds(al))
        except (OverflowError, FloatingPointError, ValueError):
            return False

    if not ok(1.0 - 1e-12):
        return 1.0
    if ok(float(np.exp(lo))):
        return float(np.exp(lo))
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if ok(float(np.exp(mid))):
            hi = mid
        else:
            lo = mid
    return float(np.exp(hi))


def pvalue_worse_by_more_than(a: np.ndarray, b: np.ndarray, delta: float = 0.0) -> float:
    """P-value for ``H0: theta(a) - theta(b) <= delta``.

    Small values certify that rival ``b`` is worse than ``a`` by more than
    ``delta``.  For binary scores and ``delta = 0`` this is the exact
    conditional (McNemar) test; otherwise it is the level at which the lower
    bound of :func:`paired_difference_bounds` first exceeds ``delta``.
    """
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    if delta == 0.0 and is_binary(a) and is_binary(b):
        _, n10, n01 = _counts(a, b)
        d = n10 + n01
        return float(stats.binom.sf(n10 - 1, d, 0.5)) if d > 0 else 1.0
    return _invert(lambda al: paired_difference_bounds(a, b, al)[0] > delta)


def pvalue_within(a: np.ndarray, b: np.ndarray, delta: float) -> float:
    """P-value for ``H0: theta(a) - theta(b) >= delta``.

    Small values certify that rival ``b`` is within ``delta`` of ``a`` (a
    non-inferiority statement).  ``delta`` must be positive: equality can never
    be certified, only closeness.
    """
    if delta <= 0:
        raise ValueError("a positive tolerance is needed to certify that a rival is close")
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    return _invert(lambda al: paired_difference_bounds(a, b, al)[1] < delta)


def prompts_to_resolve(a: np.ndarray, b: np.ndarray, delta: float, alpha: float = 0.05,
                       beta: float = 0.2) -> Optional[float]:
    """Rough number of prompts needed to decide whether ``theta(a) - theta(b)``
    is above or below ``delta``, from the plug-in gap and discordance:

        n = 2 d ( sqrt(log(1/alpha)) + sqrt(log(1/beta)) )^2 / (gap - delta)^2 .

    Returns ``None`` when the estimated gap equals ``delta`` (no finite sample
    decides a difference of exactly ``delta``).  This is a planning figure, not
    a guarantee.
    """
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    gap = float(a.mean() - b.mean())
    d = float(np.abs(a - b).mean())
    if abs(gap - delta) < 1e-12:
        return None
    return float(2.0 * max(d, 1.0 / a.size) * (np.sqrt(np.log(1 / alpha)) + np.sqrt(np.log(1 / beta))) ** 2
                 / (gap - delta) ** 2)


# --------------------------------------------------------------------------
# three-way verdicts
# --------------------------------------------------------------------------


@dataclass
class Verdict:
    component: str
    verdict: str  # "necessary" | "replaceable" | "unresolved"
    p_necessary: float  # intersection-union p-value: every rival worse by more than delta
    p_replaceable: float  # Bonferroni-adjusted over the rivals: some rival within delta
    closest_rival: Optional[str]  # the best-scoring rival that avoids the component
    substitute: Optional[str]  # the rival certified within delta, if any
    drop_closest: float  # incumbent minus the best-scoring rival (point estimate, descriptive)
    drop_lower: float  # lower bound on the smallest drop over the rivals supplied
    drop_upper: float  # upper bound on the smallest drop over the rivals supplied
    n_rivals: int
    prompts_to_resolve: Optional[float] = None
    extra: dict = field(default_factory=dict)


def component_verdicts(
    s_inc: np.ndarray,
    rivals: Sequence[tuple],
    delta: float = 0.02,
    alpha: float = 0.05,
) -> list:
    """Verdicts for the components of an incumbent circuit.

    Parameters
    ----------
    s_inc
        Per-instance scores of the incumbent circuit on the trial prompts.
    rivals
        One entry ``(component_name, S_rivals, rival_names)`` per component:
        ``S_rivals`` is an ``(n, r)`` array with the scores of the ``r`` rivals
        that avoid the component, on the same prompts.
    delta
        Tolerance, positive: differences of at most ``delta`` in faithfulness
        are treated as negligible.  The verdicts are functions of simultaneous
        confidence bounds that do not involve ``delta``, so they remain valid
        for a tolerance chosen after seeing the table (see ``drop_lower`` and
        ``drop_upper``: necessary if and only if ``drop_lower > delta``,
        replaceable if and only if ``drop_upper < delta``).
    alpha
        Family-wise error level over all components and both kinds of verdict.

    Error control.  With ``K`` components each direction is run at level
    ``alpha / (2 K)``.

    * *necessary*: the null "some rival is within ``delta``" is a union of
      per-rival nulls, so the largest per-rival p-value is a valid p-value for
      it (intersection--union test): no correction for the number of rivals.
    * *replaceable*: the claim is existential, so the per-rival p-values are
      Bonferroni-adjusted over the rivals of the component.

    Hence the probability that any verdict in the returned list is false is at
    most ``alpha``, for i.i.d. trial prompts and rivals fixed independently of
    them.  A necessary verdict is a statement about the rivals supplied.
    """
    if delta <= 0:
        raise ValueError("delta must be positive: closeness within a tolerance can be certified, equality cannot")
    s_inc = np.asarray(s_inc, dtype=np.float64).reshape(-1)
    K = len(rivals)
    if K == 0:
        return []
    level = alpha / (2.0 * K)
    out = []
    for name, S_r, r_names in rivals:
        S_r = np.asarray(S_r, dtype=np.float64)
        if S_r.ndim == 1:
            S_r = S_r[:, None] if S_r.size else S_r.reshape(s_inc.size, 0)
        if S_r.ndim != 2 or S_r.shape[0] != s_inc.size:  # never reshape silently
            raise ValueError("S_rivals needs one row per trial prompt and one column per rival")
        r = S_r.shape[1]
        if r == 0:
            out.append(Verdict(name, "unresolved", 1.0, 1.0, None, None, np.nan, np.nan, np.nan, 0))
            continue
        p_worse = np.array([pvalue_worse_by_more_than(s_inc, S_r[:, k], delta) for k in range(r)])
        p_close = np.array([pvalue_within(s_inc, S_r[:, k], delta) for k in range(r)])
        # the strongest rival is the one with the highest sample mean; the
        # intersection-union p-value is the largest per-rival p-value
        k_closest = int(np.argmax(S_r.mean(axis=0)))
        p_nec = float(p_worse.max())
        k_sub = int(np.argmin(p_close))
        p_rep = float(min(1.0, r * p_close.min()))
        # Bounds on the smallest drop  min_r [theta(inc) - theta(r)]  that stay valid although
        # the rival that attains them is not known in advance: the smallest of the per-rival
        # lower bounds needs no correction (it is below the lower bound of the true minimiser),
        # the smallest of the per-rival upper bounds is taken at level / r (Bonferroni).
        lo = min(paired_difference_bounds(s_inc, S_r[:, k], level)[0] for k in range(r))
        hi = min(paired_difference_bounds(s_inc, S_r[:, k], level / r)[1] for k in range(r))
        if p_nec <= level:
            verdict, sub = "necessary", None
        elif p_rep <= level:
            verdict, sub = "replaceable", str(r_names[k_sub])
        else:
            verdict, sub = "unresolved", None
        out.append(
            Verdict(
                component=str(name),
                verdict=verdict,
                p_necessary=p_nec,
                p_replaceable=p_rep,
                closest_rival=str(r_names[k_closest]),
                substitute=sub,
                drop_closest=float(s_inc.mean() - S_r[:, k_closest].mean()),
                drop_lower=lo,
                drop_upper=hi,
                n_rivals=r,
                prompts_to_resolve=(
                    prompts_to_resolve(s_inc, S_r[:, k_closest], delta, level) if verdict == "unresolved" else None
                ),
            )
        )
    return out


# --------------------------------------------------------------------------
# cut sets
# --------------------------------------------------------------------------


def minimal_cut_sets(membership: np.ndarray, keep: np.ndarray, max_size: int = 3) -> list:
    """Minimal sets of components that intersect every member of a confidence set.

    ``membership`` is ``(m, P)`` boolean (hypothesis x component) and ``keep``
    marks the members of a confidence set that contains *all* best circuits
    with probability at least ``1 - alpha`` (``cover="all"`` in
    :func:`psf.identify.best_confidence_set`).  On that event every best
    circuit contains at least one component of each returned set, all at once:
    the statement follows from the single coverage event and costs no further
    multiplicity.  Sets of size one are the certified-necessary components;
    larger sets say "one of these is needed" when none is needed on its own.

    Only sets of at most ``max_size`` components are searched, and only minimal
    ones are returned (as tuples of component indices).
    """
    membership = np.asarray(membership, dtype=bool)
    mem = membership[np.asarray(keep, dtype=bool)]
    if mem.shape[0] == 0:
        raise ValueError("empty confidence set")
    P = mem.shape[1]
    found: list = []
    for size in range(1, max_size + 1):
        for combo in combinations(range(P), size):
            if any(set(prev) <= set(combo) for prev in found):
                continue
            if mem[:, list(combo)].any(axis=1).all():
                found.append(combo)
    return found


# --------------------------------------------------------------------------
# near-best sets
# --------------------------------------------------------------------------


def eps_best_set(
    S: np.ndarray,
    eps: float = 0.02,
    alpha: float = 0.05,
    candidates: Optional[np.ndarray] = None,
    cover: str = "each",
    groups: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Circuits that cannot be shown to be more than ``eps`` worse than another.

    A candidate ``a`` is excluded when, for some rival ``b``, the finite-sample
    lower bound on ``theta(b) - theta(a)`` (:func:`paired_difference_bounds`, at
    a Bonferroni-adjusted level) exceeds ``eps``.  The survivors contain every
    circuit whose faithfulness is within ``eps`` of the best
    (``theta(a) >= max theta - eps``):

    ``cover="each"``  each such circuit with probability at least ``1 - alpha``
                      (level ``alpha / (m - 1)`` per comparison);
    ``cover="all"``   all of them jointly (level ``alpha / (m (m - 1))``).

    Unlike the set of circuits not beaten at all (``eps = 0``), this set does
    not keep shrinking towards a single circuit as the sample grows: rivals that
    differ by less than ``eps`` are never separated, which is the point when
    differences of that size do not matter.

    Without ``groups`` the scores must be binary and the statement concerns new
    prompts from the sampled templates.  With ``groups`` (template labels) the
    lower bounds are computed from per-template mean differences
    (:func:`psf.exact.betting_lcb`) and "within ``eps`` of the best" refers to
    faithfulness on new templates.
    """
    S = np.asarray(S, dtype=np.float64)
    if groups is None and not is_binary(S):
        raise ValueError("eps_best_set needs binary scores")
    n, m_all = S.shape
    idx = np.arange(m_all) if candidates is None else (
        np.flatnonzero(candidates) if np.asarray(candidates).dtype == bool else np.asarray(candidates, int)
    )
    m = idx.size
    keep = np.zeros(m_all, dtype=bool)
    if m == 1:
        keep[idx] = True
        return keep
    if cover == "each":
        level = alpha / (m - 1)
    elif cover == "all":
        level = alpha / (m * (m - 1))
    else:
        raise ValueError("cover must be 'each' or 'all'")
    X = S[:, idx]
    if groups is not None:
        g = np.asarray(groups)
        if g.shape[0] != n:
            raise ValueError("groups must have one entry per row of S")
        _, inv = np.unique(g, return_inverse=True)
        G = int(inv.max()) + 1
        M = np.zeros((G, m))
        np.add.at(M, inv, X)
        M /= np.bincount(inv, minlength=G)[:, None]
        lower = np.empty((m, m))
        for a in range(m):  # lower bound on theta_new(b) - theta_new(a) for every b
            y = (M - M[:, [a]] + 1.0) / 2.0
            lower[a] = 2.0 * betting_lcb(y, float(np.log(level))) - 1.0
    else:
        W = (1.0 - X).T @ X  # W[a, b]: b succeeds, a fails
        lower = clopper_pearson_lcb(W, n, level / 2) - clopper_pearson_ucb(W.T, n, level / 2)  # theta(b) - theta(a)
    np.fill_diagonal(lower, -1.0)
    keep[idx] = (lower <= eps).all(axis=1)
    return keep


def pairwise_table(S: np.ndarray, ref: int) -> dict:
    """Gap, discordance and discordance information of every column against a
    reference column (binary scores): the quantities that decide how many
    prompts it takes to tell a circuit from the reference.

    ``gap = theta(ref) - theta(c)``; ``d = P(ref and c differ)``;
    ``r = gap / d``; ``info = d * kl((1 + r) / 2 || 1/2)`` nats per prompt.  To
    first order, as ``log(1 / level)`` grows, the reference excludes the column
    at level ``level`` after about ``log(1 / level) / info`` prompts (a median;
    the 90% point is roughly one and a half times larger at the levels that
    occur in practice, and another rival may exclude the column sooner).

    When the function is applied to a sample the plug-in value of ``info`` is
    biased upwards by about ``1 / (2 n)`` nats, so that two exactly tied
    circuits appear to be separable after a finite number of prompts.
    ``info_corrected`` subtracts that bias and is floored at zero; use it, and
    read it as "not resolvable from this sample" when it is zero.
    """
    S = np.asarray(S, dtype=np.float64)
    r_col = S[:, [ref]]
    gap = (r_col - S).mean(axis=0)
    d = np.abs(r_col - S).mean(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(d > 0, gap / d, 0.0)
        q = np.clip((1.0 + np.abs(r)) / 2.0, 0.5, 1.0)
        kl = np.where(q < 1.0, q * np.log(2 * q) + (1 - q) * np.log(2 * np.maximum(1 - q, 1e-300)), np.log(2.0))
    info = d * kl
    return {"gap": gap, "discordance": d, "share": r, "info": info,
            "info_corrected": np.maximum(info - 1.0 / (2.0 * S.shape[0]), 0.0)}
