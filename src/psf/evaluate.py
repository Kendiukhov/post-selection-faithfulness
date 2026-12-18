"""Replicate-based evaluation of post-selection bounds on a cached score matrix
(driver of the first version).

Status
------
This is the driver that produced the stored results of the first version.  An
independent audit (2026-12-18; ``CHANGELOG.md``, "Corrections to the first
version") found two defects in the driver itself, and several in the methods it
runs.  The defaults are unchanged, because the stored results depend on them;
the corrected behaviour is selected by keyword:

* B6, cluster sampling.  Repeated draws of a template were merged into one
  cluster and the last cluster was truncated.  Corrected by
  ``run_replicates(..., cluster_labels="draw")``.
* B7, restricted selection.  The bootstrap bands were calibrated over every
  column even when the selection rule could choose only some of them.
  Corrected by ``default_methods(..., band_columns="feasible")``.

Of the methods in :func:`default_methods`, ``split`` (B4), ``conditional`` and
``hybrid`` (B1-B3) and ``boot-max-cluster`` (B5) have known defects and emit
:class:`psf.bounds.KnownDefectWarning` when they run.

The design that makes every number in the paper exact:

    the pooled score matrix *is* the population.

We treat the ``N`` cached evaluation instances as a discrete distribution and
draw analysis samples of size ``n`` i.i.d. **with replacement** from it.  The
population faithfulness ``theta(c)`` is then the pooled column mean -- known
exactly, with no oracle noise -- so measured coverage is exact rather than an
estimate contaminated by uncertainty about the truth.

Two sampling schemes are supported:

``iid``      draw instances i.i.d.  (target population: new instances from the
             same generator, including new templates only in so far as the
             pool's template mix represents them);
``cluster``  draw *clusters* (e.g. prompt templates) i.i.d. and then instances
             within them (target population: new templates).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

import numpy as np

from . import bounds as B
from .functional import influence_band, ratio_influence

__all__ = ["MethodSpec", "default_methods", "Selection", "run_replicates", "summarize"]


# ---------------------------------------------------------------------------
# selection rules
# ---------------------------------------------------------------------------


@dataclass
class Selection:
    """How the practitioner picks a circuit to report.

    ``kind`` is ``"argmax"`` (best of all columns) or ``"argmax_size_le"`` (best
    of the columns with ``sizes <= max_size``).  The first version also named a
    kind ``"argmax_within"``, which was never implemented and raises
    ``ValueError``.
    """

    kind: str = "argmax"  # "argmax" | "argmax_size_le"
    max_size: Optional[int] = None
    sizes: Optional[np.ndarray] = None

    def mask(self, m: int) -> np.ndarray:
        if self.kind == "argmax":
            return np.ones(m, dtype=bool)
        if self.kind == "argmax_size_le":
            assert self.sizes is not None and self.max_size is not None
            return self.sizes <= self.max_size
        raise ValueError(self.kind)

    def choose(self, point: np.ndarray) -> int:
        mk = self.mask(point.size)
        idx = np.flatnonzero(mk)
        return int(idx[np.argmax(point[idx])])


# ---------------------------------------------------------------------------
# methods
# ---------------------------------------------------------------------------


@dataclass
class MethodSpec:
    """One method of the comparison.

    ``valid`` records what the FIRST VERSION claimed (it is written to the
    stored results as ``claims_validity`` and is therefore left as it was).
    ``known_defect`` names the audit item(s) that refute the claim, or is
    ``None``.
    """

    name: str
    fn: Callable  # (S, alpha, ctx) -> (lcb_vector, selected_or_None)
    internal_selection: bool = False
    valid: bool = True  # whether the first version claimed post-selection validity
    needs: tuple[str, ...] = ()
    known_defect: Optional[str] = None  # audit item(s) refuting the claim, if any


_DEFECT_BAND_COLUMNS = (
    "default_methods(band_columns='all'), the behaviour of the first version and the "
    "default, calibrates the bootstrap band over every column although the selection rule "
    "can choose only some of them (audit item B7): the band is valid but wider than the "
    "declared selection requires, and comparisons between bands are confounded by columns "
    "that cannot be selected. Pass band_columns='feasible' to calibrate over the columns "
    "the rule can choose."
)
_DEFECT_CLUSTER_LABELS = (
    "run_replicates(scheme='cluster', cluster_labels='pool'), the behaviour of the first "
    "version and the default, merges repeated draws of a template into one cluster and "
    "truncates the last cluster (audit item B6): a replicate of 30 draws from 30 templates "
    "has about 19 distinct clusters. Pass cluster_labels='draw' for one cluster per draw."
)


def default_methods(
    family_size: Optional[int] = None,
    n_boot: int = 2000,
    log_prior: Optional[np.ndarray] = None,
    lo: float = 0.0,
    hi: float = 1.0,
    include: Optional[Sequence[str]] = None,
    band_columns: str = "all",
) -> list[MethodSpec]:
    """The comparison set of the first version.

    Methods with a known defect (audit of 2026-12-18; each emits
    :class:`psf.bounds.KnownDefectWarning` when it runs):

    ``split``             ``t`` interval on the held-out half; invalid for
                          scores near 0 or 1 (B4).  ``split-eb`` is valid.
    ``conditional``       returns ``point - 5`` (B1, B2).
    ``hybrid``            returns a two-sided ``1 - beta`` band limit (B1-B3).
    ``boot-max-cluster``  wild cluster bootstrap; under-covers for skewed
                          scores (B5).

    ``naive`` is the invalid baseline.  ``MethodSpec.valid`` still records what
    the first version claimed; ``MethodSpec.known_defect`` names the audit
    items.  For the corrected procedures see :mod:`psf.exact`.

    ``band_columns`` (audit item B7) decides over which columns the bootstrap
    bands (``boot-max``, ``boot-floored``, ``boot-max-cluster``) are calibrated
    when the selection rule is restricted, e.g. ``Selection("argmax_size_le")``:

    ``"all"`` (default)  every column of the score matrix.  This is the
        behaviour of the first version and it stays the default because stored
        results depend on it (the size-constrained rows of
        ``results/ioi/ioi_analysis.json`` and ``results/tiny/tiny_analysis.json``
        and the whole cluster section of the former).  The band is valid but
        wider than the declared selection requires, and the first paper's
        comparison of the i.i.d. and cluster bands under template sampling was
        confounded by it: on one IOI sample the 0.95 critical value was 5.00
        over all 840 columns and 3.09 over the 186 columns of size at most 8;
        the i.i.d. band, stored as covering 0.997, 0.997 and 0.954 under
        template sampling, covers 0.945 at n = 1000 and 0.860 at n = 2000 when
        it is calibrated over the feasible columns.  Emits
        :class:`psf.bounds.KnownDefectWarning` when the selection is restricted.
    ``"feasible"``       only the columns the selection rule can choose
        (corrected).  Columns outside that set get no bound (``nan``).  With an
        unrestricted selection the two settings coincide.

    The union and Occam bounds are not affected: their multiplicity is the
    ``family_size`` or ``log_prior`` that the caller declares.
    """
    if band_columns not in ("all", "feasible"):
        raise ValueError("band_columns must be 'all' or 'feasible'")

    def _band(S, ctx, band_fn):
        """Apply ``band_fn(X) -> (lcb, q)`` to the columns chosen by ``band_columns``."""
        m = S.shape[1]
        sel = ctx.get("selection")
        mask = None if sel is None else np.asarray(sel.mask(m), dtype=bool)
        if mask is None or mask.all():
            return band_fn(S)
        if band_columns == "all":
            B._warn_known_defect(_DEFECT_BAND_COLUMNS, stacklevel=4)
            return band_fn(S)
        sub, q = band_fn(S[:, mask])
        lcb = np.full(m, np.nan)
        lcb[mask] = sub
        return lcb, q

    def naive(S, alpha, ctx):
        return B.naive_lcb(S, alpha), None

    def union_hoeff(S, alpha, ctx):
        return B.hoeffding_lcb(S, alpha, family_size, lo, hi), None

    def union_eb(S, alpha, ctx):
        return B.empirical_bernstein_lcb(S, alpha, family_size, lo, hi), None

    def union_best(S, alpha, ctx):
        return B.union_lcb(S, alpha, family_size, lo, hi), None

    def occam(S, alpha, ctx):
        return B.occam_lcb(S, log_prior, alpha, lo, hi), None

    def boot_max(S, alpha, ctx):
        lcb, q = _band(S, ctx, lambda X: B.bootstrap_max_lcb(
            X, alpha, n_boot=n_boot, seed=ctx["seed"], return_q=True
        ))
        ctx["qhat"] = q
        return lcb, None

    def boot_max_cluster(S, alpha, ctx):
        lcb, q = _band(S, ctx, lambda X: B.cluster_bootstrap_max_lcb(
            X, ctx["clusters"], alpha, n_boot=n_boot, seed=ctx["seed"], return_q=True
        ))
        ctx["qhat_cluster"] = q
        return lcb, None

    def _split(S, alpha, ctx, method):
        sel = ctx["selection"]
        res = B.split_lcb(
            S,
            alpha,
            frac_select=0.5,
            select_fn=lambda Ssel: sel.choose(Ssel.mean(axis=0)),
            method=method,
            seed=ctx["seed"],
            lo=lo,
            hi=hi,
        )
        return res.lcb_selected, res.selected

    def split(S, alpha, ctx):
        # t-interval on the held-out half: the first paper's ``split``.
        # KNOWN DEFECT (audit item B4): invalid for scores near 0 or 1.
        return _split(S, alpha, ctx, "normal")

    def split_eb(S, alpha, ctx):
        # finite-sample version of the same idea (valid)
        return _split(S, alpha, ctx, "empirical_bernstein")

    def floored(S, alpha, ctx):
        lcb, q = _band(S, ctx, lambda X: B.floored_bootstrap_lcb(
            X, alpha, family_size=family_size, n_boot=n_boot, seed=ctx["seed"],
            lo=lo, hi=hi, return_q=True,
        ))
        return lcb, None

    def conditional(S, alpha, ctx):
        res = B.conditional_winner_lcb(
            S, alpha, feasible=ctx["selection"].mask(S.shape[1])
        )
        return res.lcb_selected, res.selected

    def hybrid(S, alpha, ctx):
        res = B.hybrid_winner_lcb(
            S, alpha, n_boot=max(500, n_boot // 2), seed=ctx["seed"],
            feasible=ctx["selection"].mask(S.shape[1]),
        )
        return res.lcb_selected, res.selected

    specs = [
        MethodSpec("naive", naive, valid=False),
        MethodSpec("union-hoeffding", union_hoeff),
        MethodSpec("union-eb", union_eb),
        MethodSpec("union-best", union_best),
        MethodSpec("occam", occam, needs=("log_prior",)),
        MethodSpec("boot-max", boot_max),
        MethodSpec("boot-floored", floored),
        MethodSpec("boot-max-cluster", boot_max_cluster, needs=("clusters",),
                   known_defect="B5"),
        MethodSpec("split", split, internal_selection=True, known_defect="B4"),
        MethodSpec("split-eb", split_eb, internal_selection=True),
        MethodSpec("conditional", conditional, internal_selection=True,
                   known_defect="B1, B2"),
        MethodSpec("hybrid", hybrid, internal_selection=True, known_defect="B1, B2, B3"),
    ]
    if log_prior is None:
        specs = [s for s in specs if s.name != "occam"]
    if include is None:
        # the cluster-robust band needs cluster labels, so it is opt-in
        specs = [s for s in specs if s.name != "boot-max-cluster"]
    else:
        specs = [s for s in specs if s.name in include]
    return specs


# ---------------------------------------------------------------------------
# replicate driver
# ---------------------------------------------------------------------------


def _draw_indices(
    N: int,
    n: int,
    rng: np.random.Generator,
    scheme: str,
    clusters: Optional[np.ndarray],
    n_clusters_draw: Optional[int],
) -> np.ndarray:
    """Row indices of one analysis sample (sampler of the first version).

    KNOWN DEFECT of the ``"cluster"`` scheme (audit item B6).  ``G`` clusters
    are drawn with replacement, but only row indices are returned, so the caller
    can label a row only by its cluster in the pool: two draws of the same
    template become one cluster in the analysis.  Each draw contributes
    ``ceil(n / G)`` rows and the concatenation is cut to ``n``, which shortens
    the last cluster (14 rows instead of 34 for n = 1000, G = 30).  The function
    is unchanged because the stored cluster results of the first version were
    produced with it; :func:`_draw_cluster_sample` is the corrected sampler.
    """
    if scheme == "iid":
        return rng.integers(0, N, size=n)
    if scheme == "cluster":
        assert clusters is not None
        uniq = np.unique(clusters)
        members = {u: np.flatnonzero(clusters == u) for u in uniq}
        G = n_clusters_draw or uniq.size
        chosen = rng.choice(uniq, size=G, replace=True)
        per = int(np.ceil(n / G))
        out = []
        for g in chosen:
            idx = members[g]
            out.append(rng.choice(idx, size=per, replace=True))
        return np.concatenate(out)[:n]
    raise ValueError(scheme)


def _draw_cluster_sample(
    n: int,
    rng: np.random.Generator,
    clusters: np.ndarray,
    n_clusters_draw: Optional[int],
) -> tuple[np.ndarray, np.ndarray]:
    """Corrected cluster sampler (audit item B6): ``(row indices, draw ids)``.

    ``G`` clusters are drawn with replacement from the clusters of the pool, as
    in the first version, and rows are drawn with replacement within each.  Two
    things differ from :func:`_draw_indices`:

    * every draw is its own cluster in the analysis (``draw ids`` run from 0 to
      ``G - 1``).  A template drawn twice is two independent sampling units of
      the design "templates i.i.d., then prompts within a template", exactly as
      two templates of a real study are;
    * the ``n`` rows are spread over the draws as evenly as possible (sizes
      differ by at most one), so no cluster is truncated.

    When ``G`` divides ``n`` the random stream is consumed exactly as in
    :func:`_draw_indices`, so the two samplers return the same rows and differ
    only in the labels.  If ``n < G`` only the first ``n`` draws receive a row.
    """
    clusters = np.asarray(clusters)
    uniq = np.unique(clusters)
    members = {u: np.flatnonzero(clusters == u) for u in uniq}
    G = n_clusters_draw or uniq.size
    chosen = rng.choice(uniq, size=G, replace=True)
    base, extra = divmod(n, G)
    rows, labels = [], []
    for k, g in enumerate(chosen):
        size = base + (1 if k < extra else 0)
        rows.append(rng.choice(members[g], size=size, replace=True))
        labels.append(np.full(size, k, dtype=np.int64))
    return np.concatenate(rows), np.concatenate(labels)


def run_replicates(
    S_pool: Optional[np.ndarray],
    n: int,
    R: int,
    methods: Sequence[MethodSpec],
    selection: Selection,
    alpha: float = 0.05,
    seed: int = 0,
    scheme: str = "iid",
    clusters: Optional[np.ndarray] = None,
    n_clusters_draw: Optional[int] = None,
    theta: Optional[np.ndarray] = None,
    progress: bool = False,
    sampler: Optional[Callable[[int, np.random.Generator], np.ndarray]] = None,
    cluster_labels: str = "pool",
) -> dict:
    """Run ``R`` independent analyses and record what each method reports.

    Either pass a cached ``S_pool`` (which is then treated as the population and
    sampled from i.i.d.) or a ``sampler(n, rng)`` that draws a fresh score matrix
    directly from a generative model; in the latter case ``theta`` must be given.
    Sampling on the fly avoids materialising a pool, which matters when the
    hypothesis class is large.

    ``cluster_labels`` (audit item B6) is used only with ``scheme="cluster"`` and
    decides which cluster labels the methods receive:

    ``"pool"`` (default)  the cluster ids of the pool.  This is the behaviour of
        the first version and it stays the default because the stored cluster
        results (``results/ioi/ioi_analysis.json``, section ``cluster``) were
        produced with it.  It is a bug: clusters are drawn with replacement, so
        two draws of the same template are merged into one cluster, and the
        last cluster is truncated.  With 30 draws from 30 templates a replicate
        has about 19 distinct clusters, not 30, and the cluster band is wider
        than the design warrants (mean width 0.102 against 0.072 at n = 1000
        and 0.085 against 0.058 at n = 2000 in the audit, 200 replications).
        Emits :class:`psf.bounds.KnownDefectWarning`.
    ``"draw"``            one cluster per draw, with the ``n`` instances spread
        evenly over the draws (corrected; :func:`_draw_cluster_sample`).

    Returns a dict of arrays, all of shape ``(R,)`` per method, plus the shared
    per-replicate quantities (selected index, point estimate, optimism).
    """
    if cluster_labels not in ("pool", "draw"):
        raise ValueError("cluster_labels must be 'pool' or 'draw'")
    if sampler is None and scheme == "cluster":
        if clusters is None:
            raise ValueError("scheme='cluster' needs the cluster labels of the pool")
        if cluster_labels == "pool":
            B._warn_known_defect(_DEFECT_CLUSTER_LABELS)
    if sampler is not None:
        if theta is None:
            raise ValueError("theta must be supplied when sampling on the fly")
        N, m = -1, np.asarray(theta).size
    else:
        S_pool = np.asarray(S_pool)
        N, m = S_pool.shape
        if theta is None:
            if scheme == "cluster":
                # the cluster sampler draws clusters uniformly and then instances
                # uniformly within them, so it targets the *unweighted* mean of
                # the per-cluster means, which differs from the pooled mean when
                # clusters have different sizes
                cl0 = np.asarray(clusters)
                theta = np.stack(
                    [S_pool[cl0 == u].mean(axis=0) for u in np.unique(cl0)]
                ).mean(axis=0).astype(np.float64)
            else:
                theta = S_pool.mean(axis=0).astype(np.float64)
    theta = np.asarray(theta, dtype=np.float64)
    theta_star = float(theta[selection.mask(m)].max())

    rng = np.random.default_rng(seed)
    out: dict = {
        "selected": np.zeros(R, dtype=np.int64),
        "point": np.zeros(R),
        "theta_selected": np.zeros(R),
        "optimism": np.zeros(R),
        "regret": np.zeros(R),
        "qhat": np.full(R, np.nan),
        "qhat_cluster": np.full(R, np.nan),
    }
    for ms in methods:
        out[f"lcb::{ms.name}"] = np.full(R, np.nan)
        out[f"cover::{ms.name}"] = np.zeros(R, dtype=bool)
        out[f"sel::{ms.name}"] = np.zeros(R, dtype=np.int64)
        # each method's own point estimate, so that "width" always compares
        # like with like even for methods that do their own selection
        out[f"point::{ms.name}"] = np.full(R, np.nan)

    for r in range(R):
        if sampler is not None:
            S = np.asarray(sampler(n, rng), dtype=np.float64)
            cl = None
        elif scheme == "cluster" and cluster_labels == "draw":
            # corrected sampler (audit item B6): one cluster per draw
            idx, cl = _draw_cluster_sample(n, rng, clusters, n_clusters_draw)
            S = S_pool[idx].astype(np.float64)
        else:
            idx = _draw_indices(N, n, rng, scheme, clusters, n_clusters_draw)
            S = S_pool[idx].astype(np.float64)
            cl = None if clusters is None else np.asarray(clusters)[idx]
        point = S.mean(axis=0)
        chat = selection.choose(point)
        out["selected"][r] = chat
        out["point"][r] = point[chat]
        out["theta_selected"][r] = theta[chat]
        out["optimism"][r] = point[chat] - theta[chat]
        out["regret"][r] = theta_star - theta[chat]

        ctx = {"seed": seed * 100003 + r, "clusters": cl, "selection": selection}
        for ms in methods:
            res, sel = ms.fn(S, alpha, ctx)
            if ms.internal_selection:
                c = int(sel)
                lcb = float(res)
            else:
                c = chat
                lcb = float(np.asarray(res)[chat])
            out[f"lcb::{ms.name}"][r] = lcb
            out[f"sel::{ms.name}"][r] = c
            out[f"point::{ms.name}"][r] = point[c]
            out[f"cover::{ms.name}"][r] = lcb <= theta[c] + 1e-12
        if "qhat" in ctx:
            out["qhat"][r] = ctx["qhat"]
        if "qhat_cluster" in ctx:
            out["qhat_cluster"][r] = ctx["qhat_cluster"]
        if progress and (r + 1) % max(1, R // 10) == 0:
            print(f"    replicate {r + 1}/{R}", flush=True)

    out["_meta"] = {
        "n": n,
        "sampled_on_the_fly": sampler is not None,
        "R": R,
        "alpha": alpha,
        "m": m,
        "N": N,
        "scheme": scheme,
        "theta_star": theta_star,
        "seed": seed,
        "cluster_labels": cluster_labels if (sampler is None and scheme == "cluster") else None,
    }
    return out


def summarize(res: dict, methods: Sequence[MethodSpec], alpha: float = 0.05) -> list[dict]:
    """Coverage, mean certified bound and mean width for each method."""
    rows = []
    R = res["_meta"]["R"]
    for ms in methods:
        lcb = res[f"lcb::{ms.name}"]
        cov = res[f"cover::{ms.name}"]
        pt = res[f"point::{ms.name}"]
        sel_idx = res[f"sel::{ms.name}"]
        rows.append(
            {
                "method": ms.name,
                "claims_validity": ms.valid,
                "coverage": float(np.mean(cov)),
                "coverage_se": float(np.sqrt(np.mean(cov) * (1 - np.mean(cov)) / R)),
                "mean_lcb": float(np.mean(lcb)),
                "median_lcb": float(np.median(lcb)),
                "mean_width": float(np.mean(pt - lcb)),
                "mean_point": float(np.mean(pt)),
                "frac_same_selection": float(np.mean(sel_idx == res["selected"])),
                "frac_uninformative": float(np.mean(lcb <= 0.0)),
            }
        )
    rows.append(
        {
            "method": "_selection",
            "claims_validity": None,
            "coverage": float("nan"),
            "coverage_se": float("nan"),
            "mean_lcb": float("nan"),
            "median_lcb": float("nan"),
            "mean_width": float("nan"),
            "frac_uninformative": float("nan"),
            "mean_optimism": float(np.mean(res["optimism"])),
            "mean_point": float(np.mean(res["point"])),
            "mean_theta_selected": float(np.mean(res["theta_selected"])),
            "mean_regret": float(np.mean(res["regret"])),
        }
    )
    return rows
