"""psf -- Post-Selection-valid confidence bounds for mechanistic Faithfulness.

The names re-exported here are the bounds of the first version
(:mod:`psf.bounds`).  An independent audit (2026-12-18) found some of them to be
broken or invalid; they remain importable so that the stored results of the
first version can be reproduced, and they emit :class:`KnownDefectWarning` when
called:

    conditional_winner_lcb, hybrid_winner_lcb     broken (audit items B1-B3)
    cluster_bootstrap_max_lcb                      under-covers (B5)
    multiplicity_factor, effective_num_hypotheses  not measures of multiplicity (B8)
    split_lcb(method="normal")                     invalid for scores near 0 or 1 (B4)

``psf.adaptive.Thresholdout`` (B9) warns in the same way.  The corrections are
listed in ``CHANGELOG.md`` under "Corrections to the first version".  The second
version's procedures are in :mod:`psf.exact` (exact simultaneous, held-out and
template-level bounds) and :mod:`psf.identify` (confidence sets for the best
circuit of a class); they are imported from those modules, not from here.
"""

from .bounds import (  # noqa: F401
    BoundResult,
    KnownDefectWarning,
    bootstrap_max_lcb,
    bootstrap_max_quantile,
    cluster_bootstrap_max_lcb,
    column_stats,
    conditional_winner_lcb,
    effective_num_hypotheses,
    empirical_bernstein_lcb,
    floored_bootstrap_lcb,
    hoeffding_lcb,
    hybrid_winner_lcb,
    multiplicity_factor,
    naive_lcb,
    occam_lcb,
    size_stratified_log_prior,
    split_lcb,
    union_lcb,
    wsr_betting_lcb,
)

__version__ = "0.1.0"
