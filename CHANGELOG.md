# Changelog

## Unreleased (second version)

An audit of the first version (0.1.0, the archived release), carried out with
language models, was made on 2026-12-18. It found that several procedures are numerically broken or
statistically invalid, and that a number of statements in the first paper are
contradicted by its own stored results. This section records what was found and
what was done. Labels such as B4 or D13 are the item numbers of the audit.

The stored results of the first version must remain reproducible. No defective
procedure was therefore deleted, and none computes anything different. Each
states its defect at the top of its docstring and emits `KnownDefectWarning`
when it is called. The procedures that replace them are in the new modules
`psf.exact` (exact simultaneous, held-out and template-level bounds) and
`psf.identify` (confidence sets for the best circuit of a class).

### New in the second version

- `psf.exact`: exact (Clopper-Pearson) and Chernoff-Hoeffding simultaneous bounds with priors;
  held-out bounds; template-level bounds (Chernoff-Hoeffding, product and mixture-of-bets forms);
  the template ceilings, including one under a bound on the intra-template correlation.
- `psf.identify`: exact paired p-values on shared prompts; confidence sets for the best circuit
  of a class with three thresholds (one best circuit, the core of all best circuits, all best
  circuits); template-level paired p-values; necessity intervals; sample-size formulas.
- `psf.trials`: paired bounds with a margin; three-way component verdicts with simultaneous
  bounds on the smallest drop over the rivals; near-best sets at prompt and template level;
  cut sets.
- `psf.racing`: anytime-valid leader-bet confidence sets and racing, with joint coverage options.
- `psf.sizing` (formerly `psf.select`, renamed because it shadowed a standard-library module):
  the fixed-sequence size rule, the rank rule with an expected-faithfulness guarantee, and the
  usual rule for comparison.
- `psf.lm`, `psf.lm_edges`, `psf.lmtasks`: a counterfactual patching engine for GPT-2 at the level
  of heads and MLP layers, heads and neurons, or edges; attribution patching, its
  integrated-gradients variant, learned hard-concrete masks and node-level ACDC; five tasks with
  screened templates.
- `PROTOCOL.md`: the analysis protocol fixed before the language-model experiments, with every
  amendment and its time.
- Experiments added after an internal review (PROTOCOL.md, amendments of 06:00 and 06:10):
  `experiments/trial_controls.py` (the incumbent plus each nominated substitute, scored on the
  trial prompts; strict replaceability in `analyze_trials.py`); `experiments/calibrate_sizes.py`
  and the GPT-2 medium replication of T1 and T2; a bootstrap over discovery samples and the
  published circuit under all four scores in `analyze_rivals.py`; `selection_cached.py --score agree`.
- Tests: `tests/test_exact.py`, `test_identify.py`, `test_sizing.py`, `test_templates_and_core.py`,
  `test_lm.py`, `test_lm_reference.py` (an independent reference implementation of the patching
  engine), `test_lm_edges.py`, `test_lmtasks.py`, `test_groundtruth.py`.

### Corrections to the first version

#### Errors that change a conclusion of the first paper

1. **The headline coverage figure is largely not an effect of the search alone (B4,
   D13).** The first paper attributed its headline, "the usual interval covers
   59%, the band 99%" at the selected IOI circuit (840 circuits, n = 1000), to
   the search; most of the shortfall is the failure of a normal-theory (t)
   interval for a binary score near 1, which occurs for a circuit fixed in
   advance. In the corrected decomposition (500 replications, n = 1000;
   `results/selection/selection_cached.json`, `results/selection_cached.log`)
   the t interval covers 0.856 for the best circuit fixed in advance and 0.616
   at the selected circuit, an exact binomial bound at the selected circuit with
   no correction for the search covers 0.880, and the selection optimism is
   +0.0015: of the 33.4 points by which the t interval falls short of 0.95,
   26.4 disappear when the bound is made exact with the selection unchanged
   and 7.0 are due to selection; taken in the other order, the search lowers
   the t interval's coverage from 0.856 to 0.616 (24 points). The two defects
   interact.
   Replaced by the exact bounds of `psf.exact`; `exact_union_lcb` certifies
   0.9865 with coverage 1.000 in this setting, against 0.969 for the
   empirical-Bernstein union bound of the first version.
2. **Sample splitting as implemented under-covers (B4, D5).** The first paper's
   `split` put a t interval on the held-out half, so a selected circuit that is
   perfect on that half is certified at its point estimate; the stored coverage
   is 0.657 to 0.866 at the IOI arg-max and 0.157 to 0.837 on the equality
   model, at a nominal 0.95. The statement that splitting is valid for
   arbitrary selection holds for `split-eb` only. Replaced by an exact bound on
   the held-out half (`psf.exact.exact_heldout_lcb`, now the default of
   `split_lcb`), which covers 1.000, 0.996 and 0.986 at n = 250, 1000 and 2000
   in the re-analysis of the IOI matrix; `split_lcb(method="normal")` is kept
   and warns.
3. **The template-level results do not hold as stated (B5, B6, B7, D8, D23).**
   The wild cluster bootstrap of `cluster_bootstrap_max_lcb` under-covers for
   skewed scores (0.823, 0.833 and 0.875 for 15, 25 and 50 clusters at
   theta = 0.9 on the first paper's own synthetic design, where a pairs cluster
   bootstrap-t covers 0.953 to 0.963; the stored study at theta = 0.7 has 0.910
   to 0.957), and its floor of 1/n on the standard error certifies a perfect
   circuit above the most that G templates can certify. The IOI cluster
   experiment was confounded twice: the replicate driver merged repeated draws
   of a template (about 19 distinct clusters per replicate instead of 30, and a
   cluster band of width 0.102 instead of 0.072 at n = 1000), and both bands
   were calibrated over all 840 circuits although the selection was restricted
   to the 186 circuits of at most 8 heads, which is why the i.i.d. band appeared
   to cover (stored 0.997, 0.997, 0.954; 0.945 at n = 1000 and 0.860 at
   n = 2000 when calibrated over the 186). Replaced by
   `psf.exact.template_lcb` and `psf.exact.template_ceiling`; the driver has
   corrected options (see "Changed in the library"), with the old behaviour
   kept as the default.

#### Procedures that were broken, and results that were artefacts

4. **Selective and hybrid intervals (B1, B2, B3, D2, D4).**
   `conditional_winner_lcb` returns `point - 5` whenever the standard error is
   below about 0.13, because a clipped survival function underflows and the
   bisection returns the lower end of its search range; `hybrid_winner_lcb`
   then returns the limit of a two-sided 99.5% bootstrap band, which is wider
   than the band of `bootstrap_max_lcb`; both certify a winner with zero sample
   variance at its point estimate (stored coverage of the hybrid at the IOI
   arg-max: 0.177, 0.469, 0.791 and 0.983 at n = 250, 500, 1000 and 2000, at a
   nominal 0.95; the conditional interval has the same except 0.986 at
   n = 2000); and the hybrid is not the construction of Andrews, Kitagawa and
   McCloskey even with correct numerics. No statement of the first paper about
   selective intervals stands
   (stored width 5.0000 in all 12 synthetic configurations, the three with a
   clear winner included; "-2.959" in Table 1). There is no selective interval
   in the second version; use `psf.exact.exact_union_lcb`,
   `psf.exact.exact_heldout_lcb` or `psf.identify.best_confidence_set`.
5. **"Effective number of hypotheses" (B8).** On IOI the bootstrap-t critical
   value is set by a lattice of near-degenerate columns (it was exactly 5.0000
   on one sample), so `kappa` (`multiplicity_factor`) and
   `effective_num_hypotheses` do not measure multiplicity: the stored values of
   the latter are 2.0e5 to 1.1e8 for the 840 IOI circuits and 49 to 864,
   depending on the sample size, for the 435 hypotheses of the equality model,
   each computed from a single sample. The first paper noted that `kappa`
   exceeds the Bonferroni factor on IOI but kept both diagnostics; the second
   version has neither.
6. **Thresholdout (B9, D17).** `psf.adaptive.Thresholdout` is not the mechanism
   of Dwork et al. (2015): it uses one Laplace(2 sigma) draw per query in place
   of a persistent noisy threshold plus per-query noise, and it returns the
   training answer without notice once its budget is spent. With the
   experiment's parameters (threshold 0.04, sigma 0.01) a comparison triggers
   with probability 6.8% when the two answers are identical, 42.7 expected
   triggers in 631 queries against a budget of 30; the stored run spent the
   whole budget in all 40 replicates, so the Thresholdout arm of the adaptive
   study is an artefact. No replacement; the second version scores the returned
   circuit once on fresh prompts (`psf.exact.exact_heldout_lcb`).
7. **"Reachable set" bound on GPT-2 (B10).** `experiments/greedy_analysis.py`
   applies a normal quantile at tail `alpha * exp(-41.6)` (9.10) to an
   influence-function standard error from 200 prompts and labels the result
   "valid, but vacuous"; it is not a finite-sample bound. (The tiny-model version in
   `experiments/adaptive_study.py` is a genuine empirical-Bernstein bound.) Not
   corrected; the greedy-pruning experiment is not part of the second version.
8. **Greedy pruning on GPT-2 (B11, D15).** `experiments/ioi_greedy.py`
   recomputes the ablation means from each prompt set's own corrupted prompts
   (13 to 21 per template in the search set, 90 to 110 in the evaluation set),
   so the reported gap between search and held-out scores mixes selection with a
   shift of the baseline; the paper's protocol section says the ablation values
   are frozen. Not corrected, for the same reason.

#### Smaller defects

9. **Betting bound (B12; fixed).** `wsr_betting_lcb` returned the smallest grid
   point that was not rejected and was therefore too large by up to one grid
   step (+0.0009 at `grid=400`, +0.013 at `grid=50`); it now returns the largest
   rejected grid point. Its docstring described an average over orderings that
   the code does not compute. The function was used in one test only.
10. **Absolute floors (B13; fixed in one place, documented elsewhere).**
    `floored_bootstrap_lcb` accepted `lo` and `hi` but applied its floor `1/n`
    and its degeneracy test in raw score units; it now rescales to `[0, 1]`
    first. Results for scores in `[0, 1]`, the only range the experiments used,
    are unchanged. The floor `var_floor / n` of the other bootstrap functions
    still presumes scores in `[0, 1]`; this is now stated in their docstrings.
11. **Tests of the ratio metric (B14; fixed).** `ratio_band`, which produced the
    first paper's ratio results, had no test: the test named after it exercised
    `influence_band`. The test is renamed and a coverage test of `ratio_band` is
    added. The ratio experiment on the induction model is degenerate (all
    stored widths are 0.0).
12. **Seeds and labels in the experiment scripts (B15; documented, not
    changed, because the stored results depend on them).**
    `experiments/synthetic_study.py` uses one seed for all correlations and for
    the flat and clear-winner configurations of the same size;
    `experiments/ioi_analysis.py` has colliding seed arithmetic in its
    pre-registration section and labels its cluster rows `"argmax"` although the
    selection is "at most 8 heads"; `experiments/make_tables.py` can print
    `$+-0.000$`; `np.trapz` is deprecated in NumPy 2.
13. **Found while documenting.** `hybrid_winner_lcb` raises `KeyError` when only
    one hypothesis is feasible; the docstring of `multiplicity_factor` said the
    reference column is the arg-max column, while the code uses the
    non-degenerate column of median variance; `Selection` named a kind
    `"argmax_within"` that was never implemented. All three are documented, none
    is changed.

#### Statements of the first paper or README that its stored results or code contradict

These are errors of the text; the code and the stored results are as described.

* D1. The appendix says the standard deviation is floored at 1e-4. The code
  floors the variance at `1/n`; no `1e-4` exists in the code.
* D3. The caption of Table 2 and the text say that every corrected bound holds
  its level. The same table has `split` at 0.31, 0.77 and 0.84 on the equality
  model; the stored hybrid and conditional coverages there are 0.33 to 0.78.
* D4. The text says the conditional interval appears in Table 2; the table has
  no such column.
* D6. The caption of Figure 3(a) says the naive interval does not improve with
  n. The stored coverage is 0.169, 0.340, 0.589 and 0.740.
* D7. The caption of Figure 3(b) says the naive curve lies above the truth at
  every budget. In the stored frontier the naive point is below the truth at 28
  of 43 budgets, and the naive lower bound exceeds the truth at none.
* D9. The limitations section puts the shortfall of the cluster band at about
  three points for 25 clusters and none from 50 clusters. The stored synthetic
  study has 0.923 at 50 clusters, and no table is generated from it.
* D10. The caption of Table 3 says splitting overtakes the band when the class
  is large and uncorrelated. The band certifies more in all nine rows (0.792
  against 0.770 at m = 2000, rho = 0); splitting certifies more only in the
  clear-winner configurations, which are not in the table.
* D11. The text says the Gaussian formula tracks simulated binary scores
  closely. The simulation's rho is the correlation of the latent Gaussian
  copula (score correlations 0.163, 0.370 and 0.687 for 0.3, 0.6 and 0.9); at
  m = 1000 and rho = 0.9 the simulation gives 0.359 against 0.742 from the
  formula.
* D12. The abstract's "in our experiments ... 0.6%" is the closed form
  `0.95 ** 100`; the simulation gave 0.2%.
* D14. The design effect of 4.6 is Kish's formula at the class-median
  intra-cluster correlation and n = 2000. Per-circuit values at n = 2000 are
  1.42 for the selected circuit of at most 8 heads, 2.42 for the published
  circuit and 1.42 for the full model.
* D16. The text defines the score as agreement with the full model. On IOI the
  cached score is task accuracy (`1[logit difference > 0]`); four circuits
  exceed the full model's own 0.995.
* D17. The text speaks of thousands of adaptive questions; the tiny-model study
  issues 631 queries per search, over 40 repetitions. The title of Figure 4 says
  the pruner overfits its own data; the gap at the returned circuit is 0.0008
  and the largest on the path is 0.033, on a scale of 1.85.
* D18. The text gives 400 replications. The stored runs used 350 (IOI), 300
  (tiny models), 400, 500, 300 and 3000 (parts C, D, E and A of the synthetic
  study) and 40 (adaptive study). One table caption calls its Monte-Carlo
  coverages exact.
* D19. The abstract counts five small transformers, the introduction and the
  limitations four; six checkpoints were trained.
* D20. The protocol section cites a pre-registered row in the appendix; there
  is none.
* D21. Two hand-typed Occam radii (0.10 and 0.21) omit the `log(N + 1)` term of
  the stated prior (0.11 and 0.22 with it), and "0.158" omits `log(1 / alpha)`
  (0.160).
* D22. The text says the cluster critical value is inflated when the number of
  clusters is small; the code always inflates it.
* D24. The README example calls `effective_num_hypotheses(qhat)` without the
  marginal critical value that the paper's definition uses. The README says the
  tests check every bound; `ratio_band`, `floored_bootstrap_lcb`,
  `multiplicity_factor` and `ratio_union_lcb` had no test.
* D25. The stored results were not produced by `scripts/run_all.sh` as written
  (replication counts and `--n_eval` differ), and they used the MPS backend, so
  the bootstrap-based numbers are not bit-reproducible on a CPU.

### Changed in the library

* New warning class `KnownDefectWarning` (a `UserWarning`), exported from `psf`
  and `psf.bounds`. It is emitted by `conditional_winner_lcb`,
  `hybrid_winner_lcb`, `cluster_bootstrap_max_lcb`, `multiplicity_factor`,
  `effective_num_hypotheses`, `split_lcb(method="normal")`, by the constructor
  of `psf.adaptive.Thresholdout`, and by the two legacy driver paths described
  below. To reproduce the first version without the warnings:
  `warnings.simplefilter("ignore", psf.KnownDefectWarning)`.
* `naive_lcb` does not warn. It is the deliberately invalid baseline of both
  versions; its docstring now states that it also fails without selection for
  scores near 0 or 1.
* `split_lcb`: the default `method` is `"exact"` (it was
  `"empirical_bernstein"`). The first version's experiments pass the method
  explicitly, so their results do not depend on the default.
* `run_replicates(..., cluster_labels="pool" | "draw")` (B6). `"pool"`, the
  default, is the first version's behaviour and warns; `"draw"` labels every
  draw of a template as its own cluster and spreads the instances evenly over
  the draws. The default is unchanged because the cluster section of
  `results/ioi/ioi_analysis.json` was produced with it.
* `default_methods(..., band_columns="all" | "feasible")` (B7). `"all"`, the
  default, is the first version's behaviour and warns when the selection rule is
  restricted; `"feasible"` calibrates the bootstrap bands over the columns the
  rule can choose. The default is unchanged because the size-constrained rows of
  `results/ioi/ioi_analysis.json` and `results/tiny/tiny_analysis.json` were
  produced with it.
* `MethodSpec.known_defect` names the audit items for the methods of
  `default_methods` that have one. `MethodSpec.valid`, stored as
  `claims_validity` in the result files, still records what the first version
  claimed.
* `floored_bootstrap_lcb` honours `lo` and `hi` (item 10); `wsr_betting_lcb`
  rounds down (item 9).
* `run_replicates(scheme="cluster")` without cluster labels raises `ValueError`
  instead of failing on an assertion.

### Tests

* The tests that asserted properties the audit refuted are replaced by tests
  that pin the defect: the selective interval returns `point - 5`; the hybrid
  interval equals its two-sided band; both certify a zero-variance winner; the t
  interval on a held-out half under-covers with no selection; the wild cluster
  bootstrap under-covers at theta = 0.9 and certifies above the template
  ceiling; the "effective number" of 50 independent hypotheses ranges from 7 to
  30,122 over four samples; Thresholdout spends more than the experiment's
  budget on identical answers and then returns training answers.
* New tests: every defective procedure warns once and the others do not; the
  legacy cluster sampler is unchanged and the corrected one gives one cluster
  per draw; the corrected band option; the fixes of items 9 to 11.
* `test_stored_synthetic_results_are_reproduced` reruns one configuration of
  the first version's synthetic study for the methods that do not depend on the
  bootstrap backend and compares every stored number, to 1e-10.

### Availability statements (2026-12-19)

* The data and code availability statements, Appendix E and the declarations
  of the journal manuscript said that `experiments/make_paper_assets.py`
  regenerates every table and figure, and that the one score matrix left out of
  the repository (`results/tiny/tt_b_scores.npz`) is rebuilt by
  `experiments/tiny_score_matrices.py`. Corrected: that script makes every
  figure, the eight tables of experimental results and nearly every
  experimental number; `make_corrections.py` makes the table and numbers of
  Appendix B; three tables are written by hand. The matrix's checkpoint is not
  committed either, so a new matrix is made by retraining
  (`train_tiny_models.py --only b`) and scoring (`tiny_score_matrices.py
  --which B`); a retrained model may not reproduce it exactly. No script that
  builds the paper reads it.
* The uncaptioned table of the protocol appendix no longer takes a table number
  (`make_protocol_appendix.py`), so the preprint's tables run from 1 to 12
  without a gap.

## 0.1.0

First public release: the library, the experiments and the paper.

Notable implementation decisions that a reader may want to know about:

* The simultaneous band uses the **empirical bootstrap-t**, recomputing the
  standard deviation inside every replicate. The textbook multiplier bootstrap,
  which holds the standard deviation fixed, under-covers for binary faithfulness
  scores because the sample mean and sample standard deviation are dependent.
  See `tests/test_bounds.py::test_fixed_sigma_bootstrap_undercovers_for_binary_scores`.
* The cluster-robust band recomputes the cluster-robust standard error inside
  every wild-bootstrap replicate, as Cameron, Gelbach and Miller (2008)
  prescribe.
* Bootstrap mat-muls run on an accelerator when one is available. Set
  `PSF_BOOTSTRAP_BACKEND=numpy` to force the CPU path.
