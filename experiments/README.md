# Experiment scripts

Two generations of scripts live in this folder.

* **First version (kept for reproducibility; known defects).** The scripts of release 0.1.0. They are unchanged, so that the stored results in `results/` can be reproduced, and they call procedures that an audit of 2026-12-18 found to be broken or invalid. Those procedures emit `psf.KnownDefectWarning` when they run. The last column names the audit items that affect each script; the items are described in [`../CHANGELOG.md`](../CHANGELOG.md) under "Corrections to the first version". Nothing in the second version is computed by these scripts, except that the cached score matrices written by `ioi_score_matrix.py` and `tiny_score_matrices.py` are read again.
* **Second version.** Scripts written from 2026-12-18 on. They use `psf.exact`, `psf.identify` and the other new modules, and none of the procedures that warn. `selection_cached.py` calls `psf.bounds.naive_lcb` on purpose, as the baseline whose failure it measures.

The table lists every `*.py` file present on 2026-12-18. A script that is not in the 0.1.0 release and not in the table belongs to the second version.

| Script | Version | What it does | Known defects (audit items) |
|---|---|---|---|
| `adaptive_study.py` | first version (kept for reproducibility; known defects) | E4: greedy pruning of a tiny transformer under four ways of answering its queries; writes `results/adaptive/adaptive.json` | the Thresholdout arm is an artefact: the budget was spent on noise in all 40 replicates (B9) |
| `greedy_analysis.py` | first version (kept for reproducibility; known defects) | analysis of the GPT-2 greedy pruning path; writes `results/ioi/greedy_analysis.json` | the "reachable set" bound uses a normal quantile and is not a finite-sample bound (B10) |
| `ioi_analysis.py` | first version (kept for reproducibility; known defects) | E3a: coverage study on the cached IOI matrix; writes `results/ioi/ioi_analysis.json` | `split`, `conditional` and `hybrid` rows (B1 to B4); `kappa` and `m_eff` (B8); the cluster section (B5, B6, B7); colliding seeds and a wrong row label (B15); the reading of the headline figure (D13) |
| `ioi_greedy.py` | first version (kept for reproducibility; known defects) | E3b: greedy pruning of GPT-2 small on IOI (GPU); writes `results/ioi/ioi_greedy.npz` | ablation means are recomputed for each prompt set, so the search and evaluation scores have different baselines (B11) |
| `ioi_score_matrix.py` | first version (kept for reproducibility; known defects) | builds the cached IOI score matrix `results/ioi/ioi_scores.npz` (GPU) | no statistical defect found; the score is task accuracy, not agreement with the full model (D16), and the ablation means come from the evaluation prompts' own corrupted twins (D15) |
| `make_figures.py` | first version (kept for reproducibility; known defects) | figures and LaTeX macros of the first paper | draws the stored results as they are, defects included; the abstract's 0.6% is a closed form computed here, not a simulation result (D12) |
| `make_tables.py` | first version (kept for reproducibility; known defects) | tables and LaTeX macros of the first paper | captions that the tables contradict (D3, D10); the `m_eff` macros (B8); can print `$+-0.000$` (B15) |
| `synthetic_study.py` | first version (kept for reproducibility; known defects) | E1: simulations; writes `results/synthetic/synthetic.json` | part C `split`, `conditional` and `hybrid` rows (B1 to B4); part E wild cluster bootstrap (B5); one seed shared across configurations and a deprecated NumPy call (B15); `rho` is the latent correlation, not the score correlation (D11) |
| `tiny_analysis.py` | first version (kept for reproducibility; known defects) | E2: coverage study on the tiny-model matrices; writes `results/tiny/tiny_analysis.json` | `split`, `conditional` and `hybrid` rows (B1 to B4); bands over all columns under a size constraint (B7); `kappa` and `m_eff` (B8); the ratio experiment on the induction model is degenerate (B14) |
| `tiny_score_matrices.py` | first version (kept for reproducibility; known defects) | builds the cached tiny-model score matrices `results/tiny/*_scores.npz` (GPU) | none found by the audit |
| `train_tiny_models.py` | first version (kept for reproducibility; known defects) | trains the tiny transformers in `results/models` | none in the code; the paper miscounts the models, six checkpoints exist (D19) |
| `write_manifest.py` | first version (kept for reproducibility; known defects) | writes `reproducibility_manifest.json` | two result files are missing from the manifest (D25) |
| `analyze_gen.py` | second version | same-data, fresh-prompt and fresh-template faithfulness from the replicates of `gen_study.py` | |
| `analyze_groundtruth.py` | second version | checks every statement of the structural procedures on the ground-truth suite, where the truth is known for every circuit | |
| `analyze_lattices.py` | second version | structural inference on the circuit classes scored by `lattice_scores.py` | |
| `analyze_pools.py` | second version | template-level statistics and the choice of circuit size on the cached discovery paths | |
| `analyze_rivals.py` | second version | which rival circuits the data can tell apart, on the classes written by `rival_class.py` | |
| `analyze_trials.py` | second version | component verdicts from the circuit trials written by `trial_study.py` | |
| `calibrate_masks.py` | second version | exploratory calibration of the mask penalty (`PROTOCOL.md`, section 3) | |
| `figstyle.py` | second version | shared figure style (a module, not an experiment) | |
| `gen_study.py` | second version | discovery replicates scored on the discovery prompts, on fresh prompts and on new templates | |
| `groundtruth_models.py` | second version | trains the ground-truth suite and scores every head subset of each model | |
| `ident_common.py` | second version | shared analysis for the structural-inference experiments (a module, not an experiment) | |
| `identify_cached.py` | second version | confidence sets for the best circuit on score matrices cached by the first version | |
| `lattice_scores.py` | second version | scores complete classes of circuits under counterfactual patching | |
| `lm_common.py` | second version | shared plumbing for the language-model experiments (a module, not an experiment) | |
| `make_corrections.py` | second version | numbers and table of the paper's appendix on corrections, from stored results | |
| `make_paper_assets.py` | second version | nearly every experimental number, the eight tables of experimental results and the figures of the second paper, from stored results | |
| `paper_parts.py` | second version | second part of `make_paper_assets.py` (a module, not an experiment) | |
| `pool_paths.py` | second version | discovery paths scored on a pool of templates | |
| `rival_class.py` | second version | a class of rival circuits produced by repeated discovery runs | |
| `selection_cached.py` | second version | corrected re-analysis of the first version's cached matrices: boundary failure separated from selection; writes `results/selection/selection_cached.json` | |
| `theory_checks.py` | second version | numerical checks of the theoretical results; writes `results/theory_checks` | |
| `trial_study.py` | second version | circuit trials on real discovery pipelines | |

## Re-running a first-version script

The defaults of the library are those of the first version, so a first-version script recomputes what was stored (bootstrap-based numbers were produced on the MPS backend and are not bit-identical on a CPU; set `PSF_BOOTSTRAP_BACKEND=numpy` for the CPU path). The run prints `KnownDefectWarning`s; to silence them, run with `python -W "ignore::UserWarning"` or add `warnings.simplefilter("ignore", psf.KnownDefectWarning)`.

Two defects of the replicate driver have corrected options that these scripts do not use: `run_replicates(..., cluster_labels="draw")` (B6) and `default_methods(..., band_columns="feasible")` (B7).
