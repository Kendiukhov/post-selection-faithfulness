# Which Circuits Can the Data Tell Apart?

**Confidence Sets, Component Verdicts and the Limits of Certification in Circuit Discovery**

📄 **Paper:** [`paper/main_v2.pdf`](https://github.com/Kendiukhov/post-selection-faithfulness/blob/main/paper/main_v2.pdf) (preprint with Appendices A–G, 139 pp.)
· technical supplement [`paper/supplement.pdf`](https://github.com/Kendiukhov/post-selection-faithfulness/blob/main/paper/supplement.pdf) (152 pp.)
· journal manuscript [`submission_mlj/manuscript.pdf`](https://github.com/Kendiukhov/post-selection-faithfulness/blob/main/submission_mlj/manuscript.pdf) (48 pp.), with its Online Resources in [`submission_mlj/`](submission_mlj/)

This is the second version of this work. The first version, *How Faithful Is the Circuit You
Found? Post-Selection-Valid Confidence Bounds for Mechanistic Interpretability* (release 0.1.0,
archived at [`10.5281/zenodo.21891261`](https://doi.org/10.5281/zenodo.21891261)), contains
errors; see [First version (release 0.1.0)](#first-version-release-010) below.

## The second version

The paper asks which statements about a discovered circuit the data support: how faithful it
is after a search, whether the data can tell it apart from its rivals, which of its components
are necessary or replaceable, what holds for new prompt templates, and how to choose its size.

| What | Where |
|---|---|
| Exact bounds, template-level bounds and ceilings | `src/psf/exact.py` |
| Confidence sets for the best circuit, component statements | `src/psf/identify.py` |
| Three-way component verdicts, near-best sets, cut sets | `src/psf/trials.py` |
| Anytime-valid sets and racing | `src/psf/racing.py` |
| Size rules with guarantees | `src/psf/sizing.py` |
| Reference procedures (split-sample set, model confidence set) | `src/psf/baselines.py` |
| Counterfactual patching engine for GPT-2 (heads, MLP layers, neurons) | `src/psf/lm.py` |
| Edge-level engine with EAP / EAP-IG (built and tested, not used in the paper) | `src/psf/lm_edges.py` |
| Five tasks with 215-222 screened templates each | `data/tasks/`, `src/psf/lmtasks.py`, `results/tasks/` |
| Analysis protocol, written before the confirmatory runs, with every amendment and its time (the times are the author's own record: the file was not deposited with a third party) | `PROTOCOL.md` |
| Control circuits for the component trials; size calibration for a second model | `experiments/trial_controls.py`, `experiments/calibrate_sizes.py` |
| Experiments and analyses | `experiments/` (see `experiments/README.md`) |
| Nearly every experimental number of the paper, and the tables and figures of its experiments, from stored results | `experiments/make_paper_assets.py`; Appendix B: `experiments/make_corrections.py`; Appendix D, from `PROTOCOL.md`: `experiments/make_protocol_appendix.py` (needs pandoc, at the path set by `PANDOC` at the top of the script) |
| Source of the preprint and the technical supplement | `paper/main_v2.tex`, `paper/supplement.tex`, `paper/sections/`, `paper/appendix/`, `paper/theory/` |
| Journal manuscript, its two Online Resources and the files for the submission form | `submission_mlj/` (see `submission_mlj/README.md`) |
| Tests | `tests/` |

The language-model experiments need a GPU (Apple MPS or CUDA) and GPT-2 small and medium in
the local Hugging Face cache; the experiment scripts do not download them. Their score matrices and the
analysis outputs are stored in `results/`, so the paper is rebuilt without a GPU:

```
PYTHONDONTWRITEBYTECODE=1 python experiments/make_paper_assets.py
PYTHONDONTWRITEBYTECODE=1 python experiments/make_corrections.py
cd paper && latexmk -pdf main_v2.tex && latexmk -pdf supplement.tex
```

`make_paper_assets.py` redraws the figures only if matplotlib is installed
(`pip install -e ".[experiments]"`); without it, it keeps the committed figures and reports
`paper_parts module` as a missing input. The analyses that produce the stored outputs are
listed, with their inputs, in `experiments/README.md`. One score matrix of the first version,
`results/tiny/tt_b_scores.npz`, is not in the repository; these commands do not need it, and
[Reproducing the first paper](#reproducing-the-first-paper) says how to rebuild it. The supplement takes its
cross-references from the paper, so build `main_v2.tex` first. The journal manuscript and its
Online Resources are built from the same sources by `python scripts/build_mlj_submission.py`,
which needs TeX Live and `pypdf` (see `submission_mlj/README.md`).

## First version (release 0.1.0)

The first version is the paper in
[`paper/main.pdf`](https://github.com/Kendiukhov/post-selection-faithfulness/blob/main/paper/main.pdf) (preprint, 26 pp.)
and [`submission/manuscript.pdf`](https://github.com/Kendiukhov/post-selection-faithfulness/blob/main/submission/manuscript.pdf)
(journal-formatted manuscript, 39 pp.). Its code and cached score matrices (all but
`results/tiny/tt_b_scores.npz`, which was never committed; see
[Reproducing the first paper](#reproducing-the-first-paper)) are release 0.1.0
(Git tag `release1`), archived at Zenodo ([`10.5281/zenodo.21891261`](https://doi.org/10.5281/zenodo.21891261)).

### Erratum

The first version contains errors, found on 2026-12-18 by an audit of its code and stored results
carried out with language models. They are listed in
[`CHANGELOG.md`](CHANGELOG.md) under "Corrections to the first version"; the affected functions are kept for
reproducibility and emit `KnownDefectWarning`. The rest of this section still describes the first version.
Three errors change a conclusion:

1. The headline "59% coverage against 99%" is largely the failure of a normal-theory interval for a binary
   score near 1, which occurs without any search, made worse by the search: with an exact interval the search
   costs about 7 points of coverage on IOI, with the normal-theory interval about 24.
2. Sample splitting, the remedy proposed for adaptive search, used a t interval on the held-out half and
   under-covers (0.16 to 0.87 at a nominal 0.95); with an exact bound on that half it is valid.
3. The wild cluster bootstrap under-covers for skewed scores, and the IOI template experiment was confounded.

The conditional and hybrid selective intervals are also numerically broken; no statement of the
first version about them stands.

### What the first version proposed

Mechanistic interpretability reports a faithfulness score — interchange-intervention
accuracy, logit difference recovered, behavioural agreement under ablation — for a
circuit that was *selected* by maximising that same score on the same interventions.
A maximum over a search is biased upwards, and the usual `± 1.96 · SE` error bar is
not valid for it.

The first version presented `psf` as a small library that turns any per-instance
faithfulness score into a **lower confidence bound that stays valid however the
circuit was chosen**, together with the experiments and the paper.

```python
import numpy as np
from psf import bootstrap_max_lcb, effective_num_hypotheses

# S[i, c] = per-instance faithfulness score of circuit hypothesis c on intervention i
S = np.load("scores.npy")            # shape (n, m)

lcb, qhat = bootstrap_max_lcb(S, alpha=0.05, return_q=True)   # empirical bootstrap-t
chat = int(S.mean(0).argmax())       # however you picked your circuit

print(f"reported faithfulness : {S.mean(0)[chat]:.3f}")
print(f"certified (95% lower) : {lcb[chat]:.3f}")
print(f"effective #hypotheses : {effective_num_hypotheses(qhat):.0f}  (nominal {S.shape[1]})")
```

The band is *simultaneous* over the whole hypothesis class, so it is valid for a
circuit chosen by an arg-max, by greedy pruning, by eyeballing a plot — or for an
entire reported size/faithfulness frontier at once.

Since the audit: the bootstrap band is asymptotic, with no finite-sample guarantee, and
`effective_num_hypotheses` is not a measure of multiplicity (it emits `KnownDefectWarning`).
For finite-sample bounds use `psf.exact`, and for confidence sets for the best circuit
`psf.identify`.

### What is in the first version's library

```
src/psf/                library: NumPy/SciPy for the statistics, except that the bootstrap
                        runs on a CUDA or MPS device when PyTorch finds one (unless
                        PSF_BOOTSTRAP_BACKEND=numpy); otherwise PyTorch only for the models
  bounds.py             every lower confidence bound: naive, Hoeffding/empirical-Bernstein
                        union, Occam (prior-weighted), empirical bootstrap-t simultaneous
                        band (+ finite-sample-floored variant), wild cluster bootstrap-t,
                        sample splitting, selective (polyhedral) and hybrid intervals,
                        betting bound
  functional.py         the same machinery for metrics that are ratios of means
                        (normalised logit difference recovered), via influence functions
  evaluate.py           replicate driver: coverage / certified value for any score matrix
  adaptive.py           greedy pruning, Thresholdout (not the reusable holdout of
                        Dwork et al.; a known defect), reachable-set sizes
  simulate.py           synthetic score-matrix generators with controllable correlation
  models.py             a small, fully hookable decoder-only transformer
  tasks.py              algorithmic tasks with explicit high-level causal models
  training.py           ordinary training and interchange intervention training (IIT)
  interventions.py      interchange interventions on subspaces; component ablation
  ioi.py                IOI dataset and head-level patching for HuggingFace GPT-2

experiments/            one script per experiment; each writes JSON to results/
paper/                  LaTeX source; nearly every number is auto-generated into paper/generated/
                        (abstract.tex, body.tex and appendix.tex are shared with submission/,
                        so the first version's preprint and journal manuscript cannot drift apart)
submission/             the Neural Networks (Elsevier) package: elsarticle manuscript,
                        cover letter, highlights, declarations and an upload checklist
tests/                  unit tests, including Monte-Carlo coverage checks
scripts/run_all.sh      the full pipeline, in order
scripts/build_submission.sh  builds and checks the journal submission
```

### Reproducing the first paper

```bash
pip install -e ".[experiments,dev]"
bash scripts/run_all.sh          # ~5 GPU-hours on one consumer accelerator
cd paper && latexmk -pdf main.tex
```

The expensive steps are the GPU passes that build **score matrices**
(`ioi_score_matrix.py`, `tiny_score_matrices.py`, `ioi_greedy.py`). Everything
statistical runs afterwards on the cached matrices and takes minutes on a CPU.
`run_all.sh` skips any stage whose output already exists.

**The cached score matrices are committed** (`results/ioi/ioi_scores.npz` and
friends), so every statistical result in the paper — every coverage number, every
certified bound, every figure — can be recomputed without a GPU:

```bash
python experiments/ioi_analysis.py --scores results/ioi/ioi_scores.npz --out results/ioi --R 350
python experiments/make_figures.py
```

The one exception is `results/tiny/tt_b_scores.npz` (57 MB), which is excluded
for size. The model checkpoints in `results/models/` are not committed either, so
rebuild it with `python experiments/train_tiny_models.py --only b` followed by
`python experiments/tiny_score_matrices.py --which B`. The original runs used a GPU, but
both scripts also run on a CPU (about ten minutes together on an Apple M2 Pro); the second
defaults to `--device mps`, so pass `--device cuda` or `--device cpu` elsewhere. A retrained
model need not reproduce the original matrix exactly.

Since the audit: the stored results were not produced by `run_all.sh` as written, and the
bootstrap-based numbers were computed on the MPS backend, so a re-run on a CPU matches them only
up to Monte-Carlo error (`CHANGELOG.md`, D18 and D25). The `ioi_analysis.py` command overwrites the committed
`results/ioi/ioi_analysis.json`, which Appendix B of the second paper also reads. `make_figures.py`
(which `run_all.sh` also runs) wraps every table in `paper/generated/` in an `adjustbox`, the second
version's included, after which `main_v2.tex` no longer builds; restore them with
`git checkout paper/generated` before building it.

#### Set `OPENBLAS_NUM_THREADS=1`

On a busy machine a multi-threaded BLAS can make the small mat-muls in the
bootstrap *a thousand times* slower than the single-threaded version, because the
thread pool spin-waits. The first version's scripts in `experiments/` pin the pools
to one thread before importing NumPy; for the other scripts, and if you call the
library directly, set it yourself.

#### Design choice that makes the numbers exact

We cache a large pool of per-instance scores and then **treat that pool as the
population**, drawing analysis samples i.i.d. from it. The true faithfulness of
every hypothesis is then the pooled column mean, known without error, so a
measured coverage carries only Monte-Carlo error over replications — it is not
contaminated by uncertainty about the truth, which is the usual obstacle to
measuring coverage on a real model.

#### One implementation detail worth knowing

The simultaneous band is an **empirical bootstrap-t**: the standard deviation is
recomputed inside every resample. The textbook multiplier bootstrap, which holds
it fixed, under-covers badly for binary faithfulness scores — 58% instead of 95%
at θ = 0.95 in our simulations — because the sample mean and the sample standard
deviation of a Bernoulli variable are dependent. See
`experiments/synthetic_study.py` part D and the corresponding test.

### Which bound should I use? (the first version's advice)

| situation | use | why |
|---|---|---|
| class fixed in advance, enumerable | `bootstrap_max_lcb` | tightest; adapts to the strong correlation between overlapping circuits; certifies every hypothesis at once |
| ...and some hypotheses may be perfect on the sample | `floored_bootstrap_lcb` | the band degenerates for a zero-variance column; this uses the finite-sample bound there and the band elsewhere, each at $\alpha/2$ |
| class is a power set of components | `occam_lcb` with `size_stratified_log_prior` | handles $2^{144}$ circuits; small circuits are cheaper to certify |
| want a finite-sample, assumption-free guarantee | `union_lcb` | Hoeffding ∨ empirical Bernstein, each at $\alpha/2$ |
| search was adaptive (greedy, gradient-based, human-in-the-loop) | `split_lcb`, or hold out fresh interventions | uniformity over the *reachable* set is usually vacuous |
| instances come from a few templates and you want to generalise to new ones | `cluster_bootstrap_max_lcb` | resamples templates, not prompts |
| metric is a ratio of means (logit difference recovered) | `functional.ratio_band` | recomputes the ratio, its influence function and its standard error in every resample |

`conditional_winner_lcb` / `hybrid_winner_lcb` implement selective inference
conditional on the arg-max. They are included for completeness; the conditional
interval degenerates whenever several hypotheses are nearly tied, which is the
normal situation in circuit search.

Since the audit, parts of this table no longer hold:

- `cluster_bootstrap_max_lcb` under-covers; for new templates use the template-level bounds in `psf.exact`.
- `split_lcb` is valid only with a finite-sample bound on the held-out half. Its default, `method="exact"`, is one; `method="normal"`, the first paper's `split`, is not.
- `conditional_winner_lcb` and `hybrid_winner_lcb` are broken.
- `bootstrap_max_lcb` is asymptotic, with no finite-sample guarantee; so is the band part of `floored_bootstrap_lcb`, and for hypotheses that are perfect on the sample `psf.exact.exact_union_lcb` is exact and tighter.

## Tests

```bash
pip install -e ".[experiments,dev]"
pytest tests -q
```

The test suite includes Monte-Carlo coverage checks: several bounds are run over many
simulated datasets and their empirical coverage is asserted to be at least nominal, up to
Monte-Carlo error. The naive bound (the failure the first paper is about) and the procedures
the audit found defective are asserted to fall below nominal or pinned to what they return
(`CHANGELOG.md`, "Tests"). On a Mac with Apple MPS, `tests/test_lm.py` and the GPU tests of
`tests/test_lm_edges.py` also run GPT-2 small and medium, which must be in the local Hugging
Face cache; without MPS they are skipped.

## Papers

- **Second version.** The preprint is
  [`paper/main_v2.pdf`](https://github.com/Kendiukhov/post-selection-faithfulness/blob/main/paper/main_v2.pdf)
  and the technical supplement
  [`paper/supplement.pdf`](https://github.com/Kendiukhov/post-selection-faithfulness/blob/main/paper/supplement.pdf);
  their sources are in `paper/`. The journal manuscript, its Online Resources and the files for the
  submission form are in [`submission_mlj/`](submission_mlj/).
- **First version.** The preprint is
  [`paper/main.pdf`](https://github.com/Kendiukhov/post-selection-faithfulness/blob/main/paper/main.pdf);
  its source is in `paper/`. The version prepared for submission to *Neural Networks* (Elsevier),
  together with the cover letter, highlights and author declarations, is in [`submission/`](submission/).

**Author.** Ihor Kendiukhov, Institute of Medical Genetics and Applied Genomics, University of Tubingen, Tubingen, Germany (`ihor.kendiukhov@student.uni-tuebingen.de`).

**Archive.** The first version is archived at Zenodo:
[`10.5281/zenodo.21891261`](https://doi.org/10.5281/zenodo.21891261). `CITATION.cff` holds the
machine-readable citation metadata of that release.

## License

MIT (see `LICENSE`). The IOI templates follow the design of Wang et al. (2023). GPT-2 weights
are not included: the first version's scripts download them from Hugging Face at run time, and
the second version's experiment scripts load `gpt2` and `openai-community/gpt2-medium` from the
local Hugging Face cache only, so download them first.
