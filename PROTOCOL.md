# Analysis protocol for the language-model experiments

**Purpose.** A paper about selection effects must not select its own results.
This file fixes, before any confirmatory run on the new task pools, what will be
run, how it will be analysed, and what will be reported. Everything listed here
is reported whatever the outcome. Deviations are recorded in the last section
with the reason and the time.

**Written:** 2026-12-18, before the first run of the new patching engines on the
new task pools.

## 1. What had already been seen when this was written (exploratory)

These results informed the design. They are reported in the paper as
exploratory and none of them is used as confirmatory evidence.

- Re-analyses of the score matrices cached by the first version (GPT-2 small IOI
  under mean ablation, 6,000 prompts × 840 head subsets; tiny transformers).
- Two pilot runs of a throw-away mask learner on IOI (sigmoid masks with an L1
  penalty; prompts from the 15 frames of the first version): head level,
  n = 48–192; neuron level, n = 24, 96, 384.
- No run of the new engines (`psf.lm`, `psf.lm_edges`) on the new task pools
  beyond their unit tests.

## 2. Fixed settings

| Item | Setting |
|---|---|
| Error level | α = 0.05 throughout, one-sided for lower bounds |
| Model | GPT-2 small (primary). GPT-2 medium only if compute remains |
| Tasks | IOI, greater-than, gendered pronoun, subject–verb agreement, capital–country (`data/tasks/*.json`) |
| Templates | Those passing the screen: accuracy of the unpatched model ≥ 0.75 on 48 screening prompts (`results/tasks/*_screen.json`). The screen uses its own prompts and never a circuit |
| Split | Per task, a seeded permutation of the screened templates; the first 32 are *discovery* templates, the rest form the *pool*. Circuits are found on discovery templates only. Pool prompts are drawn with seeds that no discovery run uses |
| Intervention | Counterfactual patching: a unit outside the circuit takes its activation from the paired corrupted prompt, at every position |
| Primary score | *Decision agreement*: the patched model's logit difference has the same sign as the unpatched model's (binary) |
| Secondary scores | *Logit-difference fidelity* (binary, two-sided): \|LD_c − LD_full\| ≤ 0.5 \|LD_full\| on the prompt, so that overshooting counts as unfaithful; *top-1 agreement* over the vocabulary (binary); *distributional fidelity* (binary): KL(model ‖ circuit) ≤ 0.1 nats at the answer position; normalised logit difference recovered (ratio of means; descriptive, asymptotic inference only). Every analysis of Sections 4–5 is reported for decision agreement and for logit-difference fidelity side by side |
| Granularities | 156 units (heads and MLP layers); 37,008 units (heads and MLP neurons); 32,491 edges only if the edge engine passes its cross-checks |
| Discovery methods | Attribution patching (absolute mean attribution, top-k); the integrated-gradients variant with 5 steps; learned hard-concrete masks, 300 Adam steps, batch 32, one penalty per granularity fixed by the calibration of Section 3; node-level ACDC on 156 units |
| Seeds | Seed 0 for pools and reference paths; replicate r uses seed streams (0, r, ·) |
| Tolerance | ε = 0.02 for ε-best sets and for "dispensable within ε" |
| Joint statements about components | All-maximisers threshold α / (m(m − 1)) |

## 3. Calibration (exploratory, done once, on prompts not used elsewhere)

All calibration uses the seed stream (999, ·) on IOI; none of its prompts or
template splits is used again.

**Sizes.** The attribution-patching path at 156 units is scored on 320
calibration pool prompts (40 templates × 8). `k80` and `k90` are the smallest
sizes of the grid at which decision agreement reaches 0.80 and 0.90. They are
used wherever a fixed circuit size is needed below.

**Mask penalty.** For each granularity the penalty is the largest value in
{0.1, 0.3, 1, 3, 10} whose learned circuit (512 discovery prompts, 300 steps)
still reaches decision agreement 0.90 on 512 fresh calibration prompts; if none
does, the smallest value. The chosen values are recorded here before the
confirmatory runs and used for every task.

- k80, k90 at 156 units: **48 and 64** (attribution-patching path; calibration agreement 0.828 and 0.906; recorded 2026-12-18 03:14, `results/calibration/sizes_ioi_layer.log`)
- penalty at 156 units: **3.0** (58 of 156 units kept; fresh agreement 0.951; penalty 10 gives 0.756; recorded 2026-12-18 03:29, `results/calibration/masks_ioi_layer.json`)
- penalty at 37,008 units: **10.0** (4,235 of 37,008 units kept; fresh agreement 0.920; the largest value in the grid; recorded 2026-12-18 03:59, `results/calibration/masks_ioi_neuron.json`)
- penalty at 32,491 edges: *(to be filled in, if run)*

## 4. Confirmatory analyses

### T1. Do fine-grained learned-mask circuits overstate their own faithfulness?

- Engine: 37,008 units; learned masks with the calibrated penalty; IOI.
- Discovery: 16 discovery templates, n ∈ {96, 192} prompts, 5 replicates each
  (independent templates and prompts per replicate).
- Outcome per replicate: Δ = (normalised logit difference of the learned circuit
  on its own discovery prompts) − (the same on 512 fresh prompts from the same
  templates). The agreement gap and the fresh-template values are reported
  alongside.
- Test: one-sided one-sample t test of H0: E[Δ] ≤ 0.05, at each n, at level
  α/2 each.
- Reported as a changed conclusion only if H0 is rejected at n = 96 or n = 192.
  A second task (greater-than, 3 replicates at n = 96 and 384) is reported
  descriptively.
- The same quantity is reported for every other method and granularity that is
  run, with an equivalence statement (|mean Δ| < 0.03 with its confidence
  interval) where there is no gap.

### T2. Can the data tell rival circuits apart at the sample sizes in use?

- Tasks: IOI, greater-than, subject–verb agreement. Engine: 156 units (and edges
  if validated).
- Rivals: attribution-patching circuits of k = k80 and k = k90 units (Section 3) found on 20
  independent discovery samples of 100 prompts each (independent samples, as if
  twenty laboratories each drew their own prompts).
- All rivals are scored on the same pool prompts. For every pair of distinct
  circuits of equal size: the pool gap in agreement, the discordance, and the
  probability (over 200 evaluation samples of size 100 and of size 1,000 drawn
  from the pool) that the exact two-sided paired test at level 0.05 separates
  them.
- Reported: the Jaccard overlap of the rivals; the distribution of gap and
  discordance; the fraction of pairs with pool gap ≥ 0.01; and, among those, the
  mean separation probability at n = 100 and n = 1,000.
- Reported as a changed conclusion if at n = 100 the mean separation
  probability among pairs with gap ≥ 0.01 is below one half.

### T3. Is a stably selected component a necessary one?

- IOI, 156 units. Reference circuit: the 26 published heads plus the MLP layers.
- Stability: inclusion frequency of each attention head in the top-k
  attribution-patching circuit, for k = 38 (the size of the reference circuit)
  and k = k90, over 1,000 subsamples of 100 discovery prompts (from the
  per-prompt attribution cache). "Stable" means frequency ≥ 0.95 at k = 38.
- Necessity: for each of the 26 published heads, (a) the drop in agreement when
  it alone is removed from the reference circuit; (b) the same when any single
  head outside the circuit may be added in its place, the substitute being
  nominated on one half of the pool prompts and evaluated on the other. A head
  is "dispensable within ε" if the exact upper confidence bound on the drop in
  (b) is below ε = 0.02, and "necessary" if the intersection–union test of (b)
  rejects after a Holm correction over the 26 heads.
- Reported: the 2 × 2 table (stable or not) × (necessary / dispensable /
  unresolved), at head level and for the seven functional groups, and which
  substitutes are named for the name-mover heads.
- Reported as a changed conclusion if at least one stable head is dispensable
  within ε.

## 5. Descriptive analyses that are also fixed in advance

- **Structure.** ε-best sets, necessity intervals and substitution tests on
  (i) exhaustive power sets of tiny transformers (truth known exactly),
  (ii) the IOI lattice of functional groups extended by two generators ("all
  other heads", "MLP layers"), (iii) rival classes built from every discovery
  method at the sizes of the path. Three constructions are compared at equal
  level (paired union bound; split-sample; bootstrap model confidence set).
- **Templates.** For the attribution-patching path at 156 units and each task:
  variance components (family, template, fill), intra-template correlation,
  the lower tail of template-level agreement, and the coverage of prompt-level,
  cluster-level and template-level bounds under resampling of templates.
  **Gate A:** if for every task the between-template standard deviation of the
  circuit reaching 0.90 agreement is below 0.02 and no template falls below
  0.80, the template section is reduced to the proposition, the variance table
  and this statement.
- **Circuit size.** On every nested path: the shortfall and the size of the
  circuit returned by the usual rule and by the fixed-sequence rule, at
  n ∈ {100, 250, 500, 1,000} and for 20, 40 and 80 templates, with targets 0.80,
  0.90 and 0.95.
- **Controls.** The identification pipeline on a randomly initialised GPT-2
  small; random circuits of matched size as a reference class.

## 6. What counts as a null, and what happens then

A null on T1 means: at 37,008 units and n ≈ 100–200 the reported faithfulness is
within 0.05 of the fresh-prompt value. A null on T2 means: rival circuits are
separable at n = 100. A null on T3 means: every stable head is necessary or
unresolved. Each null is reported in the main text with its interval; the
corresponding claim is removed from the abstract.

## 7. Amendments and deviations

- **2026-12-18 06:10, after the size calibration on GPT-2 medium and before any
  T2 outcome on it.** On the calibration grid the GPT-2 medium path reaches
  decision agreement 0.738 at 100 units and 0.903 at 128, so the rule of Section
  3 gave k80 = k90 = 128. The calibration was repeated on the same calibration
  prompts with the grid refined to every 4 units between 100 and 128
  (`results/calibration/gpt2-medium/sizes_ioi_layer_fine.json`), and T2 on GPT-2
  medium uses the k80 and k90 of the refined grid. The run started with 128 and
  128 was stopped during scoring; none of its outcomes was computed.

- **2026-12-18 06:00, after an internal review of the draft; every T1–T3
  outcome on GPT-2 small had been seen.** Everything in this entry was decided
  after the confirmatory results were known and is labelled as an addition
  wherever it is reported. Nothing registered above is changed.
  (a) *Control circuits for T3.* A swap rival can be within ε of the incumbent
  because the substitute adds something of its own, whatever head it replaces.
  For every nominated substitute u the circuit "incumbent + u" is scored on the
  same trial prompts (`experiments/trial_controls.py`). A head j is reported as
  replaceable by u *in the strict sense* if, besides the registered criterion,
  the exact upper bound on θ(incumbent + u) − θ(swap(j, u)) is below ε at the
  same level. The registered verdicts are reported as registered and the strict
  count next to them; the same is done for the path incumbent.
  (b) *A second model.* Every registered test was run on GPT-2 small. T2 and T1
  are repeated as written above on GPT-2 medium (24 layers × 16 heads; 408 units
  at the granularity of heads and MLP layers, 98,688 at the neuron granularity),
  whose weights were already on the machine. k80 and k90 are calibrated for it
  by the rule of Section 3 (`experiments/calibrate_sizes.py`). T2: IOI,
  attribution patching and its integrated-gradients variant, 20 discovery
  samples of 100 prompts, the same pool design and the same criterion; learned
  masks and ACDC are not run. T1: IOI, learned masks over 98,688 units with the
  penalty 10 of GPT-2 small (not recalibrated, for lack of compute), n = 96,
  five replicates, the registered quantities and tests plus the binary scores.
  The templates are those screened on GPT-2 small. The results are reported
  whatever they show.
  (c) *How T1 is read.* The registered T1 outcome is a gap in the normalised
  logit difference. On IOI it is positive because the logit difference
  overshoots on the discovery prompts (same-data value above 1 in every
  replicate), not because the circuit agrees better with the model there. T1
  is reported as registered; the paper's reading of it rests on the two-sided
  binary scores, compared between own and fresh prompts by paired tests across
  replicates that are labelled post hoc.
  (d) *Arms queued without an amendment.* The arms with two and eight discovery
  templates (`results/gen_g2`, `results/gen_g8`) were queued at 04:55 without an
  entry here; they are descriptive additions.
  (e) *Deviation in T3, recorded late.* The trial as run (`trial_study.py`,
  started 04:54) nominates three substitutes per head on a separate screening
  fold of 24 templates (two passes, with 2 and then 8 prompts per template),
  instead of "any single head, nominated on one half of the pool prompts". This
  was decided when the script was written, before any trial outcome was seen,
  and not recorded at the time. Restricting the rivals to three nominated
  substitutes makes "replaceable" harder and "necessary" easier to declare.
  Necessity is declared with Holm's procedure at level α/2, as registered; the
  paper's proposition states the Bonferroni version (γ = α/(2K)), which gives
  the same three necessary heads. The group-level
  table was not run (the trial is at head level); stability at k = k90 is
  reported in the appendix.
  (f) *Correction to the 04:36 entry.* Its figure of 0.7% refers to target 0.90
  only. At target 0.95 the coarse grid gave 58% (capital–country) and 25%
  (gendered pronoun) at n = 100, so the coarse-grid result was not null. The
  fine grid was added because the coarse grid can skip the size at which a path
  crosses the target.
  (g) *The IOI lattice.* The lattice of functional groups of Section 5 (ii)
  was run at 05:35 in reduced form: the 128 unions of the seven groups with the
  MLP layers kept and every other head patched, without the two extra
  generators; the knock-out lattices were not run (04:52 (c)). It is reported
  descriptively.
  (h) *The protocol file.* This file was not put under version control or
  deposited with a third party; its time stamps were written by us and cannot be
  checked independently. Every run records the hash of the engine it used
  (`results/provenance/runs.jsonl`).

- **2026-12-18 04:52, no T2 or T3 outcome looked at (the IOI rival class was
  still being scored; the trial had not started).** Compute is short (the
  machine is shared and the GPU throughput is a fraction of the benchmark), so
  the order and scope of the remaining runs were changed:
  (a) T3 runs next, then T2 on greater-than and subject–verb agreement.
  (b) In the rival classes of those two tasks node-level ACDC is run on one
  discovery sample instead of three and the mask learner with two seeds instead
  of three. Neither enters the registered T2 analysis, which uses the
  attribution-patching circuits only; they are members of the class used for
  the descriptive near-best sets.
  (c) The circuit trial of the pipeline's own incumbent is run for IOI only
  (not for greater-than and subject–verb agreement); the knock-out lattices of
  Section 5 and the control on a randomly initialised GPT-2 are not run.
  (d) The 156-unit same-data study is run for IOI only, with four replicates
  for attribution patching and its integrated-gradients variant and three for
  learned masks; node-level ACDC is dropped from it. The second-task
  replication of T1 (greater-than) keeps four replicates at n = 96 and 384.
  (e) The fine size grid is scored on six prompts per pool template.
  Everything that is not run is listed as not run in the paper.

- **2026-12-18 04:36, after the circuit-size analysis of two tasks (capital–country
  and gendered pronoun) had been seen.** On the size grid fixed in Section 5
  (2, 4, ..., 16, 20, 24, 32, ...) the usual rule reported a circuit below the
  target in at most 0.7% of samples on those two paths, because no candidate of
  the grid lies near the target: the path jumps over it. The grid of the
  protocol is kept and reported for every task as planned. In addition, for
  IOI and greater-than the attribution-patching path is scored at *every* size
  from 4 to 128 units (`pool_paths.py --grid every`, written to
  `results/pools_fine`), which is the path a practitioner sweeping the size
  would see, and the same analysis is reported for it. This addition was
  decided after seeing a null result on the coarse grid and is labelled as such.

- **2026-12-18 04:18, before any trial (T3) run.** The independent check of the
  verdict procedure pointed out that a fixed number of prompts per template is
  a stratified sample, for which the exact prompt-level tests are not exact as
  stated. The trial folds are therefore drawn as independent prompts from the
  mixture "one of the trial templates uniformly at random, then a random fill"
  (`lm_common.sample_iid`); the number of prompts per template is then
  multinomial. Pools used only through resampling (T2, the template and
  circuit-size analyses) are unchanged: there the pool is the population and
  evaluation samples are drawn from it independently with replacement.
  Statements about components read off a confidence set use a threshold that
  covers all best circuits jointly (the core threshold or the all-maximisers
  threshold), not the per-maximiser threshold.

- **2026-12-18 04:10, T1 running; one T1 outcome had been seen (IOI, n = 96,
  replicate 0: same-data NLD 1.106, fresh 0.915).** The independent check of the
  theory pointed out that with five replicates per n and level 0.025 per n no
  exact test can reject (the smallest exact sign-test p-value with five
  replicates is 2^-5 = 0.031), so the registered t test rests on the normality
  of five differences. The registered test is kept as written and is reported.
  In addition, three more replicates are run per n (replicates 5 to 7, eight in
  all), and an exact test that assumes nothing about the distribution of Δ is
  reported next to it: the one-sided sign test of "the median of Δ is at most
  0.05" at level 0.025 per n, which rejects only if all eight replicates have
  Δ > 0.05. This addition was decided after one replicate had been seen and is
  labelled as such wherever it is reported. Comparisons between discovery
  *methods* (as opposed to circuits) use the discovery set as the unit and sign
  tests across replicates; the comparison of two single paths in
  `analyze_pools.py` is reported as a comparison of two circuits families, not
  of two methods.

- **2026-12-18 04:01, T1 running, no T1, T2 or T3 outcome looked at.**
  (a) *Descriptive arms of T1.* The second task is run with 4 replicates at
  n = 96 and 384 instead of 3, the large IOI arm (n = 384) and the small IOI arm
  with 4 replicates, and the small arm uses 32 prompts (2 per template) instead
  of 24, because with 16 discovery templates 24 is not a multiple of the number
  of templates. The confirmatory cells (IOI, n = 96 and 192, 5 replicates) are
  unchanged. (b) *Error budget of T3.* The protocol did not say at which level
  "dispensable within ε" is declared. It is fixed here: the family-wise level
  0.05 over the 26 heads is split in two; "necessary" uses the
  intersection–union p-values with a Holm correction at level 0.025;
  "dispensable within ε" uses the exact upper bound at level 0.025/26 per head
  (and a further division by the number of candidate substitutes of that head).
  (c) *Template-level bounds.* An independent check of the template theorem
  supplied a product-form bound that is never below the Chernoff–Hoeffding
  bound; both are reported wherever a template-level bound is reported.
  (d) *Engine versions.* The patching engine was still under independent review
  while the first stages ran. Every run records a hash and a copy of the engine
  source it used (`results/provenance/`); after the review, a random sample of
  every stored result is re-scored with the final engine, and any stage whose
  sample differs by more than floating-point tolerance is rerun. The stages
  started before 03:54 (the IOI, greater-than and subject–verb pools) did not
  record a hash and are all re-verified.

- **2026-12-18 03:20, after the size calibration (seed stream 999) and before
  any confirmatory run.** The design panel asked for a two-sided, binary
  fidelity score, so that exact paired tests apply and overshooting is not
  rewarded. The continuous fidelity score of the first draft was replaced by
  the three binary secondary scores listed in Section 2. The tolerances (0.5
  relative for the logit difference; 0.1 nats) are round numbers; they were
  fixed after looking at the calibration path only, on which decision
  agreement reaches 0.90 at 64 units while logit-difference fidelity is 0.66,
  top-1 agreement 0.45 and distributional fidelity 0.06 at that size. Decision
  agreement stays the primary score, as written before any data were seen;
  the dependence of every conclusion on the score is reported as a result.

- **2026-12-18 03:10, before any calibration or confirmatory run.** A smoke test
  of the scripts on 32 discovery and 24 pool prompts (seed stream 999) showed
  that, under counterfactual patching of every unit at all positions, IOI
  circuits at 156 units need on the order of 60–100 units before the decision
  agreement is high; the classic 26-head circuit is defined with the MLP layers
  kept. The circuit sizes of T2 and T3 and the calibration rule for the mask
  penalty were therefore rewritten in terms of calibrated sizes (`k80`, `k90`)
  instead of the fixed sizes 16, 32 and 38 and the "10% of units" rule of the
  first draft. No outcome of T1–T3 had been computed.
