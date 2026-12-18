#!/usr/bin/env bash
# The language-model experiments of the paper, in priority order.
#
# Everything runs sequentially on one accelerator; every stage is resumable
# (a file that exists is not recomputed), so the script can be stopped and
# restarted at any point.  Settings follow PROTOCOL.md: counterfactual patching,
# seed 0, circuit sizes K80/K90 and the mask penalties from the calibration.
#
#   bash scripts/run_lm_experiments.sh [stage ...]
#
# Stages: pools rivals ioi trials gap_neuron gap_layer lattices controls medium
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-/Users/ihorkendiukhov/anaconda3/envs/base-extras/bin/python}
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
K80=${K80:-48}
K90=${K90:-64}
LAM_LAYER=${LAM_LAYER:?set LAM_LAYER to the calibrated mask penalty at 156 units}
LAM_NEURON=${LAM_NEURON:?set LAM_NEURON to the calibrated mask penalty at 37,008 units}
LOG=results/logs
mkdir -p "$LOG"
STAGES=${*:-pools rivals ioi trials gap_neuron gap_layer lattices controls}

run() {  # run <log name> <command...>
  local name=$1; shift
  echo "=== $(date +%H:%M:%S) $name"
  "$@" >> "$LOG/$name.log" 2>&1 || echo "!!! $name failed (see $LOG/$name.log)"
}

for stage in $STAGES; do
case $stage in
pools)       # discovery paths scored on the template population (templates; size rule)
  for t in ioi greater_than sva; do
    run pools_$t $PY -u experiments/pool_paths.py --task $t --engine layer --methods atp,ig --pool_per 12
  done
  for t in gender_pronoun capital_country; do
    run pools_$t $PY -u experiments/pool_paths.py --task $t --engine layer --methods atp --pool_per 12
  done ;;
rivals)      # rival circuits from real discovery runs (T2; near-best sets)
  for t in ioi greater_than sva; do
    run rivals_$t $PY -u experiments/rival_class.py --task $t --k80 $K80 --k90 $K90 --lam $LAM_LAYER --pool_per 8
  done ;;
ioi)         # the published IOI circuit: group lattice and head-by-head trials (T3)
  run lattice_ioi_groups $PY -u experiments/lattice_scores.py --kind ioi_groups --task ioi --pool_per 12
  run trial_ioi_published $PY -u experiments/trial_study.py --task ioi --incumbent ioi_published ;;
trials)      # circuit trials on the pipeline's own circuit
  for t in ioi greater_than sva; do
    run trial_$t $PY -u experiments/trial_study.py --task $t --incumbent path --max_components 24
  done ;;
gap_neuron)  # T1: learned masks at 37,008 units
  run gap_neuron_ioi_a $PY -u experiments/gen_study.py --task ioi --engine neuron --methods mask,atp \
      --n_disc 96,192 --reps 5 --lam $LAM_NEURON
  run gap_neuron_ioi_b $PY -u experiments/gen_study.py --task ioi --engine neuron --methods mask,atp \
      --n_disc 24 --reps 3 --lam $LAM_NEURON
  run gap_neuron_ioi_c $PY -u experiments/gen_study.py --task ioi --engine neuron --methods mask,atp \
      --n_disc 384 --reps 5 --lam $LAM_NEURON
  run gap_neuron_gt $PY -u experiments/gen_study.py --task greater_than --engine neuron --methods mask,atp \
      --n_disc 96,384 --reps 3 --lam $LAM_NEURON ;;
gap_layer)   # the same quantity at 156 units, where no gap is expected
  for t in ioi greater_than; do
    run gap_layer_$t $PY -u experiments/gen_study.py --task $t --engine layer --methods atp,ig,acdc \
        --n_disc 32,128,512 --reps 5
    run gap_layer_mask_$t $PY -u experiments/gen_study.py --task $t --engine layer --methods mask \
        --n_disc 96,384 --reps 3 --lam $LAM_LAYER
  done ;;
lattices)    # knock-out lattices of the most important units, and the substitution class
  for t in ioi greater_than sva; do
    run lattice_knockout_$t $PY -u experiments/lattice_scores.py --kind knockout --task $t --P 8 --pool_per 8
  done ;;
controls)    # template arm of the neuron-level gap: few versus many discovery templates
  run gap_neuron_ioi_g2 $PY -u experiments/gen_study.py --task ioi --engine neuron --methods mask \
      --n_disc 192 --g_disc 2 --reps 3 --lam $LAM_NEURON --out results/gen_g2
  run gap_neuron_ioi_g8 $PY -u experiments/gen_study.py --task ioi --engine neuron --methods mask \
      --n_disc 192 --g_disc 8 --reps 3 --lam $LAM_NEURON --out results/gen_g8 ;;
medium)      # a second model for the headline cells, only if time remains
  run pools_ioi_medium $PY -u experiments/pool_paths.py --task ioi --model gpt2-medium --engine layer \
      --methods atp --pool_per 8
  run gap_neuron_ioi_medium $PY -u experiments/gen_study.py --task ioi --model gpt2-medium --engine neuron \
      --methods mask --n_disc 192 --reps 3 --lam $LAM_NEURON ;;
*) echo "unknown stage $stage" ;;
esac
done
echo "=== $(date +%H:%M:%S) done: $STAGES"
