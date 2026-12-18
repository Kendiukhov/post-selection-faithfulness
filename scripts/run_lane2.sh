#!/usr/bin/env bash
# GPU lane 2: the size rule on the fine grid, the descriptive arms of T1, the 156-unit gap study.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-/Users/ihorkendiukhov/anaconda3/envs/base-extras/bin/python}
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
LOG=results/logs
LAMN=10.0
LAML=3.0
run() { local name=$1; shift; echo "=== $(date +%H:%M:%S) $name"; "$@" >> "$LOG/$name.log" 2>&1 || echo "!!! $name failed (see $LOG/$name.log)"; }
while pgrep -f "experiments/gen_study.py --task ioi --engine neuron --methods mask --n_disc 96,192 --reps 8" > /dev/null; do sleep 20; done
for t in ioi greater_than; do
  run pools_fine_$t $PY -u experiments/pool_paths.py --task $t --engine layer --methods atp --pool_per 6 \
      --grid every --k_min 4 --k_max 128 --out results/pools_fine
done
run gap_neuron_gt $PY -u experiments/gen_study.py --task greater_than --engine neuron --methods mask,atp \
    --n_disc 96,384 --reps 4 --lam $LAMN
run gap_neuron_ioi_large $PY -u experiments/gen_study.py --task ioi --engine neuron --methods mask,atp \
    --n_disc 384 --reps 4 --lam $LAMN
run gap_neuron_ioi_small $PY -u experiments/gen_study.py --task ioi --engine neuron --methods mask,atp \
    --n_disc 32 --reps 4 --lam $LAMN
run gap_layer_ioi $PY -u experiments/gen_study.py --task ioi --engine layer --methods atp,ig \
    --n_disc 32,128,512 --reps 4
run gap_layer_mask_ioi $PY -u experiments/gen_study.py --task ioi --engine layer --methods mask \
    --n_disc 96,384 --reps 3 --lam $LAML
run gap_neuron_ioi_g2 $PY -u experiments/gen_study.py --task ioi --engine neuron --methods mask \
    --n_disc 192 --g_disc 2 --reps 3 --lam $LAMN --out results/gen_g2
run gap_neuron_ioi_g8 $PY -u experiments/gen_study.py --task ioi --engine neuron --methods mask \
    --n_disc 192 --g_disc 8 --reps 3 --lam $LAMN --out results/gen_g8
echo "=== $(date +%H:%M:%S) done"
