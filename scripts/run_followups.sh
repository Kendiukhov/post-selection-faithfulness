#!/usr/bin/env bash
# Stages added after the first queue: the fine size grid (PROTOCOL.md, amendment of 04:36)
# and the same-data study at 156 units.  Waits for the first queue to finish, then runs
# sequentially.  Resumable.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-/Users/ihorkendiukhov/anaconda3/envs/base-extras/bin/python}
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
LAM_LAYER=${LAM_LAYER:?set LAM_LAYER}
LOG=results/logs
run() { local name=$1; shift; echo "=== $(date +%H:%M:%S) $name"; "$@" >> "$LOG/$name.log" 2>&1 || echo "!!! $name failed (see $LOG/$name.log)"; }
while ! grep -q "done:" "$LOG/queue_a.log" 2>/dev/null; do sleep 30; done
for t in ioi greater_than; do
  run pools_fine_$t $PY -u experiments/pool_paths.py --task $t --engine layer --methods atp --pool_per 8 \
      --grid every --k_min 4 --k_max 128 --out results/pools_fine
done
for t in ioi greater_than; do
  run gap_layer_$t $PY -u experiments/gen_study.py --task $t --engine layer --methods atp,ig \
      --n_disc 32,128,512 --reps 6
  run gap_layer_acdc_$t $PY -u experiments/gen_study.py --task $t --engine layer --methods acdc \
      --n_disc 32,128 --reps 4
  run gap_layer_mask_$t $PY -u experiments/gen_study.py --task $t --engine layer --methods mask \
      --n_disc 96,384 --reps 4 --lam $LAM_LAYER
done
echo "=== $(date +%H:%M:%S) done"
