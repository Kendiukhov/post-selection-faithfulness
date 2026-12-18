#!/usr/bin/env bash
# GPU lane 3 (PROTOCOL.md amendment of 2026-12-18 06:00): the T3 control circuits, then the
# replication of T2 and T1 on GPT-2 medium.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-/Users/ihorkendiukhov/anaconda3/envs/base-extras/bin/python}
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
LOG=results/logs
run() { local name=$1; shift; echo "=== $(date +%H:%M:%S) $name"; "$@" >> "$LOG/$name.log" 2>&1 || echo "!!! $name failed (see $LOG/$name.log)"; }
run trial_controls_published $PY -u experiments/trial_controls.py --trial results/trials/gpt2/ioi_ioi_published_atp.npz
run trial_controls_path $PY -u experiments/trial_controls.py --trial results/trials/gpt2/ioi_path_atp.npz
run calibrate_sizes_medium $PY -u experiments/calibrate_sizes.py --model gpt2-medium --task ioi
CAL=results/calibration/gpt2-medium/sizes_ioi_layer.json
if [ -f "$CAL" ]; then
  K80=$($PY -c "import json;print(json.load(open('$CAL'))['k80'])")
  K90=$($PY -c "import json;print(json.load(open('$CAL'))['k90'])")
  echo "    gpt2-medium: k80=$K80 k90=$K90"
  run rivals_ioi_medium $PY -u experiments/rival_class.py --model gpt2-medium --task ioi --k80 "$K80" --k90 "$K90" \
      --pool_per 8 --acdc_samples 0 --mask_seeds 0
fi
run gap_neuron_ioi_medium $PY -u experiments/gen_study.py --model gpt2-medium --task ioi --engine neuron --methods mask \
    --n_disc 96 --reps 5 --lam 10.0
echo "=== $(date +%H:%M:%S) done"
