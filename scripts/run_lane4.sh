#!/usr/bin/env bash
# GPU lane 4 (PROTOCOL.md amendment of 2026-12-18 06:10): the GPT-2 medium size calibration on a finer grid,
# then T2 on GPT-2 medium.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-/Users/ihorkendiukhov/anaconda3/envs/base-extras/bin/python}
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
LOG=results/logs
run() { local name=$1; shift; echo "=== $(date +%H:%M:%S) $name"; "$@" >> "$LOG/$name.log" 2>&1 || echo "!!! $name failed (see $LOG/$name.log)"; }
run calibrate_sizes_medium_fine $PY -u experiments/calibrate_sizes.py --model gpt2-medium --task ioi \
    --extra 104,108,112,116,120,124 --tag _fine
CAL=results/calibration/gpt2-medium/sizes_ioi_layer_fine.json
if [ -f "$CAL" ]; then
  K80=$($PY -c "import json;print(json.load(open('$CAL'))['k80'])")
  K90=$($PY -c "import json;print(json.load(open('$CAL'))['k90'])")
  echo "    gpt2-medium: k80=$K80 k90=$K90"
  if [ "$K80" != "$K90" ]; then
    run rivals_ioi_medium2 $PY -u experiments/rival_class.py --model gpt2-medium --task ioi --k80 "$K80" --k90 "$K90" \
        --pool_per 8 --acdc_samples 0 --mask_seeds 0
  else
    echo "!!! k80 = k90 even on the fine grid; T2 on GPT-2 medium not run"
  fi
fi
echo "=== $(date +%H:%M:%S) done"
