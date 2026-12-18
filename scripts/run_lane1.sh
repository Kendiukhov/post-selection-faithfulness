#!/usr/bin/env bash
# GPU lane 1 (replaces the remaining stages of run_lm_experiments.sh; PROTOCOL.md amendment of 04:55):
# T3, then T2 on the other two tasks, then the descriptive IOI lattice and path trial.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-/Users/ihorkendiukhov/anaconda3/envs/base-extras/bin/python}
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
LOG=results/logs
run() { local name=$1; shift; echo "=== $(date +%H:%M:%S) $name"; "$@" >> "$LOG/$name.log" 2>&1 || echo "!!! $name failed (see $LOG/$name.log)"; }
while pgrep -f "experiments/rival_class.py --task ioi" > /dev/null; do sleep 20; done
run trial_ioi_published $PY -u experiments/trial_study.py --task ioi --incumbent ioi_published
for t in greater_than sva; do
  run rivals_$t $PY -u experiments/rival_class.py --task $t --k80 48 --k90 64 --lam 3.0 --pool_per 8 \
      --acdc_samples 1 --mask_seeds 2
done
run lattice_ioi_groups $PY -u experiments/lattice_scores.py --kind ioi_groups --task ioi --pool_per 8
run trial_ioi_path $PY -u experiments/trial_study.py --task ioi --incumbent path --max_components 24
echo "=== $(date +%H:%M:%S) done"
