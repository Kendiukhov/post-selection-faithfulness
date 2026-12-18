#!/usr/bin/env bash
# The same-data versus fresh-data study at neuron granularity (37,008 units).
# Stage 1 is test T1 of PROTOCOL.md; the later stages are the descriptive arms.
# Resumable: a replicate whose output exists is skipped.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-/Users/ihorkendiukhov/anaconda3/envs/base-extras/bin/python}
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
LAM=${LAM_NEURON:?set LAM_NEURON to the calibrated penalty at 37,008 units}
LOG=results/logs
mkdir -p "$LOG"
run() { local name=$1; shift; echo "=== $(date +%H:%M:%S) $name"; "$@" >> "$LOG/$name.log" 2>&1 || echo "!!! $name failed (see $LOG/$name.log)"; }

# T1 (confirmatory): IOI, learned masks, 96 and 192 discovery prompts, five replicates each
run gap_neuron_ioi_T1 $PY -u experiments/gen_study.py --task ioi --engine neuron --methods mask,atp \
    --n_disc 96,192 --reps 5 --lam $LAM
# descriptive arms: smaller and larger discovery sets, a second task
run gap_neuron_ioi_small $PY -u experiments/gen_study.py --task ioi --engine neuron --methods mask,atp \
    --n_disc 32 --reps 4 --lam $LAM
run gap_neuron_ioi_large $PY -u experiments/gen_study.py --task ioi --engine neuron --methods mask,atp \
    --n_disc 384 --reps 4 --lam $LAM
run gap_neuron_gt $PY -u experiments/gen_study.py --task greater_than --engine neuron --methods mask,atp \
    --n_disc 96,384 --reps 4 --lam $LAM
# template arm: the same number of discovery prompts from 2 or 8 templates
run gap_neuron_ioi_g2 $PY -u experiments/gen_study.py --task ioi --engine neuron --methods mask \
    --n_disc 192 --g_disc 2 --reps 3 --lam $LAM --out results/gen_g2
run gap_neuron_ioi_g8 $PY -u experiments/gen_study.py --task ioi --engine neuron --methods mask \
    --n_disc 192 --g_disc 8 --reps 3 --lam $LAM --out results/gen_g8
echo "=== $(date +%H:%M:%S) done"
