#!/usr/bin/env bash
# EXP-016: class-wise C2ST decomposition (EXP-012 protocol, without column attribution)
# for the seed-42 curve points. Usage: run_exp016_class_c2st.sh MATCHED_N [parallel jobs]
# MATCHED_N = smallest synthetic default count over these points (at most 4,937). CPU only.
set -euo pipefail
cd "$(dirname "$0")/.."

N=${1:?matched n required}
JOBS=${2:-5}
PY=${PY:-/home/youngseok3/.conda/envs/tabpc/bin/python}
SYN=data/synthetic/default_credit/curve
OUT=results/curve/default_credit/tabdiff
POINTS="A-2000-s42 A-4000-s42 A-6000-s42 A-8000-s42 A-best-s42 B-q00 B-q05 B-q10 B-q25 B-q50"

run_one() {
  local name=$1 dir=$OUT/$1/fidelity_class_c2st
  if [ -e "$dir" ]; then echo "$dir exists; skipping"; return; fi
  mkdir -p "$dir"
  OMP_NUM_THREADS=6 "$PY" scripts/evaluate_stronger_fidelity.py \
    --real-path data/processed/default_credit/train.csv --synthetic-path "$SYN/$name.csv" \
    --numerical LIMIT_BAL AGE BILL_AMT1 BILL_AMT2 BILL_AMT3 BILL_AMT4 BILL_AMT5 BILL_AMT6 \
                PAY_AMT1 PAY_AMT2 PAY_AMT3 PAY_AMT4 PAY_AMT5 PAY_AMT6 \
    --categorical SEX EDUCATION MARRIAGE PAY_0 PAY_2 PAY_3 PAY_4 PAY_5 PAY_6 \
    --target "default payment next month" --high-cardinality \
    --matched-n "$N" --floor-n $((N / 2)) --repeats 30 --seed 42 \
    --c2st-decomposition --output-dir "$dir" 2>&1 | grep -v Warning > "$dir/run.log"
}

running=0
for name in $POINTS; do
  run_one "$name" &
  running=$((running + 1))
  if [ "$running" -ge "$JOBS" ]; then wait -n; running=$((running - 1)); fi
done
wait
echo "all points done"
