#!/usr/bin/env bash
# EXP-012: Zhang (2026) C2ST decomposition + single-column attribution for three generators on UCI Default.
# Common matched n = 4,937 (smallest synthetic default count, TabDiff). Generators run in parallel. CPU only.
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-/home/youngseok3/.conda/envs/tabpc/bin/python}
OUT=results/fidelity/default_credit/c2st_decomposition_generators
if [ -e "$OUT" ]; then echo "$OUT already exists; refusing to overwrite results" >&2; exit 1; fi
mkdir -p "$OUT"

run_one() {
  local name=$1 synthetic=$2
  mkdir -p "$OUT/$name"
  OMP_NUM_THREADS=8 "$PY" scripts/evaluate_stronger_fidelity.py \
    --real-path data/processed/default_credit/train.csv --synthetic-path "$synthetic" \
    --numerical LIMIT_BAL AGE BILL_AMT1 BILL_AMT2 BILL_AMT3 BILL_AMT4 BILL_AMT5 BILL_AMT6 \
                PAY_AMT1 PAY_AMT2 PAY_AMT3 PAY_AMT4 PAY_AMT5 PAY_AMT6 \
    --categorical SEX EDUCATION MARRIAGE PAY_0 PAY_2 PAY_3 PAY_4 PAY_5 PAY_6 \
    --target "default payment next month" --high-cardinality \
    --matched-n 4937 --floor-n 2468 --repeats 30 --seed 42 \
    --c2st-decomposition --column-attribution --output-dir "$OUT/$name" 2>&1 | grep -v Warning > "$OUT/$name/run.log"
}

run_one tabpc data/synthetic/default_credit/tabpc_main_best_24300.csv &
run_one tabsyn data/synthetic/default_credit/tabsyn_main_24300.csv &
run_one tabdiff data/synthetic/default_credit/tabdiff_main_24300.csv &
wait
echo "all generators done"
