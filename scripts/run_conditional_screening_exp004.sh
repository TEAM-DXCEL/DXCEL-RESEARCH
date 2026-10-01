#!/usr/bin/env bash
# EXP-004: pre-registered X × Fraud × Z conditional-fidelity screening (see experiments/EXP-004_*.md §2.2).
# CPU only. Usage: bash scripts/run_conditional_screening_exp004.sh [n_jobs]
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-/home/youngseok3/.conda/envs/tabdiff/bin/python}
N_JOBS=${1:-8}
OUT=results/fidelity/fraud_detection/conditional_screening
REAL=TabDiff/data/fraud_detection/train.csv
SYN=data/synthetic/fraud_detection/tabdiff_final_1167007.csv

# id  X  Z  (fixed before running; S1 = EXP-003 reference case)
COMBOS=(
  "S1 amt category"
  "S2 amt transaction_hour"
  "S3 amt gender"
  "S4 age category"
  "S5 city_pop category"
)

if [ -e "$OUT" ]; then echo "$OUT already exists; refusing to overwrite results" >&2; exit 1; fi
mkdir -p "$OUT"

RUN_ARGS=()
for combo in "${COMBOS[@]}"; do
  read -r id x z <<< "$combo"
  dir="$OUT/${id}_${x}__${z}"
  "$PY" scripts/evaluate_amount_fraud_structure.py \
    --real-path "$REAL" --synthetic-path "$SYN" --output-dir "$dir" \
    --amount-column "$x" --z-column "$z" --conditional-only \
    --min-subgroup-n 50 --n-bootstrap 1000 --n-permutations 10000 --seed 42 --n-jobs "$N_JOBS" \
    2>&1 | tee "$dir.log"
  RUN_ARGS+=(--run "$id" "$x" "$z" "$dir")
done

"$PY" scripts/summarize_conditional_screening.py "${RUN_ARGS[@]}" --output-dir "$OUT/summary" 2>&1 | tee "$OUT/summary.log"
