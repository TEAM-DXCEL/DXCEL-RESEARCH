#!/usr/bin/env bash
# EXP-009: pre-registered conditional-fidelity replication on UCI Default + TabPC
# (see experiments/EXP-009_*.md §2). CPU only. Usage: bash scripts/run_conditional_screening_exp009.sh [n_jobs]
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-/home/youngseok3/.conda/envs/tabdiff/bin/python}
N_JOBS=${1:-8}
OUT=results/fidelity/default_credit/conditional_screening
REAL=data/processed/default_credit/train.csv
SYN=data/synthetic/default_credit/tabpc_main_best_24300.csv
TARGET="default payment next month"

# id  X  Z  (fixed before running; D2 = primary)
COMBOS=(
  "D1 LIMIT_BAL EDUCATION"
  "D2 LIMIT_BAL PAY_0"
  "D3 PAY_AMT1 PAY_0"
  "D4 BILL_AMT1 PAY_0"
  "D5 AGE MARRIAGE"
)

RISK=results/fidelity/default_credit/limit_bal_pay0_structure
for d in "$OUT" "$RISK"; do
  if [ -e "$d" ]; then echo "$d already exists; refusing to overwrite results" >&2; exit 1; fi
done
mkdir -p "$OUT"

RUN_ARGS=()
for combo in "${COMBOS[@]}"; do
  read -r id x z <<< "$combo"
  dir="$OUT/${id}_${x}__${z}"
  "$PY" scripts/evaluate_amount_fraud_structure.py \
    --real-path "$REAL" --synthetic-path "$SYN" --output-dir "$dir" \
    --amount-column "$x" --target-column "$TARGET" --z-column "$z" --conditional-only --allow-negative-amount \
    --min-subgroup-n 50 --n-bootstrap 1000 --n-permutations 10000 --seed 42 --n-jobs "$N_JOBS" \
    2>&1 | tee "$dir.log"
  RUN_ARGS+=(--run "$id" "$x" "$z" "$dir")
done

# Pre-registered no-Z baseline (EXP-004 had it only post hoc).
mkdir -p "$OUT/no_z_baseline"
"$PY" scripts/evaluate_no_z_permutation_baseline.py \
  --real-path "$REAL" --synthetic-path "$SYN" --output-dir "$OUT/no_z_baseline" \
  --columns LIMIT_BAL PAY_AMT1 BILL_AMT1 AGE --target-column "$TARGET" \
  --n-permutations 10000 --seed 42 --n-jobs "$N_JOBS" 2>&1 | tee "$OUT/no_z_baseline/run.log"

"$PY" scripts/summarize_conditional_screening.py "${RUN_ARGS[@]}" --output-dir "$OUT/summary" 2>&1 | tee "$OUT/summary.log"

# D2 risk structure (EXP-003 style), descriptive only.
mkdir -p "$RISK"
"$PY" scripts/evaluate_amount_fraud_structure.py \
  --real-path "$REAL" --synthetic-path "$SYN" --output-dir "$RISK" \
  --amount-column LIMIT_BAL --target-column "$TARGET" --z-column PAY_0 \
  --bin-quantiles 0.5,0.75,0.9,0.95 --min-subgroup-n 50 --min-cell-n 100 --n-bootstrap 1000 --seed 42 \
  --n-jobs "$N_JOBS" 2>&1 | tee "$RISK/run.log"
