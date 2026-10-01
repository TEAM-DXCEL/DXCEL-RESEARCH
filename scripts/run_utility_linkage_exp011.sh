#!/usr/bin/env bash
# EXP-011: pre-registered cell-level fidelity-utility linkage on UCI Default + TabPC
# (see experiments/EXP-011_*.md §2). CPU only.
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-/home/youngseok3/.conda/envs/tabdiff/bin/python}
TARGET="default payment next month"
TEST=data/processed/default_credit/test.csv
PRED=results/utility/default_credit/tabpc_main/linkage_inputs
FID=results/fidelity/default_credit/limit_bal_pay0_structure
OUT=results/linkage/default_credit/lift_loss_vs_fnr

for d in "$PRED" "$OUT"; do
  if [ -e "$d" ]; then echo "$d already exists; refusing to overwrite results" >&2; exit 1; fi
done

"$PY" scripts/convert_default_utility_predictions.py --test-path "$TEST" \
  --predictions results/utility/default_credit/tabpc_main/test_predictions.csv --output-dir "$PRED"

COMMON=(--test-path "$TEST" --trtr-predictions "$PRED/trtr_test_predictions.csv"
        --tstr-predictions "$PRED/tstr_test_predictions.csv" --fidelity-dir "$FID"
        --amount-column LIMIT_BAL --z-column PAY_0 --target-column "$TARGET"
        --min-test-fraud 30 --min-eligible-cells 6 --n-permutations 10000 --n-bootstrap 10000 --seed 42)

mkdir -p "$OUT" "$OUT/secondary_fpr_matched" "$OUT/secondary_threshold_free"
"$PY" scripts/evaluate_fidelity_utility_linkage.py "${COMMON[@]}" --output-dir "$OUT" 2>&1 | tee "$OUT/run.log"
"$PY" scripts/evaluate_fidelity_utility_linkage.py "${COMMON[@]}" --tstr-fpr-matched \
  --output-dir "$OUT/secondary_fpr_matched" 2>&1 | tee "$OUT/secondary_fpr_matched/run.log"
"$PY" scripts/evaluate_fidelity_utility_linkage.py "${COMMON[@]}" --utility score \
  --output-dir "$OUT/secondary_threshold_free" 2>&1 | tee "$OUT/secondary_threshold_free/run.log"
