#!/usr/bin/env bash
# EXP-010 §9 (wNMIS binning sensitivity) and §10 (Zhang 2026 C2ST decomposition) on UCI Default + TabPC.
# Same draws as EXP-010; EW10 and the decomposition's "full" are checked against the original run. CPU only.
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-/home/youngseok3/.conda/envs/tabpc/bin/python}
ORIGINAL=results/fidelity/default_credit/stronger_metrics
BINNING_OUT=results/fidelity/default_credit/stronger_metrics_binning
DECOMP_OUT=results/fidelity/default_credit/stronger_metrics_c2st_decomposition

for d in "$BINNING_OUT" "$DECOMP_OUT"; do
  if [ -e "$d" ]; then echo "$d already exists; refusing to overwrite results" >&2; exit 1; fi
done

COMMON=(--real-path data/processed/default_credit/train.csv
        --synthetic-path data/synthetic/default_credit/tabpc_main_best_24300.csv
        --numerical LIMIT_BAL AGE BILL_AMT1 BILL_AMT2 BILL_AMT3 BILL_AMT4 BILL_AMT5 BILL_AMT6
                    PAY_AMT1 PAY_AMT2 PAY_AMT3 PAY_AMT4 PAY_AMT5 PAY_AMT6
        --categorical SEX EDUCATION MARRIAGE PAY_0 PAY_2 PAY_3 PAY_4 PAY_5 PAY_6
        --target "default payment next month" --high-cardinality
        --focus-pairs "LIMIT_BAL:PAY_0" "LIMIT_BAL:default payment next month" "PAY_0:default payment next month"
        --matched-n 5370 --floor-n 2685 --repeats 30 --seed 42)

# §9: binning sensitivity (wNMIS only).
mkdir -p "$BINNING_OUT"
for setting in "ew10 equal_width 10" "ew20 equal_width 20" "q10 quantile 10" "q20 quantile 20"; do
  read -r name binning bins <<< "$setting"
  mkdir -p "$BINNING_OUT/$name"
  OMP_NUM_THREADS=8 "$PY" scripts/evaluate_stronger_fidelity.py "${COMMON[@]}" --output-dir "$BINNING_OUT/$name" \
    --binning "$binning" --n-bins "$bins" --wnmis-only 2>&1 | grep -v Warning | tee "$BINNING_OUT/$name/run.log"
done
if cmp -s "$ORIGINAL/wnmis_runs.csv" "$BINNING_OUT/ew10/wnmis_runs.csv"; then
  echo "EW10 reproduces EXP-010 wnmis_runs.csv: SAME" | tee "$BINNING_OUT/ew10_reproduction_check.txt"
else
  echo "EW10 reproduces EXP-010 wnmis_runs.csv: DIFFERENT" | tee "$BINNING_OUT/ew10_reproduction_check.txt"
fi

# §10: C2ST decomposition.
mkdir -p "$DECOMP_OUT"
OMP_NUM_THREADS=8 "$PY" scripts/evaluate_stronger_fidelity.py "${COMMON[@]}" --output-dir "$DECOMP_OUT" \
  --c2st-decomposition 2>&1 | grep -v Warning | tee "$DECOMP_OUT/run.log"
