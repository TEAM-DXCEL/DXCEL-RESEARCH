#!/usr/bin/env bash
# EXP-007 §9: wNMIS binning sensitivity on Sparkov + TabDiff (same draws as EXP-007, no C2ST).
# EW10 reproduces the paper-definition result of EXP-007 §4 and is checked byte-for-byte. CPU only.
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-/home/youngseok3/.conda/envs/tabpc/bin/python}
OUT=results/fidelity/fraud_detection/stronger_metrics_binning
ORIGINAL=results/fidelity/fraud_detection/stronger_metrics

if [ -e "$OUT" ]; then echo "$OUT already exists; refusing to overwrite results" >&2; exit 1; fi
mkdir -p "$OUT"

for setting in "ew10 equal_width 10" "ew20 equal_width 20" "q10 quantile 10" "q20 quantile 20"; do
  read -r name binning bins <<< "$setting"
  mkdir -p "$OUT/$name"
  OMP_NUM_THREADS=8 "$PY" scripts/evaluate_stronger_fidelity.py \
    --real-path TabDiff/data/fraud_detection/train.csv \
    --synthetic-path data/synthetic/fraud_detection/tabdiff_final_1167007.csv \
    --output-dir "$OUT/$name" --matched-n 6099 --floor-n 3049 --repeats 30 --seed 42 \
    --binning "$binning" --n-bins "$bins" --wnmis-only 2>&1 | grep -v Warning | tee "$OUT/$name/run.log"
done

# The EW10 wNMIS rows must equal the original EXP-007 run (same draws, same definition).
if cmp -s "$ORIGINAL/wnmis_runs.csv" "$OUT/ew10/wnmis_runs.csv"; then
  echo "EW10 reproduces EXP-007 wnmis_runs.csv: SAME" | tee "$OUT/ew10_reproduction_check.txt"
else
  echo "EW10 reproduces EXP-007 wnmis_runs.csv: DIFFERENT" | tee "$OUT/ew10_reproduction_check.txt"
fi
