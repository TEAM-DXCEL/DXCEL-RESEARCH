#!/usr/bin/env bash
# Finish the official TabSyn fraud run and evaluate it after generation.
set -euo pipefail

cd /home/youngseok3/Dxcel
export CUDA_VISIBLE_DEVICES=1
export PYTHONHASHSEED=42

TABSYN_PYTHON=/home/youngseok3/.conda/envs/tabsyn/bin/python
EVAL_PYTHON=/home/youngseok3/.conda/envs/tabdiff/bin/python

"$TABSYN_PYTHON" -u scripts/run_tabsyn_fraud_full.py >> logs/tabsyn_fraud_detection_full_restart.log 2>&1

# Evaluation uses its own environments for individual metrics.
unset CUDA_VISIBLE_DEVICES
set +e
"$EVAL_PYTHON" -u scripts/run_fraud_generator_evaluation.py --model tabsyn >> logs/tabsyn_fraud_evaluation_supervisor.log 2>&1
evaluation_code=$?
"$EVAL_PYTHON" -u scripts/retry_fraud_generator_evaluation.py --model tabsyn >> logs/tabsyn_fraud_evaluation_retry_supervisor.log 2>&1
retry_code=$?
set -e

"$EVAL_PYTHON" -u scripts/audit_fraud_generator_output.py --model tabsyn >> logs/tabsyn_fraud_integrity_audit.log 2>&1
printf 'TabSyn pipeline finished: evaluation exit=%s, retry exit=%s\n' "$evaluation_code" "$retry_code"
