#!/usr/bin/env python3
"""EXP-001 entry point for the Amount--Fraud structure analysis.

All logic lives in ``evaluate_amount_fraud_structure.py``; this wrapper only
fixes the EXP-001 inputs so the original command keeps reproducing
``results/fidelity/credit_fraud_10k/amount_fraud_structure/``.  Extra
command-line arguments are appended and override these defaults.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from evaluate_amount_fraud_structure import main  # noqa: E402


EXP001_ARGS = [
    "--real-path", "TabDiff/data/credit_fraud_10k/train.csv",
    "--synthetic-path", "data/synthetic/credit_fraud_10k/tabdiff_final_8000.csv",
    "--output-dir", "results/fidelity/credit_fraud_10k/amount_fraud_structure",
    "--amount-column", "amount",
    "--num-bins", "10",
]


if __name__ == "__main__":
    main(EXP001_ARGS + sys.argv[1:])
