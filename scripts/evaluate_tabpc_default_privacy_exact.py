"""Exact-match component of Default/TabPC privacy protocol; no holdout is read."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "data/processed/default_credit/train.csv"
SYNTHETIC = ROOT / "data/synthetic/default_credit/tabpc_main_best_24300.csv"
SCHEMA = ROOT / "data/processed/default_credit/tabpc_schema.json"
OUT = ROOT / "results/privacy/default_credit/tabpc_main"


def main() -> None:
    schema = json.loads(SCHEMA.read_text())
    columns = schema["column_order"]
    real = pd.read_csv(TRAIN)
    synthetic = pd.read_csv(SYNTHETIC)
    if real.columns.tolist() != columns or synthetic.columns.tolist() != columns:
        raise ValueError("Real/Synthetic column order differs from the fixed schema")
    if len(real) != 24_300 or len(synthetic) != 24_300:
        raise ValueError("Unexpected Real/Synthetic row counts")
    if real.isna().any().any() or synthetic.isna().any().any():
        raise ValueError("Missing values make exact equality ambiguous")
    if not np.isfinite(real.to_numpy(float)).all() or not np.isfinite(synthetic.to_numpy(float)).all():
        raise ValueError("Nonfinite values make exact equality ambiguous")

    real_keys = set(map(tuple, real.to_numpy(dtype=np.float64)))
    synthetic_keys = list(map(tuple, synthetic.to_numpy(dtype=np.float64)))
    matching_rows = int(sum(row in real_keys for row in synthetic_keys))
    matching_unique_patterns = len(set(synthetic_keys) & real_keys)
    duplicate_excess = int(synthetic.duplicated().sum())
    duplicate_group_rows = int(synthetic.duplicated(keep=False).sum())
    summary = {
        "component": "Exact Match",
        "real_reference": str(TRAIN),
        "synthetic_path": str(SYNTHETIC),
        "real_train_rows": len(real),
        "synthetic_rows": len(synthetic),
        "synthetic_duplicate_excess_rows": duplicate_excess,
        "synthetic_rows_in_duplicate_groups": duplicate_group_rows,
        "synthetic_duplicate_excess_rate": duplicate_excess / len(synthetic),
        "synthetic_rows_exactly_matching_real_train": matching_rows,
        "unique_exact_matching_patterns": matching_unique_patterns,
        "exact_match_rate": matching_rows / len(synthetic),
        "exact_match_percent": 100 * matching_rows / len(synthetic),
        "status": "complete",
        "interpretation_limit": "Exact Match alone cannot establish or rule out memorization; DCR/MIA require an unexposed non-member reference.",
        "unread_inputs": ["Validation", "External Real Test", "Privacy Holdout"],
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "exact_match_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
