"""Consolidate generation integrity with numerical ranges and exact matches."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NUMERICAL = ["amt", "lat", "long", "city_pop", "merch_lat", "merch_long", "age"]
CATEGORICAL = ["transaction_hour", "transaction_weekday", "transaction_month", "merchant",
               "category", "gender", "city", "state", "job"]
COLUMNS = NUMERICAL + CATEGORICAL + ["is_fraud"]


def bounds(path: Path) -> dict[str, tuple[float, float]]:
    result = {name: [float("inf"), float("-inf")] for name in NUMERICAL}
    for chunk in pd.read_csv(path, usecols=NUMERICAL, chunksize=200_000):
        for name in NUMERICAL:
            values = chunk[name].to_numpy(dtype=np.float64)
            if not np.isfinite(values).all():
                raise ValueError(f"{path}: nonfinite {name}")
            result[name][0] = min(result[name][0], float(values.min()))
            result[name][1] = max(result[name][1], float(values.max()))
    return {name: (item[0], item[1]) for name, item in result.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=("tabpc", "tabsyn"), required=True)
    args = parser.parse_args()
    model = args.model
    status_path = ROOT / "results" / model / "fraud_detection" / ("full/attempt2/status.json" if model == "tabpc" else "full/status.json")
    status = json.loads(status_path.read_text())
    if status["stage"] != "generation_complete" or not status["integrity"]["passed"]:
        raise RuntimeError(f"{model} generator has not passed basic integrity")
    synthetic = Path(status["synthetic"])
    real = ROOT / "TabDiff/data/fraud_detection/train.csv"
    exact_path = ROOT / "results/privacy/fraud_detection" / model / "exact_match/summary.json"
    if not exact_path.is_file():
        raise FileNotFoundError(exact_path)
    exact = json.loads(exact_path.read_text())
    if exact["synthetic_rows"] != status["sample_rows"] or exact["real_rows"] != status["train_rows"]:
        raise RuntimeError("Exact match report uses different input row counts")
    header = pd.read_csv(synthetic, nrows=0).columns.tolist()
    if header != COLUMNS:
        raise RuntimeError("Synthetic column order changed")
    real_bounds = bounds(real)
    synthetic_bounds = bounds(synthetic)
    outside = dict.fromkeys(NUMERICAL, 0)
    for chunk in pd.read_csv(synthetic, usecols=NUMERICAL, chunksize=200_000):
        for name in NUMERICAL:
            lo, hi = real_bounds[name]
            outside[name] += int(((chunk[name] < lo) | (chunk[name] > hi)).sum())
    target = {key: int(value) for key, value in status["integrity"]["target_counts"].items()}
    report = {
        "model": model, "audited_at_utc": datetime.now(timezone.utc).isoformat(),
        "synthetic_path": str(synthetic), "synthetic_sha256": status["synthetic_sha256"],
        "real_reference": str(real), "columns": header,
        "rows": status["sample_rows"], "fraud_counts": target,
        "fraud_ratio": target.get("1", 0) / status["sample_rows"],
        "nan_cells": status["integrity"]["nan_cells"],
        "infinite_numeric_cells": status["integrity"]["infinite_numeric_cells"],
        "invalid_categories": status["integrity"]["invalid_categories"],
        "invalid_target_count": status["integrity"]["invalid_target_count"],
        "internal_duplicate_excess": status["integrity"]["internal_duplicate_excess"],
        "real_train_exact_match_rows": exact["synthetic_rows_matching_real_train"],
        "numeric_ranges": {name: {"real_min": real_bounds[name][0], "real_max": real_bounds[name][1],
                                   "synthetic_min": synthetic_bounds[name][0], "synthetic_max": synthetic_bounds[name][1],
                                   "synthetic_outside_real_count": outside[name]} for name in NUMERICAL},
        "basic_integrity_passed": status["integrity"]["passed"],
    }
    output = status_path.parent / "comprehensive_integrity.json"
    if output.exists():
        raise FileExistsError(output)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(output)


if __name__ == "__main__":
    main()
