#!/usr/bin/env python3
"""Evaluate SDMetrics DCRBaselineProtection for fraud_detection.

This wrapper reuses the first experiment's official SDMetrics protocol and
runtime seed handling, changing only the dataset schema, table name, and
paths.  It uses TabDiff Actual Train as the real reference and the final
synthetic table.  Privacy Holdout and External Real Test are not loaded.
"""

from __future__ import annotations

import argparse
import inspect
import json
import resource
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sdmetrics
from sdmetrics.single_table import DCRBaselineProtection

import evaluate_dcr_baseline_10k as protocol


# Reconfigure the imported first-experiment protocol at runtime.  This does
# not modify the official SDMetrics package or the first-experiment script.
protocol.TABLE_NAME = "fraud_detection"
protocol.NUMERICAL_COLUMNS = [
    "amt",
    "lat",
    "long",
    "city_pop",
    "merch_lat",
    "merch_long",
    "age",
]
protocol.CATEGORICAL_COLUMNS = [
    "transaction_hour",
    "transaction_weekday",
    "transaction_month",
    "merchant",
    "category",
    "gender",
    "city",
    "state",
    "job",
    "is_fraud",
]
protocol.ALL_COLUMNS = protocol.NUMERICAL_COLUMNS + protocol.CATEGORICAL_COLUMNS

TABLE_NAME = protocol.TABLE_NAME
NUM_ROWS_SUBSAMPLE = 1000
NUM_ITERATIONS = 20
SEED = 42


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--real-path",
        type=Path,
        default=Path("TabDiff/data/fraud_detection/train.csv"),
    )
    parser.add_argument(
        "--synthetic-path",
        type=Path,
        default=Path("data/synthetic/fraud_detection/tabdiff_final_1167007.csv"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/privacy/fraud_detection/dcr_baseline"),
    )
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument(
        "--num-rows-subsample", type=int, default=NUM_ROWS_SUBSAMPLE
    )
    parser.add_argument("--num-iterations", type=int, default=NUM_ITERATIONS)
    return parser.parse_args()


def rss_gib() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**2))


def jsonable(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    return value


def class_summary(frame: pd.DataFrame) -> dict[str, Any]:
    counts = frame["is_fraud"].astype(int).value_counts().sort_index()
    return {
        "rows": int(len(frame)),
        "normal_count": int(counts.get(0, 0)),
        "fraud_count": int(counts.get(1, 0)),
        "fraud_ratio": float(counts.get(1, 0) / len(frame)),
    }


def stability_summary(frame: pd.DataFrame) -> dict[str, dict[str, float]]:
    return {
        metric: {
            "mean": float(frame[metric].mean()),
            "std": float(frame[metric].std(ddof=1)),
            "min": float(frame[metric].min()),
            "max": float(frame[metric].max()),
        }
        for metric in [
            "score",
            "synthetic_data_median",
            "random_data_median",
            "synthetic_to_random_dcr_ratio",
        ]
    }


def main() -> None:
    args = parse_args()
    if args.num_rows_subsample <= 0 or args.num_iterations <= 0:
        raise ValueError("num_rows_subsample and num_iterations must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    started_at = datetime.now(timezone.utc)
    started_monotonic = time.monotonic()

    print("=== SDMetrics DCR Baseline Protection ===", flush=True)
    print(f"sdmetrics_version: {sdmetrics.__version__}", flush=True)
    print(
        "compute_breakdown_signature: "
        f"{inspect.signature(DCRBaselineProtection.compute_breakdown)}",
        flush=True,
    )
    print("public_seed_argument: False", flush=True)
    print("runtime_class_seed_used: True", flush=True)
    print(
        "official_subsample_behavior: each iteration samples num_rows_subsample "
        "from real, synthetic, and generated random data; no full pairwise matrix",
        flush=True,
    )
    print("privacy_holdout_used: False", flush=True)
    print("external_real_test_used: False", flush=True)
    print(flush=True)

    real = protocol.load_and_validate(args.real_path, "Real Training")
    synthetic = protocol.load_and_validate(args.synthetic_path, "Synthetic")
    schema_validation = protocol.validate_schema(real, synthetic)
    metadata = protocol.build_metadata()
    print("[Metadata]", json.dumps(metadata, ensure_ascii=False), flush=True)

    if args.num_rows_subsample > min(len(real), len(synthetic)):
        raise ValueError("num_rows_subsample exceeds at least one input dataset")

    print("=== Official compute_breakdown primary result ===", flush=True)
    print(f"num_rows_subsample: {args.num_rows_subsample}", flush=True)
    print(f"num_iterations: {args.num_iterations}", flush=True)
    main_started = time.monotonic()
    official, official_warnings = protocol.compute_official_breakdown(
        real=real,
        synthetic=synthetic,
        metadata=metadata,
        num_rows_subsample=args.num_rows_subsample,
        num_iterations=args.num_iterations,
        seed=args.seed,
    )
    main_seconds = time.monotonic() - main_started
    print(json.dumps(official, ensure_ascii=False, indent=2), flush=True)
    print(f"official_main_seconds: {main_seconds:.3f}", flush=True)
    if official_warnings:
        print("official_api_warnings:", flush=True)
        for warning in sorted(set(official_warnings)):
            print(f"- {warning}", flush=True)

    print("=== Separate single-iteration stability diagnostic ===", flush=True)
    stability_started = time.monotonic()
    stability, stability_warnings = protocol.run_single_iteration_sanity(
        real=real,
        synthetic=synthetic,
        metadata=metadata,
        num_rows_subsample=args.num_rows_subsample,
        seed=args.seed,
        num_iterations=args.num_iterations,
    )
    stability_seconds = time.monotonic() - stability_started
    stability.to_csv(args.output_dir / "stability_results.csv", index=False)
    # Preserve the first experiment's filename as a protocol-compatible alias.
    stability.to_csv(args.output_dir / "dcr_baseline_iteration_sanity.csv", index=False)
    print(stability.to_string(index=False, float_format=lambda value: f"{value:.8f}"), flush=True)
    print(stability_summary(stability), flush=True)
    print(f"stability_seconds: {stability_seconds:.3f}", flush=True)

    summary = protocol.make_summary(
        official=official,
        sanity=stability,
        num_rows_subsample=args.num_rows_subsample,
        num_iterations=args.num_iterations,
    )
    summary.to_csv(args.output_dir / "dcr_baseline_summary.csv", index=False)

    breakdown = {
        "metric": "DCRBaselineProtection",
        "api": "sdmetrics.single_table.DCRBaselineProtection.compute_breakdown",
        "table_name": TABLE_NAME,
        "sdmetrics_version": sdmetrics.__version__,
        "compute_breakdown_signature": str(
            inspect.signature(DCRBaselineProtection.compute_breakdown)
        ),
        "num_rows_subsample": args.num_rows_subsample,
        "num_iterations": args.num_iterations,
        "seed": args.seed,
        "official_average_result": official,
        "stability_summary": stability_summary(stability),
        "official_api_returns_iteration_values": False,
        "ratio_note": (
            "The official score averages min(per-iteration synthetic median / "
            "random median, 1). The reported raw ratio is the uncapped ratio of "
            "the official average medians and can differ from the official score."
        ),
        "iteration_note": (
            "Stability values come from separate official API calls with "
            "num_iterations=1."
        ),
    }
    (args.output_dir / "dcr_baseline_breakdown.json").write_text(
        json.dumps(jsonable(breakdown), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    total_seconds = time.monotonic() - started_monotonic
    metadata_output = {
        "analysis": "fraud_detection DCR Baseline Protection",
        "started_at_utc": started_at.isoformat(),
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_runtime_seconds": total_seconds,
        "official_main_runtime_seconds": main_seconds,
        "stability_runtime_seconds": stability_seconds,
        "peak_rss_gib_observed": rss_gib(),
        "real_path": str(args.real_path),
        "synthetic_path": str(args.synthetic_path),
        "privacy_holdout_used": False,
        "external_real_test_used": False,
        "real_summary": class_summary(real),
        "synthetic_summary": class_summary(synthetic),
        "schema_validation": schema_validation,
        "metadata": metadata,
        "sdmetrics_version": sdmetrics.__version__,
        "compute_breakdown_signature": str(
            inspect.signature(DCRBaselineProtection.compute_breakdown)
        ),
        "num_rows_subsample": args.num_rows_subsample,
        "num_iterations": args.num_iterations,
        "seed": args.seed,
        "public_seed_argument": False,
        "runtime_class_seed_attribute": "DCRBaselineProtection._seed",
        "runtime_class_seed_value": args.seed,
        "official_api_warnings": sorted(set(official_warnings)),
        "stability_warnings": sorted(set(stability_warnings)),
        "official_subsample_behavior": (
            "Each official iteration samples num_rows_subsample rows from real and "
            "synthetic inputs and from an internally generated random table."
        ),
        "previous_overfitting_result": {
            "score": 0.9684,
            "closer_to_training": 0.49715,
            "closer_to_holdout": 0.50285,
        },
        "interpretation": {
            "higher_score": "synthetic is less close to real than random baseline",
            "lower_score": "synthetic is closer to real than random baseline",
            "distance_based_indicator_only": True,
            "formal_privacy_guarantee": False,
            "fraud_only_dcr": False,
        },
        "not_performed": [
            "Privacy Holdout",
            "External Real Test",
            "Singling-Out",
            "Linkability",
            "Inference",
            "fraud-only DCR",
            "additional synthetic generation",
            "hyperparameter tuning",
            "aggregate privacy score",
        ],
        "python_version": sys.version,
    }
    (args.output_dir / "run_metadata.json").write_text(
        json.dumps(jsonable(metadata_output), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print("=== Saved files ===", flush=True)
    for path in sorted(args.output_dir.iterdir()):
        print(path, flush=True)
    print(f"total_seconds: {total_seconds:.3f}", flush=True)
    print(f"peak_rss_gib_observed: {rss_gib():.3f}", flush=True)


if __name__ == "__main__":
    main()
