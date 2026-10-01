#!/usr/bin/env python3
"""Evaluate SDMetrics DCROverfittingProtection for fraud_detection.

The primary result uses the official SDMetrics 0.31.1
DCROverfittingProtection.compute_breakdown API with a 1,000-row sample per
dataset and 20 internal iterations.  A separate 20-call, one-iteration
diagnostic records stability; it does not replace the official multi-iteration
result.

Only TabDiff Actual Train, the final synthetic table, and Privacy Holdout are
loaded.  External Real Test and all other privacy/utility evaluations are out
of scope.
"""

from __future__ import annotations

import argparse
import inspect
import json
import random
import resource
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sdmetrics
from sdmetrics.single_table import DCROverfittingProtection


TABLE_NAME = "fraud_detection"
NUM_ROWS_SUBSAMPLE = 1000
NUM_ITERATIONS = 20
SEED = 42

NUMERICAL_COLUMNS = [
    "amt",
    "lat",
    "long",
    "city_pop",
    "merch_lat",
    "merch_long",
    "age",
]
CATEGORICAL_COLUMNS = [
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
ALL_COLUMNS = NUMERICAL_COLUMNS + CATEGORICAL_COLUMNS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--real-training-path",
        type=Path,
        default=Path("TabDiff/data/fraud_detection/train.csv"),
    )
    parser.add_argument(
        "--synthetic-path",
        type=Path,
        default=Path("data/synthetic/fraud_detection/tabdiff_final_1167007.csv"),
    )
    parser.add_argument(
        "--privacy-holdout-path",
        type=Path,
        default=Path("data/processed/fraud_detection/privacy_holdout.csv"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/privacy/fraud_detection/dcr_overfitting"),
    )
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument(
        "--num-rows-subsample", type=int, default=NUM_ROWS_SUBSAMPLE
    )
    parser.add_argument("--num-iterations", type=int, default=NUM_ITERATIONS)
    return parser.parse_args()


def rss_gib() -> float:
    # Linux ru_maxrss is reported in KiB.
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


def build_metadata() -> dict[str, Any]:
    columns: dict[str, dict[str, str]] = {}
    for column in NUMERICAL_COLUMNS:
        columns[column] = {"sdtype": "numerical"}
    for column in CATEGORICAL_COLUMNS:
        columns[column] = {"sdtype": "categorical"}
    return {"tables": {TABLE_NAME: {"columns": columns}}}


def load_and_validate(path: Path, name: str) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"{name} file not found: {path}")
    frame = pd.read_csv(path)
    if list(frame.columns) != ALL_COLUMNS:
        raise ValueError(
            f"{name} schema mismatch. Expected {ALL_COLUMNS}, got {frame.columns.tolist()}"
        )
    missing = frame.isna().sum()
    if int(missing.sum()) != 0:
        raise ValueError(f"{name} contains missing values: {missing[missing > 0].to_dict()}")

    for column in NUMERICAL_COLUMNS:
        values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)
        if np.isnan(values).any() or not np.isfinite(values).all():
            raise ValueError(f"{name}.{column} contains NaN, Inf, or non-numeric values")

    target = pd.to_numeric(frame["is_fraud"], errors="coerce")
    if target.isna().any() or not target.isin([0, 1]).all():
        raise ValueError(f"{name}.is_fraud must contain only 0/1")

    counts = target.astype(int).value_counts().sort_index().to_dict()
    print(f"[{name}] shape={frame.shape}", flush=True)
    print(f"[{name}] columns={frame.columns.tolist()}", flush=True)
    print(f"[{name}] dtypes:\n{frame.dtypes.to_string()}", flush=True)
    print(f"[{name}] missing_values=0; numeric_nan_inf=0", flush=True)
    print(f"[{name}] is_fraud counts={counts}", flush=True)
    return frame


def validate_schema(frames: dict[str, pd.DataFrame]) -> dict[str, Any]:
    first_name = next(iter(frames))
    first_columns = list(frames[first_name].columns)
    column_order_match = all(list(frame.columns) == first_columns for frame in frames.values())
    dtype_by_dataset = {
        name: {column: str(frame[column].dtype) for column in ALL_COLUMNS}
        for name, frame in frames.items()
    }
    exact_dtype_match = all(
        dtype_by_dataset[name] == dtype_by_dataset[first_name] for name in frames
    )
    logical_type_match = True
    for frame in frames.values():
        logical_type_match &= all(
            pd.api.types.is_numeric_dtype(frame[column]) for column in NUMERICAL_COLUMNS
        )
        logical_type_match &= all(column in frame.columns for column in CATEGORICAL_COLUMNS)
    result = {
        "column_order_match": bool(column_order_match),
        "exact_pandas_dtype_match": bool(exact_dtype_match),
        "logical_metadata_type_match": bool(logical_type_match),
        "dtype_by_dataset": dtype_by_dataset,
        "note": (
            "Physical pandas dtypes may differ for integer-valued numerical columns, "
            "but the same SDMetrics logical metadata types are used for every dataset."
        ),
    }
    if not column_order_match or not logical_type_match:
        raise ValueError(f"Schema validation failed: {result}")
    print("[Schema validation]", json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    return result


def class_summary(frame: pd.DataFrame) -> dict[str, Any]:
    counts = frame["is_fraud"].astype(int).value_counts().sort_index()
    return {
        "rows": int(len(frame)),
        "normal_count": int(counts.get(0, 0)),
        "fraud_count": int(counts.get(1, 0)),
        "fraud_ratio": float(counts.get(1, 0) / len(frame)),
    }


def set_seed(seed: int) -> None:
    # SDMetrics 0.31.1 uses pandas.sample without a random_state argument.
    # Global RNG seeding reproduces the official implementation without editing it.
    random.seed(seed)
    np.random.seed(seed)


def compute_official(
    real_training: pd.DataFrame,
    synthetic: pd.DataFrame,
    privacy_holdout: pd.DataFrame,
    metadata: dict[str, Any],
    num_rows_subsample: int,
    num_iterations: int,
    seed: int,
) -> tuple[dict[str, Any], list[str]]:
    set_seed(seed)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = DCROverfittingProtection.compute_breakdown(
            real_training_data=real_training,
            synthetic_data=synthetic,
            real_validation_data=privacy_holdout,
            metadata=metadata,
            table_name=TABLE_NAME,
            num_rows_subsample=num_rows_subsample,
            num_iterations=num_iterations,
        )
    normalized = {
        "score": float(result["score"]),
        "synthetic_data_percentages": {
            "closer_to_training": float(
                result["synthetic_data_percentages"]["closer_to_training"]
            ),
            "closer_to_holdout": float(
                result["synthetic_data_percentages"]["closer_to_holdout"]
            ),
        },
    }
    return normalized, sorted({str(item.message) for item in caught})


def single_iteration_diagnostic(
    real_training: pd.DataFrame,
    synthetic: pd.DataFrame,
    privacy_holdout: pd.DataFrame,
    metadata: dict[str, Any],
    num_rows_subsample: int,
    num_iterations: int,
    seed: int,
) -> tuple[pd.DataFrame, list[str]]:
    rows: list[dict[str, Any]] = []
    warnings_seen: set[str] = set()
    for iteration in range(1, num_iterations + 1):
        iteration_seed = seed + iteration - 1
        result, iteration_warnings = compute_official(
            real_training=real_training,
            synthetic=synthetic,
            privacy_holdout=privacy_holdout,
            metadata=metadata,
            num_rows_subsample=num_rows_subsample,
            num_iterations=1,
            seed=iteration_seed,
        )
        warnings_seen.update(iteration_warnings)
        rows.append(
            {
                "iteration": iteration,
                "seed": iteration_seed,
                "score": result["score"],
                "closer_to_training": result["synthetic_data_percentages"][
                    "closer_to_training"
                ],
                "closer_to_holdout": result["synthetic_data_percentages"][
                    "closer_to_holdout"
                ],
            }
        )
        print(
            f"[stability {iteration:02d}/{num_iterations}] "
            f"score={result['score']:.6f}, "
            f"training={result['synthetic_data_percentages']['closer_to_training']:.6f}, "
            f"holdout={result['synthetic_data_percentages']['closer_to_holdout']:.6f}",
            flush=True,
        )
    return pd.DataFrame(rows), sorted(warnings_seen)


def stability_summary(frame: pd.DataFrame) -> dict[str, dict[str, float]]:
    return {
        metric: {
            "mean": float(frame[metric].mean()),
            "std": float(frame[metric].std(ddof=1)),
            "min": float(frame[metric].min()),
            "max": float(frame[metric].max()),
        }
        for metric in ["score", "closer_to_training", "closer_to_holdout"]
    }


def summary_frame(
    official: dict[str, Any],
    stability: pd.DataFrame,
    num_rows_subsample: int,
    num_iterations: int,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    official_values = {
        "score": official["score"],
        "closer_to_training": official["synthetic_data_percentages"]["closer_to_training"],
        "closer_to_holdout": official["synthetic_data_percentages"]["closer_to_holdout"],
    }
    for metric, value in official_values.items():
        rows.append(
            {
                "result_type": "official_compute_breakdown_average",
                "metric": metric,
                "value": value,
                "percentage": value * 100.0,
                "num_rows_subsample": num_rows_subsample,
                "num_iterations": num_iterations,
                "note": "Primary result from official SDMetrics API",
            }
        )
    for metric in official_values:
        values = stability[metric].to_numpy(dtype=float)
        for statistic, value in [
            ("mean", values.mean()),
            ("std", values.std(ddof=1)),
            ("min", values.min()),
            ("max", values.max()),
        ]:
            rows.append(
                {
                    "result_type": "single_iteration_sanity",
                    "metric": f"{metric}_{statistic}",
                    "value": float(value),
                    "percentage": float(value * 100.0),
                    "num_rows_subsample": num_rows_subsample,
                    "num_iterations": num_iterations,
                    "note": "Separate official API calls with num_iterations=1",
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    args = parse_args()
    if args.num_rows_subsample <= 0 or args.num_iterations <= 0:
        raise ValueError("num_rows_subsample and num_iterations must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    started_at = datetime.now(timezone.utc)
    started_monotonic = time.monotonic()
    print("=== SDMetrics DCR Overfitting Protection ===", flush=True)
    print(f"sdmetrics_version: {sdmetrics.__version__}", flush=True)
    print(
        "compute_breakdown_signature: "
        f"{inspect.signature(DCROverfittingProtection.compute_breakdown)}",
        flush=True,
    )
    print(
        "official_subsample_behavior: each iteration samples num_rows_subsample "
        "from real training, synthetic, and validation data; no full pairwise matrix",
        flush=True,
    )
    print("external_real_test_used: False", flush=True)
    print(flush=True)

    real_training = load_and_validate(args.real_training_path, "Real Training")
    synthetic = load_and_validate(args.synthetic_path, "Synthetic")
    privacy_holdout = load_and_validate(args.privacy_holdout_path, "Privacy Holdout")
    frames = {
        "real_training": real_training,
        "synthetic": synthetic,
        "privacy_holdout": privacy_holdout,
    }
    schema_validation = validate_schema(frames)
    metadata = build_metadata()
    print("[Metadata]", json.dumps(metadata, ensure_ascii=False), flush=True)

    if args.num_rows_subsample > min(len(real_training), len(synthetic), len(privacy_holdout)):
        raise ValueError("num_rows_subsample exceeds at least one dataset")

    print("=== Official main result ===", flush=True)
    print(f"num_rows_subsample: {args.num_rows_subsample}", flush=True)
    print(f"num_iterations: {args.num_iterations}", flush=True)
    main_started = time.monotonic()
    official, official_warnings = compute_official(
        real_training=real_training,
        synthetic=synthetic,
        privacy_holdout=privacy_holdout,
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
        for warning in official_warnings:
            print(f"- {warning}", flush=True)

    print("=== Separate stability diagnostic ===", flush=True)
    stability_started = time.monotonic()
    stability, stability_warnings = single_iteration_diagnostic(
        real_training=real_training,
        synthetic=synthetic,
        privacy_holdout=privacy_holdout,
        metadata=metadata,
        num_rows_subsample=args.num_rows_subsample,
        num_iterations=args.num_iterations,
        seed=args.seed,
    )
    stability_seconds = time.monotonic() - stability_started
    stability.to_csv(args.output_dir / "stability_results.csv", index=False)
    # Keep the name used by the first experiment as a convenient protocol match.
    stability.to_csv(args.output_dir / "dcr_iteration_sanity.csv", index=False)
    print(stability_summary(stability), flush=True)
    print(f"stability_seconds: {stability_seconds:.3f}", flush=True)

    summary = summary_frame(
        official=official,
        stability=stability,
        num_rows_subsample=args.num_rows_subsample,
        num_iterations=args.num_iterations,
    )
    summary.to_csv(args.output_dir / "dcr_overfitting_summary.csv", index=False)

    breakdown = {
        "metric": "DCROverfittingProtection",
        "api": "sdmetrics.single_table.DCROverfittingProtection.compute_breakdown",
        "table_name": TABLE_NAME,
        "sdmetrics_version": sdmetrics.__version__,
        "compute_breakdown_signature": str(
            inspect.signature(DCROverfittingProtection.compute_breakdown)
        ),
        "num_rows_subsample": args.num_rows_subsample,
        "num_iterations": args.num_iterations,
        "seed": args.seed,
        "official_average_result": official,
        "stability_summary": stability_summary(stability),
        "official_api_returns_iteration_values": False,
        "note": (
            "The official multi-iteration call returns averages only. Stability values "
            "come from 20 separate official calls with num_iterations=1."
        ),
    }
    (args.output_dir / "dcr_breakdown.json").write_text(
        json.dumps(jsonable(breakdown), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    total_seconds = time.monotonic() - started_monotonic
    metadata_output = {
        "analysis": "fraud_detection DCR Overfitting Protection",
        "started_at_utc": started_at.isoformat(),
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_runtime_seconds": total_seconds,
        "official_main_runtime_seconds": main_seconds,
        "stability_runtime_seconds": stability_seconds,
        "peak_rss_gib_observed": rss_gib(),
        "real_training_path": str(args.real_training_path),
        "synthetic_path": str(args.synthetic_path),
        "privacy_holdout_path": str(args.privacy_holdout_path),
        "external_real_test_used": False,
        "real_training_summary": class_summary(real_training),
        "synthetic_summary": class_summary(synthetic),
        "privacy_holdout_summary": class_summary(privacy_holdout),
        "schema_validation": schema_validation,
        "metadata": metadata,
        "sdmetrics_version": sdmetrics.__version__,
        "compute_breakdown_signature": str(
            inspect.signature(DCROverfittingProtection.compute_breakdown)
        ),
        "official_subsample_behavior": (
            "Per official iteration, pandas.sample(n=num_rows_subsample) is applied "
            "independently to training, synthetic, and holdout data."
        ),
        "num_rows_subsample": args.num_rows_subsample,
        "num_iterations": args.num_iterations,
        "seed": args.seed,
        "seed_handling": (
            "random.seed(seed) and numpy.random.seed(seed) before each official call; "
            "stability iteration i uses seed + i - 1"
        ),
        "official_api_warnings": official_warnings,
        "stability_warnings": stability_warnings,
        "interpretation": {
            "higher_score": "lower training-specific overfitting signal according to SDMetrics",
            "lower_score": "greater synthetic proximity bias toward training than holdout",
            "distance_based_indicator_only": True,
            "formal_privacy_guarantee": False,
            "fraud_only_dcr": False,
        },
        "not_performed": [
            "DCRBaselineProtection",
            "Singling-Out",
            "Linkability",
            "Inference",
            "Anonymeter",
            "fraud-only DCR",
            "External Real Test",
            "additional fidelity evaluation",
            "utility reevaluation",
            "synthetic regeneration",
            "hyperparameter tuning",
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
