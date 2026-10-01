#!/usr/bin/env python3
"""Evaluate SDMetrics DCRBaselineProtection for credit_fraud_10k.

The primary result uses the official SDMetrics compute_breakdown API with
num_rows_subsample=1000 and num_iterations=20.  The API returns averages only,
so a separate 20-call, single-iteration diagnostic is stored for stability.
Only the actual TabDiff training data and final synthetic data are used.
"""

from __future__ import annotations

import argparse
import inspect
import json
import random
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sdmetrics
from sdmetrics.single_table import DCRBaselineProtection


TABLE_NAME = "credit_fraud_10k"
NUM_ROWS_SUBSAMPLE = 1000
NUM_ITERATIONS = 20
SEED = 42

NUMERICAL_COLUMNS = [
    "amount",
    "device_trust_score",
    "velocity_last_24h",
    "cardholder_age",
]

CATEGORICAL_COLUMNS = [
    "transaction_hour",
    "merchant_category",
    "foreign_transaction",
    "location_mismatch",
    "is_fraud",
]

ALL_COLUMNS = [
    "amount",
    "transaction_hour",
    "merchant_category",
    "foreign_transaction",
    "location_mismatch",
    "device_trust_score",
    "velocity_last_24h",
    "cardholder_age",
    "is_fraud",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--real-path",
        type=Path,
        default=Path("TabDiff/data/credit_fraud_10k/train.csv"),
    )
    parser.add_argument(
        "--synthetic-path",
        type=Path,
        default=Path("data/synthetic/credit_fraud_10k/tabdiff_final_8000.csv"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/privacy/credit_fraud_10k/dcr_baseline"),
    )
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument(
        "--num-rows-subsample", type=int, default=NUM_ROWS_SUBSAMPLE
    )
    parser.add_argument("--num-iterations", type=int, default=NUM_ITERATIONS)
    return parser.parse_args()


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
            f"{name} schema mismatch. Expected columns in this order: {ALL_COLUMNS}; "
            f"got: {frame.columns.tolist()}"
        )
    if frame.isna().any().any():
        missing = frame.isna().sum()
        raise ValueError(
            f"{name} contains missing values: "
            f"{missing[missing > 0].to_dict()}"
        )

    for column in NUMERICAL_COLUMNS:
        values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)
        if np.isnan(values).any() or not np.isfinite(values).all():
            raise ValueError(f"{name}.{column} contains NaN, Inf, or non-numeric values")

    fraud_values = set(frame["is_fraud"].astype(int).unique().tolist())
    if fraud_values != {0, 1}:
        raise ValueError(f"{name}.is_fraud must contain exactly 0 and 1, got {fraud_values}")

    print(f"[{name}] shape={frame.shape}")
    print(f"[{name}] columns={frame.columns.tolist()}")
    print(f"[{name}] dtypes:\n{frame.dtypes.to_string()}")
    print(f"[{name}] missing_values=0")
    print(
        f"[{name}] is_fraud counts="
        f"{frame['is_fraud'].value_counts().sort_index().to_dict()}"
    )
    return frame


def validate_schema(real: pd.DataFrame, synthetic: pd.DataFrame) -> dict[str, Any]:
    column_order_match = list(real.columns) == list(synthetic.columns) == ALL_COLUMNS
    real_dtypes = {column: str(real[column].dtype) for column in ALL_COLUMNS}
    synthetic_dtypes = {column: str(synthetic[column].dtype) for column in ALL_COLUMNS}
    exact_dtype_match = real_dtypes == synthetic_dtypes
    logical_type_compatible = all(
        pd.api.types.is_numeric_dtype(frame[column])
        for frame in (real, synthetic)
        for column in NUMERICAL_COLUMNS
    )

    result = {
        "column_order_match": column_order_match,
        "exact_pandas_dtype_match": exact_dtype_match,
        "logical_metadata_type_match": bool(logical_type_compatible),
        "real_dtypes": real_dtypes,
        "synthetic_dtypes": synthetic_dtypes,
    }
    if not column_order_match or not logical_type_compatible:
        raise ValueError(f"Schema validation failed: {result}")
    print("[Schema validation]", json.dumps(result, ensure_ascii=False, indent=2))
    return result


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    # SDMetrics 0.31.1 has no public seed argument. Its official class uses
    # this class attribute when constructing the random baseline. Setting the
    # runtime value is not a source-code modification.
    DCRBaselineProtection._seed = seed


def compute_official_breakdown(
    real: pd.DataFrame,
    synthetic: pd.DataFrame,
    metadata: dict[str, Any],
    num_rows_subsample: int,
    num_iterations: int,
    seed: int,
) -> tuple[dict[str, Any], list[str]]:
    set_seed(seed)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = DCRBaselineProtection.compute_breakdown(
            real_data=real,
            synthetic_data=synthetic,
            metadata=metadata,
            table_name=TABLE_NAME,
            num_rows_subsample=num_rows_subsample,
            num_iterations=num_iterations,
        )
    synthetic_median = float(result["median_DCR_to_real_data"]["synthetic_data"])
    random_median = float(
        result["median_DCR_to_real_data"]["random_data_baseline"]
    )
    raw_ratio = synthetic_median / random_median if random_median != 0 else np.nan
    normalized = {
        "score": float(result["score"]),
        "median_DCR_to_real_data": {
            "synthetic_data": synthetic_median,
            "random_data_baseline": random_median,
        },
        "synthetic_to_random_dcr_ratio_from_average_medians": float(raw_ratio),
    }
    return normalized, [str(item.message) for item in caught]


def run_single_iteration_sanity(
    real: pd.DataFrame,
    synthetic: pd.DataFrame,
    metadata: dict[str, Any],
    num_rows_subsample: int,
    seed: int,
    num_iterations: int,
) -> tuple[pd.DataFrame, list[str]]:
    rows: list[dict[str, Any]] = []
    warnings_seen: list[str] = []
    for iteration in range(1, num_iterations + 1):
        iteration_seed = seed + iteration - 1
        result, iteration_warnings = compute_official_breakdown(
            real=real,
            synthetic=synthetic,
            metadata=metadata,
            num_rows_subsample=num_rows_subsample,
            num_iterations=1,
            seed=iteration_seed,
        )
        warnings_seen.extend(iteration_warnings)
        median_values = result["median_DCR_to_real_data"]
        rows.append(
            {
                "iteration": iteration,
                "seed": iteration_seed,
                "score": result["score"],
                "synthetic_data_median": median_values["synthetic_data"],
                "random_data_median": median_values["random_data_baseline"],
                "synthetic_to_random_dcr_ratio": result[
                    "synthetic_to_random_dcr_ratio_from_average_medians"
                ],
            }
        )
    return pd.DataFrame(rows), sorted(set(warnings_seen))


def make_summary(
    official: dict[str, Any],
    sanity: pd.DataFrame,
    num_rows_subsample: int,
    num_iterations: int,
) -> pd.DataFrame:
    median_values = official["median_DCR_to_real_data"]
    rows = [
        {
            "result_type": "official_compute_breakdown_average",
            "metric": "score",
            "value": official["score"],
            "num_rows_subsample": num_rows_subsample,
            "num_iterations": num_iterations,
            "note": "Primary result from official SDMetrics API",
        },
        {
            "result_type": "official_compute_breakdown_average",
            "metric": "synthetic_data_median",
            "value": median_values["synthetic_data"],
            "num_rows_subsample": num_rows_subsample,
            "num_iterations": num_iterations,
            "note": "Average of per-iteration synthetic-to-real median DCR values",
        },
        {
            "result_type": "official_compute_breakdown_average",
            "metric": "random_data_median",
            "value": median_values["random_data_baseline"],
            "num_rows_subsample": num_rows_subsample,
            "num_iterations": num_iterations,
            "note": "Average of per-iteration random-baseline-to-real median DCR values",
        },
        {
            "result_type": "ratio_from_official_average_medians",
            "metric": "synthetic_to_random_dcr_ratio",
            "value": official["synthetic_to_random_dcr_ratio_from_average_medians"],
            "num_rows_subsample": num_rows_subsample,
            "num_iterations": num_iterations,
            "note": "Synthetic median DCR divided by random median DCR; not capped",
        },
    ]
    for metric in [
        "score",
        "synthetic_data_median",
        "random_data_median",
        "synthetic_to_random_dcr_ratio",
    ]:
        values = sanity[metric].to_numpy(dtype=float)
        rows.extend(
            [
                {
                    "result_type": "single_iteration_sanity",
                    "metric": f"{metric}_mean",
                    "value": float(values.mean()),
                    "num_rows_subsample": num_rows_subsample,
                    "num_iterations": num_iterations,
                    "note": "Mean across 20 separate official API calls with num_iterations=1",
                },
                {
                    "result_type": "single_iteration_sanity",
                    "metric": f"{metric}_std",
                    "value": float(values.std(ddof=1)),
                    "num_rows_subsample": num_rows_subsample,
                    "num_iterations": num_iterations,
                    "note": "Sample standard deviation across single-iteration calls",
                },
                {
                    "result_type": "single_iteration_sanity",
                    "metric": f"{metric}_min",
                    "value": float(values.min()),
                    "num_rows_subsample": num_rows_subsample,
                    "num_iterations": num_iterations,
                    "note": "Minimum across single-iteration calls",
                },
                {
                    "result_type": "single_iteration_sanity",
                    "metric": f"{metric}_max",
                    "value": float(values.max()),
                    "num_rows_subsample": num_rows_subsample,
                    "num_iterations": num_iterations,
                    "note": "Maximum across single-iteration calls",
                },
            ]
        )
    return pd.DataFrame(rows)


def main() -> None:
    args = parse_args()
    if args.num_rows_subsample <= 0 or args.num_iterations <= 0:
        raise ValueError("num_rows_subsample and num_iterations must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print("=== SDMetrics DCR Baseline Protection API ===")
    print(f"sdmetrics_version: {sdmetrics.__version__}")
    print(
        "compute_breakdown_signature: "
        f"{inspect.signature(DCRBaselineProtection.compute_breakdown)}"
    )
    print("public_seed_argument: False")
    print("runtime_class_seed_used: True")
    print()

    real = load_and_validate(args.real_path, "Real Training")
    synthetic = load_and_validate(args.synthetic_path, "Synthetic")
    schema_validation = validate_schema(real, synthetic)
    metadata = build_metadata()
    print("[Metadata]")
    print(json.dumps(metadata, ensure_ascii=False, indent=2))

    if args.num_rows_subsample > len(synthetic):
        raise ValueError(
            f"num_rows_subsample={args.num_rows_subsample} exceeds synthetic rows "
            f"({len(synthetic)})"
        )

    print("=== Official compute_breakdown primary result ===")
    print(f"num_rows_subsample: {args.num_rows_subsample}")
    print(f"num_iterations: {args.num_iterations}")
    official, official_warnings = compute_official_breakdown(
        real=real,
        synthetic=synthetic,
        metadata=metadata,
        num_rows_subsample=args.num_rows_subsample,
        num_iterations=args.num_iterations,
        seed=args.seed,
    )
    print(json.dumps(official, ensure_ascii=False, indent=2))

    print("=== Separate single-iteration stability sanity check ===")
    sanity, sanity_warnings = run_single_iteration_sanity(
        real=real,
        synthetic=synthetic,
        metadata=metadata,
        num_rows_subsample=args.num_rows_subsample,
        seed=args.seed,
        num_iterations=args.num_iterations,
    )
    sanity.to_csv(args.output_dir / "dcr_baseline_iteration_sanity.csv", index=False)
    print(sanity.to_string(index=False, float_format=lambda value: f"{value:.8f}"))
    for metric in [
        "score",
        "synthetic_data_median",
        "random_data_median",
        "synthetic_to_random_dcr_ratio",
    ]:
        values = sanity[metric].to_numpy(dtype=float)
        print(
            f"{metric}: mean={values.mean():.8f}, "
            f"std={values.std(ddof=1):.8f}, "
            f"min={values.min():.8f}, max={values.max():.8f}"
        )

    summary = make_summary(
        official=official,
        sanity=sanity,
        num_rows_subsample=args.num_rows_subsample,
        num_iterations=args.num_iterations,
    )
    summary.to_csv(args.output_dir / "dcr_baseline_summary.csv", index=False)

    breakdown = {
        "metric": "DCRBaselineProtection",
        "api": "sdmetrics.single_table.DCRBaselineProtection.compute_breakdown",
        "table_name": TABLE_NAME,
        "num_rows_subsample": args.num_rows_subsample,
        "num_iterations": args.num_iterations,
        "seed": args.seed,
        "official_average_result": official,
        "single_iteration_sanity_summary": {
            metric: {
                "mean": float(sanity[metric].mean()),
                "std": float(sanity[metric].std(ddof=1)),
                "min": float(sanity[metric].min()),
                "max": float(sanity[metric].max()),
            }
            for metric in [
                "score",
                "synthetic_data_median",
                "random_data_median",
                "synthetic_to_random_dcr_ratio",
            ]
        },
        "ratio_note": (
            "The official score is the average of per-iteration min(raw_ratio, 1). "
            "The reported synthetic_to_random_dcr_ratio is the uncapped ratio of "
            "the official average medians, so it can differ from the official score."
        ),
        "iteration_note": (
            "The official multi-iteration API returns averages only. The iteration CSV "
            "contains a separate 20-call stability diagnostic, not values extracted from "
            "inside one official multi-iteration call."
        ),
    }
    (args.output_dir / "dcr_baseline_breakdown.json").write_text(
        json.dumps(breakdown, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    metadata_output = {
        "real_path": str(args.real_path),
        "synthetic_path": str(args.synthetic_path),
        "privacy_holdout_used": False,
        "external_real_test_used": False,
        "real_rows": len(real),
        "synthetic_rows": len(synthetic),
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
        "single_iteration_sanity_warnings": sorted(set(sanity_warnings)),
        "interpretation": {
            "higher_score": "synthetic is less close to real than the random baseline, according to SDMetrics",
            "lower_score": "synthetic is closer to real than the random baseline",
            "not_formal_dp": True,
            "tradeoff_only": True,
        },
        "previous_overfitting_result": {
            "metric": "DCROverfittingProtection",
            "score": 0.9062,
            "closer_to_training": 0.5469,
            "closer_to_holdout": 0.4531,
            "meaning": "training-vs-holdout proximity / memorization-oriented indicator",
        },
        "not_run": [
            "Privacy Holdout",
            "External Real Test",
            "Singling-Out",
            "Linkability",
            "Inference",
            "Anonymeter",
            "additional TSTR",
            "additional TabDiff training",
            "additional synthetic generation",
            "hyperparameter tuning",
        ],
    }
    (args.output_dir / "run_metadata.json").write_text(
        json.dumps(metadata_output, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("=== Saved files ===")
    for path in sorted(args.output_dir.iterdir()):
        print(path)


if __name__ == "__main__":
    main()
