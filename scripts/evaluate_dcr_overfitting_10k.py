#!/usr/bin/env python3
"""Evaluate SDMetrics DCROverfittingProtection for credit_fraud_10k.

The primary result uses the official SDMetrics compute_breakdown API with
num_rows_subsample=1000 and num_iterations=20.  The API returns only averages
for a multi-iteration call, so an explicitly separate stability diagnostic
also invokes the same official API 20 times with num_iterations=1 and fixed
seeds.  No SDMetrics source code is modified.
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
from sdmetrics.single_table import DCROverfittingProtection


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
        "--real-training-path",
        type=Path,
        default=Path("TabDiff/data/credit_fraud_10k/train.csv"),
    )
    parser.add_argument(
        "--synthetic-path",
        type=Path,
        default=Path("data/synthetic/credit_fraud_10k/tabdiff_final_8000.csv"),
    )
    parser.add_argument(
        "--privacy-holdout-path",
        type=Path,
        default=Path("data/processed/credit_card_fraud_10k/privacy_holdout.csv"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/privacy/credit_fraud_10k/dcr_overfitting"),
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


def validate_logical_schema(frames: dict[str, pd.DataFrame]) -> dict[str, Any]:
    first_columns = list(next(iter(frames.values())).columns)
    column_schema_match = all(list(frame.columns) == first_columns for frame in frames.values())

    dtype_by_dataset = {
        name: {column: str(frame[column].dtype) for column in ALL_COLUMNS}
        for name, frame in frames.items()
    }
    exact_dtype_match = all(
        dtype_by_dataset[name] == dtype_by_dataset[next(iter(frames))]
        for name in frames
    )

    logical_type_compatible = True
    for frame in frames.values():
        for column in NUMERICAL_COLUMNS:
            logical_type_compatible &= pd.api.types.is_numeric_dtype(frame[column])
        # Categorical fields are intentionally passed to SDMetrics according
        # to metadata, even where pandas stores binary categories as int64.
        for column in CATEGORICAL_COLUMNS:
            logical_type_compatible &= column in frame.columns

    result = {
        "column_order_match": column_schema_match,
        "exact_pandas_dtype_match": exact_dtype_match,
        "logical_metadata_type_match": bool(logical_type_compatible),
        "dtype_by_dataset": dtype_by_dataset,
        "note": (
            "Physical pandas dtypes differ for some integer-valued numerical columns "
            "in the holdout, but all numerical fields are numeric and the SDMetrics "
            "metadata assigns the same logical types across datasets."
        ),
    }
    if not column_schema_match or not logical_type_compatible:
        raise ValueError(f"Logical schema validation failed: {result}")
    print("[Schema validation]", json.dumps(result, ensure_ascii=False, indent=2))
    return result


def set_seed(seed: int) -> None:
    # The official SDMetrics implementation calls pandas.DataFrame.sample
    # without a random_state argument. These seeds control the global RNGs
    # without modifying the package implementation.
    random.seed(seed)
    np.random.seed(seed)


def compute_official_breakdown(
    real_training: pd.DataFrame,
    synthetic: pd.DataFrame,
    privacy_holdout: pd.DataFrame,
    metadata: dict[str, Any],
    num_rows_subsample: int,
    num_iterations: int,
    seed: int,
) -> tuple[dict[str, Any], list[str]]:
    set_seed(seed)
    captured_warnings: list[str] = []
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
        captured_warnings = [str(item.message) for item in caught]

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
    return normalized, captured_warnings


def run_single_iteration_sanity(
    real_training: pd.DataFrame,
    synthetic: pd.DataFrame,
    privacy_holdout: pd.DataFrame,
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
            real_training=real_training,
            synthetic=synthetic,
            privacy_holdout=privacy_holdout,
            metadata=metadata,
            num_rows_subsample=num_rows_subsample,
            num_iterations=1,
            seed=iteration_seed,
        )
        warnings_seen.extend(iteration_warnings)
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
    return pd.DataFrame(rows), sorted(set(warnings_seen))


def make_summary_rows(
    official_result: dict[str, Any],
    sanity: pd.DataFrame,
    num_rows_subsample: int,
    num_iterations: int,
) -> pd.DataFrame:
    official_percentages = official_result["synthetic_data_percentages"]
    rows = [
        {
            "result_type": "official_compute_breakdown_average",
            "metric": "score",
            "value": official_result["score"],
            "percentage": official_result["score"] * 100.0,
            "num_rows_subsample": num_rows_subsample,
            "num_iterations": num_iterations,
            "note": "Primary result from official SDMetrics API",
        },
        {
            "result_type": "official_compute_breakdown_average",
            "metric": "closer_to_training",
            "value": official_percentages["closer_to_training"],
            "percentage": official_percentages["closer_to_training"] * 100.0,
            "num_rows_subsample": num_rows_subsample,
            "num_iterations": num_iterations,
            "note": "Synthetic rows whose DCR is closer to real training than holdout",
        },
        {
            "result_type": "official_compute_breakdown_average",
            "metric": "closer_to_holdout",
            "value": official_percentages["closer_to_holdout"],
            "percentage": official_percentages["closer_to_holdout"] * 100.0,
            "num_rows_subsample": num_rows_subsample,
            "num_iterations": num_iterations,
            "note": "Synthetic rows whose DCR is closer to holdout than training",
        },
    ]
    for metric in ["score", "closer_to_training", "closer_to_holdout"]:
        values = sanity[metric].to_numpy(dtype=float)
        rows.extend(
            [
                {
                    "result_type": "single_iteration_sanity",
                    "metric": f"{metric}_mean",
                    "value": float(values.mean()),
                    "percentage": float(values.mean() * 100.0),
                    "num_rows_subsample": num_rows_subsample,
                    "num_iterations": num_iterations,
                    "note": "Mean across 20 separate official API calls with num_iterations=1",
                },
                {
                    "result_type": "single_iteration_sanity",
                    "metric": f"{metric}_std",
                    "value": float(values.std(ddof=1)),
                    "percentage": float(values.std(ddof=1) * 100.0),
                    "num_rows_subsample": num_rows_subsample,
                    "num_iterations": num_iterations,
                    "note": "Sample standard deviation across single-iteration calls",
                },
                {
                    "result_type": "single_iteration_sanity",
                    "metric": f"{metric}_min",
                    "value": float(values.min()),
                    "percentage": float(values.min() * 100.0),
                    "num_rows_subsample": num_rows_subsample,
                    "num_iterations": num_iterations,
                    "note": "Minimum across single-iteration calls",
                },
                {
                    "result_type": "single_iteration_sanity",
                    "metric": f"{metric}_max",
                    "value": float(values.max()),
                    "percentage": float(values.max() * 100.0),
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

    print("=== SDMetrics DCR Overfitting Protection API ===")
    print(f"sdmetrics_version: {sdmetrics.__version__}")
    print(
        "compute_breakdown_signature: "
        f"{inspect.signature(DCROverfittingProtection.compute_breakdown)}"
    )
    print("iteration_values_returned_by_official_multi_iteration_call: False")
    print()

    real_training = load_and_validate(args.real_training_path, "Real Training")
    synthetic = load_and_validate(args.synthetic_path, "Synthetic")
    privacy_holdout = load_and_validate(args.privacy_holdout_path, "Privacy Holdout")
    frames = {
        "real_training": real_training,
        "synthetic": synthetic,
        "privacy_holdout": privacy_holdout,
    }
    schema_validation = validate_logical_schema(frames)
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
    official_result, official_warnings = compute_official_breakdown(
        real_training=real_training,
        synthetic=synthetic,
        privacy_holdout=privacy_holdout,
        metadata=metadata,
        num_rows_subsample=args.num_rows_subsample,
        num_iterations=args.num_iterations,
        seed=args.seed,
    )
    print(json.dumps(official_result, ensure_ascii=False, indent=2))
    if official_warnings:
        print("Official API warnings:")
        for warning in sorted(set(official_warnings)):
            print(f"- {warning}")

    print("=== Separate single-iteration stability sanity check ===")
    sanity, sanity_warnings = run_single_iteration_sanity(
        real_training=real_training,
        synthetic=synthetic,
        privacy_holdout=privacy_holdout,
        metadata=metadata,
        num_rows_subsample=args.num_rows_subsample,
        seed=args.seed,
        num_iterations=args.num_iterations,
    )
    sanity.to_csv(args.output_dir / "dcr_iteration_sanity.csv", index=False)
    print(sanity.to_string(index=False, float_format=lambda value: f"{value:.6f}"))
    for metric in ["score", "closer_to_training", "closer_to_holdout"]:
        values = sanity[metric].to_numpy(dtype=float)
        print(
            f"{metric}: mean={values.mean():.6f}, "
            f"std={values.std(ddof=1):.6f}, "
            f"min={values.min():.6f}, max={values.max():.6f}"
        )

    summary = make_summary_rows(
        official_result=official_result,
        sanity=sanity,
        num_rows_subsample=args.num_rows_subsample,
        num_iterations=args.num_iterations,
    )
    summary.to_csv(args.output_dir / "dcr_overfitting_summary.csv", index=False)

    breakdown = {
        "metric": "DCROverfittingProtection",
        "api": "sdmetrics.single_table.DCROverfittingProtection.compute_breakdown",
        "table_name": TABLE_NAME,
        "num_rows_subsample": args.num_rows_subsample,
        "num_iterations": args.num_iterations,
        "seed": args.seed,
        "official_average_result": official_result,
        "single_iteration_sanity_summary": {
            metric: {
                "mean": float(sanity[metric].mean()),
                "std": float(sanity[metric].std(ddof=1)),
                "min": float(sanity[metric].min()),
                "max": float(sanity[metric].max()),
            }
            for metric in ["score", "closer_to_training", "closer_to_holdout"]
        },
        "note": (
            "The official multi-iteration API returns averages only. The iteration CSV "
            "contains a separate 20-call stability diagnostic, not values extracted from "
            "inside a single official multi-iteration call."
        ),
    }
    (args.output_dir / "dcr_breakdown.json").write_text(
        json.dumps(breakdown, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    metadata_output = {
        "real_training_path": str(args.real_training_path),
        "synthetic_path": str(args.synthetic_path),
        "privacy_holdout_path": str(args.privacy_holdout_path),
        "external_real_test_used": False,
        "privacy_holdout_used_for": "privacy evaluation only; no model selection or tuning",
        "real_training_rows": len(real_training),
        "synthetic_rows": len(synthetic),
        "privacy_holdout_rows": len(privacy_holdout),
        "schema_validation": schema_validation,
        "metadata": metadata,
        "sdmetrics_version": sdmetrics.__version__,
        "compute_breakdown_signature": str(
            inspect.signature(DCROverfittingProtection.compute_breakdown)
        ),
        "num_rows_subsample": args.num_rows_subsample,
        "num_iterations": args.num_iterations,
        "seed": args.seed,
        "official_api_returns_iteration_values": False,
        "official_api_warnings": sorted(set(official_warnings)),
        "single_iteration_sanity_warnings": sorted(set(sanity_warnings)),
        "interpretation": {
            "higher_score": "lower overfitting risk according to SDMetrics DCR Overfitting Protection",
            "lower_score": "synthetic data is more biased toward training proximity than holdout proximity",
            "not_formal_dp": True,
            "distance_based_indicator_only": True,
        },
        "not_run": [
            "DCRBaselineProtection",
            "Singling-Out",
            "Linkability",
            "Inference",
            "Anonymeter",
            "Membership Inference Attack",
            "External Real Test",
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
