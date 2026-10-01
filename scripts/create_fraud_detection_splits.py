#!/usr/bin/env python3
"""Create and validate the processed datasets for the second fraud experiment.

This script does only deterministic feature engineering and data splitting:

* fraudTrain.csv -> real_train.csv (90%) and privacy_holdout.csv (10%), using
  a stratified split with random_state=42.
* fraudTest.csv -> real_test.csv in full; it is not split or used to fit the
  training split.

Raw CSV files are read-only inputs.  No model, TabDiff preprocessing, synthetic
data generation, or evaluation is performed here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit


DEFAULT_TRAIN_PATH = Path("data/kaggle/extracted/fraud-detection/fraudTrain.csv")
DEFAULT_TEST_PATH = Path("data/kaggle/extracted/fraud-detection/fraudTest.csv")
DEFAULT_DATA_OUTPUT_DIR = Path("data/processed/fraud_detection")
DEFAULT_AUDIT_OUTPUT_DIR = Path("results/preparation/fraud_detection/split")
DEFAULT_CHUNK_SIZE = 100_000

INDEX_COLUMN = "Unnamed: 0"
TARGET_COLUMN = "is_fraud"

RAW_COLUMNS = [
    INDEX_COLUMN,
    "trans_date_trans_time",
    "cc_num",
    "merchant",
    "category",
    "amt",
    "first",
    "last",
    "gender",
    "street",
    "city",
    "state",
    "zip",
    "lat",
    "long",
    "city_pop",
    "job",
    "dob",
    "trans_num",
    "unix_time",
    "merch_lat",
    "merch_long",
    TARGET_COLUMN,
]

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
]

FINAL_COLUMNS = NUMERICAL_COLUMNS + CATEGORICAL_COLUMNS + [TARGET_COLUMN]

EXCLUDED_COLUMNS = [
    INDEX_COLUMN,
    "cc_num",
    "first",
    "last",
    "street",
    "trans_num",
    "unix_time",
    "trans_date_trans_time",
    "dob",
    "zip",
]

PROCESSING_COLUMNS = [
    "trans_date_trans_time",
    "merchant",
    "category",
    "amt",
    "gender",
    "city",
    "state",
    "lat",
    "long",
    "city_pop",
    "job",
    "dob",
    "merch_lat",
    "merch_long",
    TARGET_COLUMN,
]

OUTPUT_FILES = {
    "real_train": "real_train.csv",
    "privacy_holdout": "privacy_holdout.csv",
    "real_test": "real_test.csv",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-path", type=Path, default=DEFAULT_TRAIN_PATH)
    parser.add_argument("--test-path", type=Path, default=DEFAULT_TEST_PATH)
    parser.add_argument("--data-output-dir", type=Path, default=DEFAULT_DATA_OUTPUT_DIR)
    parser.add_argument("--audit-output-dir", type=Path, default=DEFAULT_AUDIT_OUTPUT_DIR)
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--test-size", type=float, default=0.10)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite only the three explicitly generated CSV files and audit files.",
    )
    return parser.parse_args()


def sha256_file(path: Path, block_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(block_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def ensure_expected_header(path: Path) -> list[str]:
    header = list(pd.read_csv(path, nrows=0).columns)
    if header != RAW_COLUMNS:
        raise ValueError(
            f"{path} has an unexpected raw schema.\n"
            f"Expected: {RAW_COLUMNS}\n"
            f"Observed: {header}"
        )
    return header


def compute_age(transaction_time: pd.Series, dob: pd.Series) -> pd.Series:
    before_birthday = (
        (transaction_time.dt.month < dob.dt.month)
        | (
            (transaction_time.dt.month == dob.dt.month)
            & (transaction_time.dt.day < dob.dt.day)
        )
    )
    return (
        transaction_time.dt.year
        - dob.dt.year
        - before_birthday.astype(np.int64)
    ).astype(np.int64)


def transform_chunk(chunk: pd.DataFrame, source_name: str) -> pd.DataFrame:
    missing = chunk[PROCESSING_COLUMNS].isna().sum()
    missing = {name: int(value) for name, value in missing.items() if value}
    if missing:
        raise ValueError(f"{source_name} has missing source values: {missing}")

    transaction_time = pd.to_datetime(
        chunk["trans_date_trans_time"],
        format="%Y-%m-%d %H:%M:%S",
        errors="raise",
    )
    dob = pd.to_datetime(chunk["dob"], format="%Y-%m-%d", errors="raise")
    age = compute_age(transaction_time, dob)
    if (age < 0).any():
        raise ValueError(f"{source_name} produced negative age values")

    target = pd.to_numeric(chunk[TARGET_COLUMN], errors="raise")
    if not target.isin([0, 1]).all():
        raise ValueError(f"{source_name}.{TARGET_COLUMN} contains values other than 0/1")

    transformed = pd.DataFrame(
        {
            "amt": pd.to_numeric(chunk["amt"], errors="raise"),
            "lat": pd.to_numeric(chunk["lat"], errors="raise"),
            "long": pd.to_numeric(chunk["long"], errors="raise"),
            "city_pop": pd.to_numeric(chunk["city_pop"], errors="raise"),
            "merch_lat": pd.to_numeric(chunk["merch_lat"], errors="raise"),
            "merch_long": pd.to_numeric(chunk["merch_long"], errors="raise"),
            "age": age,
            "transaction_hour": transaction_time.dt.hour.astype(np.int64),
            # Monday=0, Tuesday=1, ..., Sunday=6 (pandas convention).
            "transaction_weekday": transaction_time.dt.weekday.astype(np.int64),
            "transaction_month": transaction_time.dt.month.astype(np.int64),
            "merchant": chunk["merchant"].astype(str),
            "category": chunk["category"].astype(str),
            "gender": chunk["gender"].astype(str),
            "city": chunk["city"].astype(str),
            "state": chunk["state"].astype(str),
            "job": chunk["job"].astype(str),
            TARGET_COLUMN: target.astype(np.int8),
        }
    )
    transformed = transformed[FINAL_COLUMNS]
    if transformed.isna().any().any():
        raise ValueError(f"{source_name} produced missing values after transformation")
    return transformed


def read_training_labels(
    train_path: Path,
    chunk_size: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    labels: list[np.ndarray] = []
    row_offset = 0
    index_mismatch_count = 0
    class_counts: Counter[str] = Counter()
    for chunk in pd.read_csv(
        train_path,
        usecols=[INDEX_COLUMN, TARGET_COLUMN],
        chunksize=chunk_size,
    ):
        n_rows = len(chunk)
        raw_index = pd.to_numeric(chunk[INDEX_COLUMN], errors="coerce").to_numpy()
        expected_index = np.arange(row_offset, row_offset + n_rows)
        index_mismatch_count += int(np.count_nonzero(raw_index != expected_index))
        target = pd.to_numeric(chunk[TARGET_COLUMN], errors="coerce")
        if target.isna().any() or not target.isin([0, 1]).all():
            raise ValueError("fraudTrain.csv is_fraud must contain only 0/1")
        target_array = target.to_numpy(dtype=np.int8)
        labels.append(target_array)
        class_counts.update(str(int(value)) for value in target_array.tolist())
        row_offset += n_rows

    if not labels:
        raise ValueError(f"No rows found in {train_path}")
    label_array = np.concatenate(labels)
    return label_array, {
        "rows": int(label_array.size),
        "class_counts": dict(class_counts),
        "raw_index_mismatch_count": index_mismatch_count,
    }


def build_holdout_mask(
    labels: np.ndarray,
    random_state: int,
    test_size: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    splitter = StratifiedShuffleSplit(
        n_splits=1,
        test_size=test_size,
        random_state=random_state,
    )
    dummy_x = np.zeros((labels.size, 1), dtype=np.uint8)
    train_indices, holdout_indices = next(splitter.split(dummy_x, labels))
    holdout_mask = np.zeros(labels.size, dtype=bool)
    holdout_mask[holdout_indices] = True
    return holdout_mask, {
        "train_rows": int(train_indices.size),
        "holdout_rows": int(holdout_indices.size),
        "train_class_counts": {
            str(int(key)): int(value)
            for key, value in zip(*np.unique(labels[train_indices], return_counts=True))
        },
        "holdout_class_counts": {
            str(int(key)): int(value)
            for key, value in zip(*np.unique(labels[holdout_indices], return_counts=True))
        },
    }


def write_frame(frame: pd.DataFrame, path: Path, first_write: bool) -> None:
    frame.to_csv(
        path,
        mode="w" if first_write else "a",
        header=first_write,
        index=False,
    )


def remove_existing_outputs(
    data_output_dir: Path,
    audit_output_dir: Path,
) -> None:
    for filename in OUTPUT_FILES.values():
        path = data_output_dir / filename
        if path.exists():
            path.unlink()
    for filename in [
        "split_summary.csv",
        "processed_schema.csv",
        "categorical_cardinality.csv",
        "unseen_categories.csv",
        "numeric_ranges.csv",
        "split_validation.json",
        "run_metadata.json",
    ]:
        path = audit_output_dir / filename
        if path.exists():
            path.unlink()


class ProcessedProfile:
    def __init__(self, name: str, path: Path, chunk_size: int) -> None:
        self.name = name
        self.path = path
        self.chunk_size = chunk_size
        self.rows = 0
        self.columns: list[str] = []
        self.dtypes: dict[str, str] = {}
        self.missing: Counter[str] = Counter()
        self.nan_counts: Counter[str] = Counter()
        self.inf_counts: Counter[str] = Counter()
        self.fraud_counts: Counter[str] = Counter()
        self.category_sets: dict[str, set[str]] = {
            column: set() for column in CATEGORICAL_COLUMNS
        }
        self.numeric_min: dict[str, float] = {
            column: math.inf for column in NUMERICAL_COLUMNS
        }
        self.numeric_max: dict[str, float] = {
            column: -math.inf for column in NUMERICAL_COLUMNS
        }
        self.seen_hashes: set[int] = set()
        self.duplicate_rows = 0

    def update(self, chunk: pd.DataFrame) -> None:
        if not self.columns:
            self.columns = list(chunk.columns)
            self.dtypes = {column: str(dtype) for column, dtype in chunk.dtypes.items()}
        elif self.columns != list(chunk.columns):
            raise ValueError(f"{self.name} column order changes between chunks")

        if self.columns != FINAL_COLUMNS:
            raise ValueError(
                f"{self.name} has wrong columns. Expected {FINAL_COLUMNS}, got {self.columns}"
            )

        self.rows += len(chunk)
        missing = chunk.isna().sum()
        for column, value in missing.items():
            self.missing[column] += int(value)

        for column in NUMERICAL_COLUMNS:
            numeric = pd.to_numeric(chunk[column], errors="coerce")
            self.nan_counts[column] += int(numeric.isna().sum())
            values = numeric.to_numpy(dtype=float)
            finite = np.isfinite(values)
            self.inf_counts[column] += int((~finite & ~np.isnan(values)).sum())
            if finite.any():
                self.numeric_min[column] = min(self.numeric_min[column], float(values[finite].min()))
                self.numeric_max[column] = max(self.numeric_max[column], float(values[finite].max()))

        target = pd.to_numeric(chunk[TARGET_COLUMN], errors="coerce")
        if target.isna().any() or not target.isin([0, 1]).all():
            raise ValueError(f"{self.name}.{TARGET_COLUMN} is not binary 0/1")
        self.fraud_counts.update(str(int(value)) for value in target.tolist())

        for column in CATEGORICAL_COLUMNS:
            self.category_sets[column].update(str(value) for value in chunk[column].dropna().tolist())

        hashes = pd.util.hash_pandas_object(chunk, index=False).to_numpy(dtype=np.uint64)
        for value in hashes.tolist():
            integer = int(value)
            if integer in self.seen_hashes:
                self.duplicate_rows += 1
            else:
                self.seen_hashes.add(integer)

    def finish(self) -> dict[str, Any]:
        if self.rows == 0:
            raise ValueError(f"{self.name} is empty")
        if set(self.fraud_counts) != {"0", "1"}:
            raise ValueError(f"{self.name} fraud counts are {dict(self.fraud_counts)}")
        return {
            "name": self.name,
            "path": str(self.path),
            "rows": self.rows,
            "columns": self.columns,
            "dtypes": self.dtypes,
            "missing": dict(self.missing),
            "nan_counts": dict(self.nan_counts),
            "inf_counts": dict(self.inf_counts),
            "fraud_counts": dict(self.fraud_counts),
            "fraud_ratio": self.fraud_counts["1"] / self.rows,
            "category_sets": {
                column: sorted(values) for column, values in self.category_sets.items()
            },
            "category_cardinality": {
                column: len(values) for column, values in self.category_sets.items()
            },
            "numeric_min": self.numeric_min,
            "numeric_max": self.numeric_max,
            "duplicate_rows_hash_based": self.duplicate_rows,
        }


def profile_processed_file(path: Path, name: str, chunk_size: int) -> dict[str, Any]:
    profile = ProcessedProfile(name=name, path=path, chunk_size=chunk_size)
    for chunk in pd.read_csv(path, chunksize=chunk_size):
        profile.update(chunk)
    return profile.finish()


def as_jsonable(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (Path,)):
        return str(value)
    if isinstance(value, dict):
        return {str(key): as_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [as_jsonable(item) for item in value]
    return value


def write_audit_files(
    audit_dir: Path,
    profiles: dict[str, dict[str, Any]],
    split_info: dict[str, Any],
    metadata: dict[str, Any],
) -> None:
    split_rows = []
    schema_rows = []
    cardinality_rows = []
    numeric_range_rows = []
    for name, profile in profiles.items():
        fraud_counts = profile["fraud_counts"]
        split_rows.append(
            {
                "dataset": name,
                "path": profile["path"],
                "rows": profile["rows"],
                "normal_count": int(fraud_counts.get("0", 0)),
                "fraud_count": int(fraud_counts.get("1", 0)),
                "fraud_ratio": profile["fraud_ratio"],
                "duplicate_rows_hash_based": profile["duplicate_rows_hash_based"],
            }
        )
        for position, column in enumerate(FINAL_COLUMNS):
            semantic_type = (
                "numerical"
                if column in NUMERICAL_COLUMNS
                else "categorical"
                if column in CATEGORICAL_COLUMNS
                else "target"
            )
            schema_rows.append(
                {
                    "dataset": name,
                    "column_index": position,
                    "column": column,
                    "semantic_type": semantic_type,
                    "dtype": profile["dtypes"].get(column),
                    "missing_count": profile["missing"].get(column, 0),
                }
            )
        for column in CATEGORICAL_COLUMNS:
            cardinality_rows.append(
                {
                    "dataset": name,
                    "column": column,
                    "unique_count": profile["category_cardinality"][column],
                }
            )
        for column in NUMERICAL_COLUMNS:
            numeric_range_rows.append(
                {
                    "dataset": name,
                    "column": column,
                    "min": profile["numeric_min"][column],
                    "max": profile["numeric_max"][column],
                    "nan_count": profile["nan_counts"][column],
                    "inf_count": profile["inf_counts"][column],
                }
            )

    train_categories = profiles["real_train"]["category_sets"]
    unseen_rows = []
    for dataset_name in ["privacy_holdout", "real_test"]:
        for column in CATEGORICAL_COLUMNS:
            unseen = sorted(
                set(profiles[dataset_name]["category_sets"][column])
                - set(train_categories[column])
            )
            unseen_rows.append(
                {
                    "reference_dataset": "real_train",
                    "dataset": dataset_name,
                    "column": column,
                    "real_train_unique_count": len(train_categories[column]),
                    "dataset_unique_count": profiles[dataset_name]["category_cardinality"][column],
                    "unseen_count": len(unseen),
                    "unseen_categories": json.dumps(unseen, ensure_ascii=False),
                }
            )

    pd.DataFrame(split_rows).to_csv(audit_dir / "split_summary.csv", index=False)
    pd.DataFrame(schema_rows).to_csv(audit_dir / "processed_schema.csv", index=False)
    pd.DataFrame(cardinality_rows).to_csv(audit_dir / "categorical_cardinality.csv", index=False)
    pd.DataFrame(unseen_rows).to_csv(audit_dir / "unseen_categories.csv", index=False)
    pd.DataFrame(numeric_range_rows).to_csv(audit_dir / "numeric_ranges.csv", index=False)

    all_columns_match = all(profile["columns"] == FINAL_COLUMNS for profile in profiles.values())
    all_dtypes_match = len({tuple(profile["dtypes"].items()) for profile in profiles.values()}) == 1
    missing_total = {
        name: int(sum(profile["missing"].values())) for name, profile in profiles.items()
    }
    nan_total = {
        name: int(sum(profile["nan_counts"].values())) for name, profile in profiles.items()
    }
    inf_total = {
        name: int(sum(profile["inf_counts"].values())) for name, profile in profiles.items()
    }
    duplicate_total = {
        name: int(profile["duplicate_rows_hash_based"]) for name, profile in profiles.items()
    }
    validation = {
        "schema_consistency": {
            "all_columns_match": all_columns_match,
            "all_dtypes_match": all_dtypes_match,
            "expected_column_order": FINAL_COLUMNS,
            "observed_columns": {name: profile["columns"] for name, profile in profiles.items()},
        },
        "missing_total_by_dataset": missing_total,
        "nan_total_by_dataset": nan_total,
        "inf_total_by_dataset": inf_total,
        "duplicate_rows_hash_based_by_dataset": duplicate_total,
        "split": split_info,
    }
    (audit_dir / "split_validation.json").write_text(
        json.dumps(as_jsonable(validation), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (audit_dir / "run_metadata.json").write_text(
        json.dumps(as_jsonable(metadata), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    args = parse_args()
    if args.chunk_size <= 0:
        raise ValueError("--chunk-size must be positive")
    if not 0 < args.test_size < 1:
        raise ValueError("--test-size must be between 0 and 1")
    if not args.train_path.exists() or not args.test_path.exists():
        raise FileNotFoundError("Both raw fraudTrain.csv and fraudTest.csv must exist")

    ensure_expected_header(args.train_path)
    ensure_expected_header(args.test_path)
    args.data_output_dir.mkdir(parents=True, exist_ok=True)
    args.audit_output_dir.mkdir(parents=True, exist_ok=True)

    generated_paths = {
        name: args.data_output_dir / filename for name, filename in OUTPUT_FILES.items()
    }
    existing_generated = [path for path in generated_paths.values() if path.exists()]
    if existing_generated and not args.overwrite:
        raise FileExistsError(
            "Generated output already exists. Use --overwrite only if replacement is intended: "
            + ", ".join(str(path) for path in existing_generated)
        )
    if args.overwrite:
        remove_existing_outputs(args.data_output_dir, args.audit_output_dir)

    labels, source_train_info = read_training_labels(args.train_path, args.chunk_size)
    holdout_mask, split_info = build_holdout_mask(
        labels=labels,
        random_state=args.random_state,
        test_size=args.test_size,
    )

    train_first_write = True
    holdout_first_write = True
    row_offset = 0
    for chunk in pd.read_csv(
        args.train_path,
        usecols=PROCESSING_COLUMNS,
        chunksize=args.chunk_size,
    ):
        transformed = transform_chunk(chunk, "fraudTrain.csv")
        n_rows = len(transformed)
        chunk_holdout_mask = holdout_mask[row_offset : row_offset + n_rows]
        if len(chunk_holdout_mask) != n_rows:
            raise ValueError("Training row offset does not match the stratification mask")
        write_frame(
            transformed.loc[~chunk_holdout_mask],
            generated_paths["real_train"],
            first_write=train_first_write,
        )
        write_frame(
            transformed.loc[chunk_holdout_mask],
            generated_paths["privacy_holdout"],
            first_write=holdout_first_write,
        )
        train_first_write = False
        holdout_first_write = False
        row_offset += n_rows
    if row_offset != labels.size:
        raise ValueError("Processed training row count differs from label row count")

    test_first_write = True
    for chunk in pd.read_csv(
        args.test_path,
        usecols=PROCESSING_COLUMNS,
        chunksize=args.chunk_size,
    ):
        transformed = transform_chunk(chunk, "fraudTest.csv")
        write_frame(transformed, generated_paths["real_test"], first_write=test_first_write)
        test_first_write = False

    profiles = {
        name: profile_processed_file(path, name, args.chunk_size)
        for name, path in generated_paths.items()
    }
    if profiles["real_train"]["rows"] != split_info["train_rows"]:
        raise ValueError("real_train row count does not match the stratified split")
    if profiles["privacy_holdout"]["rows"] != split_info["holdout_rows"]:
        raise ValueError("privacy_holdout row count does not match the stratified split")

    source_sha256 = {
        "fraudTrain.csv": sha256_file(args.train_path),
        "fraudTest.csv": sha256_file(args.test_path),
    }
    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "script": str(Path(__file__).resolve()),
        "command": " ".join(sys.argv),
        "python_version": sys.version,
        "platform": platform.platform(),
        "source_file_paths": {
            "fraudTrain": str(args.train_path),
            "fraudTest": str(args.test_path),
        },
        "source_sha256": source_sha256,
        "source_row_counts": {
            "fraudTrain": source_train_info["rows"],
            "fraudTest": profiles["real_test"]["rows"],
        },
        "source_train_raw_index_mismatch_count": source_train_info["raw_index_mismatch_count"],
        "random_state": args.random_state,
        "test_size": args.test_size,
        "stratify_column": TARGET_COLUMN,
        "split_method": "sklearn.model_selection.StratifiedShuffleSplit(n_splits=1)",
        "datetime_parsing_rule": {
            "transaction_time": "%Y-%m-%d %H:%M:%S",
            "dob": "%Y-%m-%d",
        },
        "weekday_encoding_convention": "pandas datetime weekday: Monday=0, Sunday=6",
        "age_calculation_rule": "transaction year - birth year, subtract 1 when birthday has not occurred on transaction date",
        "excluded_columns": EXCLUDED_COLUMNS,
        "final_column_order": FINAL_COLUMNS,
        "numerical_columns": NUMERICAL_COLUMNS,
        "categorical_columns": CATEGORICAL_COLUMNS,
        "target_column": TARGET_COLUMN,
        "output_file_paths": {name: str(path) for name, path in generated_paths.items()},
        "audit_output_dir": str(args.audit_output_dir),
        "privacy_boundary": {
            "real_train": "Used for future model training only; this file contains 90% of fraudTrain.csv.",
            "privacy_holdout": "Held out from model training and reserved for future privacy evaluation controls.",
            "real_test": "Full fraudTest.csv; reserved for final external utility evaluation only.",
        },
        "not_performed": [
            "XGBoost training",
            "TRTR/TSTR",
            "TabDiff process_dataset.py",
            "TabDiff training or synthetic generation",
            "Fidelity, SDMetrics, C2ST, DCR, Anonymeter",
            "oversampling, SMOTE, class weighting, hyperparameter tuning",
        ],
    }
    write_audit_files(args.audit_output_dir, profiles, split_info, metadata)

    validation = json.loads((args.audit_output_dir / "split_validation.json").read_text(encoding="utf-8"))
    print("Final Schema")
    print(f"  Numerical: {NUMERICAL_COLUMNS}")
    print(f"  Categorical: {CATEGORICAL_COLUMNS}")
    print(f"  Target: {TARGET_COLUMN}")
    print(f"  Excluded: {EXCLUDED_COLUMNS}")
    print("\nProcessed splits")
    for name, profile in profiles.items():
        print(
            f"  {name}: rows={profile['rows']}, normal={profile['fraud_counts']['0']}, "
            f"fraud={profile['fraud_counts']['1']}, "
            f"fraud_ratio={profile['fraud_ratio']:.9f}, "
            f"duplicates={profile['duplicate_rows_hash_based']}"
        )
    print("\nCategorical cardinality")
    for column in CATEGORICAL_COLUMNS:
        print(
            f"  {column}: "
            + ", ".join(
                f"{name}={profiles[name]['category_cardinality'][column]}"
                for name in profiles
            )
        )
    print("\nUnseen categories vs real_train")
    for name in ["privacy_holdout", "real_test"]:
        unseen_summary = {
            column: len(
                set(profiles[name]["category_sets"][column])
                - set(profiles["real_train"]["category_sets"][column])
            )
            for column in CATEGORICAL_COLUMNS
        }
        print(f"  {name}: {unseen_summary}")
    print("\nValidation")
    print(f"  Schema columns consistent: {validation['schema_consistency']['all_columns_match']}")
    print(f"  Dtypes consistent: {validation['schema_consistency']['all_dtypes_match']}")
    print(f"  Missing totals: {validation['missing_total_by_dataset']}")
    print(f"  NaN totals: {validation['nan_total_by_dataset']}")
    print(f"  Inf totals: {validation['inf_total_by_dataset']}")
    print(f"  Duplicate totals (hash-based): {validation['duplicate_rows_hash_based_by_dataset']}")
    print("\nCreated files")
    for path in generated_paths.values():
        print(f"  {path}")
    for filename in [
        "split_summary.csv",
        "processed_schema.csv",
        "categorical_cardinality.csv",
        "unseen_categories.csv",
        "numeric_ranges.csv",
        "split_validation.json",
        "run_metadata.json",
    ]:
        print(f"  {args.audit_output_dir / filename}")


if __name__ == "__main__":
    main()
