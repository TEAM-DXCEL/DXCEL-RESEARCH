#!/usr/bin/env python3
"""Audit official TabDiff preprocessing output for fraud_detection.

This script does not run or modify TabDiff source.  It reads the processed
Real Train, the copied TabDiff input, official generated arrays/metadata, and
the official preprocessing log, then writes reproducibility artifacts under
results/tabdiff/fraud_detection/preprocessing/.

Privacy Holdout and External Real Test are intentionally not read.
"""

from __future__ import annotations

import hashlib
import json
import platform
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = ROOT / "data/processed/fraud_detection/real_train.csv"
TABDIFF_DIR = ROOT / "TabDiff"
COPIED_INPUT_PATH = TABDIFF_DIR / "data/fraud_detection/fraud_detection.csv"
DATASET_DIR = TABDIFF_DIR / "data/fraud_detection"
INFO_PATH = TABDIFF_DIR / "data/Info/fraud_detection.json"
OFFICIAL_INFO_PATH = TABDIFF_DIR / "data/fraud_detection/info.json"
LOG_PATH = ROOT / "results/tabdiff/fraud_detection/preprocessing/process_dataset.log"
AUDIT_DIR = ROOT / "results/tabdiff/fraud_detection/preprocessing"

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
TARGET = "is_fraud"
FINAL_COLUMNS = NUMERICAL_COLUMNS + CATEGORICAL_COLUMNS + [TARGET]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(8 * 1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def directory_size(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def profile_csv(path: Path, name: str) -> dict[str, Any]:
    frame = pd.read_csv(path)
    columns = list(frame.columns)
    if columns != FINAL_COLUMNS:
        raise ValueError(f"{name} columns do not match final schema: {columns}")
    missing = int(frame.isna().sum().sum())
    numeric = frame[NUMERICAL_COLUMNS].to_numpy(dtype=float)
    inf_count = int(np.isinf(numeric).sum())
    target_values = sorted(frame[TARGET].unique().tolist())
    invalid_target = sorted(set(target_values) - {0, 1})
    category_sets = {
        column: set(frame[column].astype(str).unique().tolist())
        for column in CATEGORICAL_COLUMNS
    }
    target_counts = frame[TARGET].value_counts().sort_index().to_dict()
    result = {
        "name": name,
        "path": str(path),
        "rows": int(len(frame)),
        "columns": len(columns),
        "column_order": columns,
        "dtypes": {column: str(dtype) for column, dtype in frame.dtypes.items()},
        "missing_total": missing,
        "inf_total_numerical": inf_count,
        "target_values": target_values,
        "invalid_target_values": invalid_target,
        "target_counts": {str(key): int(value) for key, value in target_counts.items()},
        "fraud_ratio": float(target_counts.get(1, 0) / len(frame)),
        "category_cardinality": {
            column: len(values) for column, values in category_sets.items()
        },
        "category_sets": category_sets,
    }
    del frame
    return result


def load_array(name: str) -> np.ndarray:
    path = DATASET_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"Expected official output is missing: {path}")
    return np.load(path, allow_pickle=True)


def array_profile(name: str, array: np.ndarray) -> dict[str, Any]:
    is_numeric = np.issubdtype(array.dtype, np.number)
    if is_numeric:
        values = array.astype(float, copy=False)
        nan_count = int(np.isnan(values).sum())
        inf_count = int(np.isinf(values).sum())
    else:
        missing_mask = pd.isna(array)
        nan_count = int(np.asarray(missing_mask, dtype=bool).sum())
        inf_count = 0
    return {
        "array": name,
        "shape": list(array.shape),
        "dtype": str(array.dtype),
        "nan_count": nan_count,
        "inf_count": inf_count,
        "rows": int(array.shape[0]),
        "columns": int(array.shape[1]) if array.ndim > 1 else 1,
    }


def target_profile(array: np.ndarray, name: str) -> dict[str, Any]:
    values = np.asarray(array).reshape(-1)
    numeric = pd.to_numeric(pd.Series(values), errors="coerce")
    invalid = sorted(set(numeric.dropna().tolist()) - {0, 1})
    counts = numeric.value_counts().sort_index().to_dict()
    return {
        "dataset": name,
        "rows": int(values.size),
        "target_values": sorted(set(numeric.dropna().tolist())),
        "invalid_target_values": invalid,
        "normal_count": int(counts.get(0, 0)),
        "fraud_count": int(counts.get(1, 0)),
        "fraud_ratio": float(counts.get(1, 0) / values.size),
    }


def array_category_sets(array: np.ndarray) -> dict[str, set[str]]:
    return {
        column: set(str(value) for value in array[:, index].tolist())
        for index, column in enumerate(CATEGORICAL_COLUMNS)
    }


def parse_runtime(log_text: str) -> dict[str, Any]:
    start_match = re.search(r"\[wrapper_start_utc\] (.+)", log_text)
    end_match = re.search(r"\[wrapper_end_utc\] (.+)", log_text)
    status_match = re.search(r"\[wrapper_exit_status\] (\d+)", log_text)
    result: dict[str, Any] = {
        "start_utc": start_match.group(1).strip() if start_match else None,
        "end_utc": end_match.group(1).strip() if end_match else None,
        "exit_status": int(status_match.group(1)) if status_match else None,
        "runtime_seconds": None,
    }
    if result["start_utc"] and result["end_utc"]:
        start = datetime.strptime(result["start_utc"], "%Y-%m-%dT%H:%M:%SZ")
        end = datetime.strptime(result["end_utc"], "%Y-%m-%dT%H:%M:%SZ")
        result["runtime_seconds"] = (end - start).total_seconds()
    return result


def jsonable(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, set):
        return sorted(value)
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    return value


def main() -> None:
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    if not INPUT_PATH.exists() or not COPIED_INPUT_PATH.exists():
        raise FileNotFoundError("Both source and copied TabDiff input must exist")
    if not INFO_PATH.exists() or not OFFICIAL_INFO_PATH.exists():
        raise FileNotFoundError(f"Missing registered or official Info JSON: {INFO_PATH}, {OFFICIAL_INFO_PATH}")
    if not LOG_PATH.exists():
        raise FileNotFoundError(f"Missing official preprocessing log: {LOG_PATH}")

    input_profile = profile_csv(INPUT_PATH, "input_real_train")
    copied_profile = profile_csv(COPIED_INPUT_PATH, "tabdiff_copied_input")
    input_hash = sha256_file(INPUT_PATH)
    copied_hash = sha256_file(COPIED_INPUT_PATH)

    with OFFICIAL_INFO_PATH.open(encoding="utf-8") as handle:
        info = json.load(handle)

    arrays = {
        name: load_array(name)
        for name in [
            "X_num_train.npy",
            "X_cat_train.npy",
            "y_train.npy",
            "X_num_test.npy",
            "X_cat_test.npy",
            "y_test.npy",
        ]
    }
    array_profiles = [array_profile(name, array) for name, array in arrays.items()]
    train_target = target_profile(arrays["y_train.npy"], "tabdiff_actual_train")
    test_target = target_profile(arrays["y_test.npy"], "tabdiff_internal_test")

    train_categories = array_category_sets(arrays["X_cat_train.npy"])
    test_categories = array_category_sets(arrays["X_cat_test.npy"])
    category_rows = []
    for column in CATEGORICAL_COLUMNS:
        full_set = input_profile["category_sets"][column]
        train_set = train_categories[column]
        test_set = test_categories[column]
        entry = info.get("column_info", {}).get(str(FINAL_COLUMNS.index(column)), {})
        reported_categories = entry.get("categorizes") if isinstance(entry, dict) else None
        category_rows.append(
            {
                "column": column,
                "input_unique_count": len(full_set),
                "actual_train_unique_count": len(train_set),
                "internal_test_unique_count": len(test_set),
                "categories_missing_from_actual_train": len(full_set - train_set),
                "categories_missing_from_internal_test": len(full_set - test_set),
                "official_column_info_category_count": (
                    len(reported_categories) if reported_categories is not None else None
                ),
                "official_metadata_sdtype": info.get("metadata", {})
                .get("columns", {})
                .get(str(FINAL_COLUMNS.index(column)), {})
                .get("sdtype"),
            }
        )

    log_text = LOG_PATH.read_text(encoding="utf-8", errors="replace")
    runtime = parse_runtime(log_text)
    official_info = {
        "train_num": info.get("train_num"),
        "val_num": info.get("val_num"),
        "test_num": info.get("test_num"),
        "num_col_idx": info.get("num_col_idx"),
        "cat_col_idx": info.get("cat_col_idx"),
        "target_col_idx": info.get("target_col_idx"),
        "int_col_idx": info.get("int_col_idx"),
        "int_columns": info.get("int_columns"),
        "column_info_keys": sorted(info.get("column_info", {}).keys(), key=str),
        "column_info_has_per_column_category_sizes": all(
            isinstance(info.get("column_info", {}).get(str(FINAL_COLUMNS.index(column))), dict)
            and "categorizes" in info.get("column_info", {}).get(str(FINAL_COLUMNS.index(column)), {})
            for column in CATEGORICAL_COLUMNS
        ),
    }

    split_rows = [
        {
            "dataset": "input_real_train",
            "rows": input_profile["rows"],
            "normal_count": input_profile["target_counts"].get("0", 0),
            "fraud_count": input_profile["target_counts"].get("1", 0),
            "fraud_ratio": input_profile["fraud_ratio"],
        },
        {
            "dataset": "tabdiff_actual_train",
            "rows": train_target["rows"],
            "normal_count": train_target["normal_count"],
            "fraud_count": train_target["fraud_count"],
            "fraud_ratio": train_target["fraud_ratio"],
        },
        {
            "dataset": "tabdiff_validation",
            "rows": int(info.get("val_num") or 0),
            "normal_count": None,
            "fraud_count": None,
            "fraud_ratio": None,
        },
        {
            "dataset": "tabdiff_internal_test",
            "rows": test_target["rows"],
            "normal_count": test_target["normal_count"],
            "fraud_count": test_target["fraud_count"],
            "fraud_ratio": test_target["fraud_ratio"],
        },
    ]
    pd.DataFrame(split_rows).to_csv(AUDIT_DIR / "internal_split_summary.csv", index=False)
    pd.DataFrame(array_profiles).to_csv(AUDIT_DIR / "array_shapes.csv", index=False)
    pd.DataFrame(category_rows).to_csv(AUDIT_DIR / "categorical_cardinality_check.csv", index=False)

    preprocessing_summary = pd.DataFrame(
        [
            {"item": "dataname", "value": "fraud_detection"},
            {"item": "official_command", "value": "python process_dataset.py --dataname fraud_detection"},
            {"item": "input_rows", "value": input_profile["rows"]},
            {"item": "actual_train_rows", "value": train_target["rows"]},
            {"item": "validation_rows", "value": int(info.get("val_num") or 0)},
            {"item": "internal_test_rows", "value": test_target["rows"]},
            {"item": "numerical_columns", "value": len(NUMERICAL_COLUMNS)},
            {"item": "categorical_columns", "value": len(CATEGORICAL_COLUMNS)},
            {"item": "target_columns", "value": 1},
            {"item": "runtime_seconds", "value": runtime["runtime_seconds"]},
            {"item": "output_disk_usage_bytes", "value": directory_size(DATASET_DIR)},
            {"item": "output_disk_usage_human", "value": f"{directory_size(DATASET_DIR) / 1024**2:.2f} MiB"},
        ]
    )
    preprocessing_summary.to_csv(AUDIT_DIR / "preprocessing_summary.csv", index=False)

    category_loss = {
        row["column"]: int(row["categories_missing_from_actual_train"])
        for row in category_rows
    }
    validation = {
        "source_and_copy": {
            "source_sha256": input_hash,
            "copied_sha256": copied_hash,
            "checksum_match": input_hash == copied_hash,
            "source_rows": input_profile["rows"],
            "copied_rows": copied_profile["rows"],
            "row_count_match": input_profile["rows"] == copied_profile["rows"],
            "column_order_match": input_profile["column_order"] == copied_profile["column_order"],
        },
        "input_sanity": {
            "rows": input_profile["rows"],
            "columns": input_profile["columns"],
            "missing_total": input_profile["missing_total"],
            "inf_total_numerical": input_profile["inf_total_numerical"],
            "target_values": input_profile["target_values"],
            "invalid_target_values": input_profile["invalid_target_values"],
        },
        "official_arrays": {
            "all_nan_zero": all(row["nan_count"] == 0 for row in array_profiles),
            "all_inf_zero": all(row["inf_count"] == 0 for row in array_profiles),
            "expected_num_dimensions": len(NUMERICAL_COLUMNS),
            "expected_cat_dimensions": len(CATEGORICAL_COLUMNS),
            "target_binary": not train_target["invalid_target_values"] and not test_target["invalid_target_values"],
        },
        "category_loss": {
            "missing_category_count_by_column": category_loss,
            "unexpected_category_loss": sum(category_loss.values()) > 0,
        },
        "official_info": official_info,
        "runtime": runtime,
        "privacy_boundaries": {
            "privacy_holdout_read": False,
            "external_real_test_read": False,
            "tabdiff_training_or_sampling_run": False,
        },
    }
    (AUDIT_DIR / "preprocessing_validation.json").write_text(
        json.dumps(jsonable(validation), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "script": str(Path(__file__).resolve()),
        "python_version": sys.version,
        "platform": platform.platform(),
        "repository": "official MinkaiXu/TabDiff implementation (README source marker)",
        "official_source_modified": False,
        "source_file": str(INPUT_PATH),
        "tabdiff_input_file": str(COPIED_INPUT_PATH),
        "registered_info_file": str(INFO_PATH),
        "official_output_info_file": str(OFFICIAL_INFO_PATH),
        "official_process_log": str(LOG_PATH),
        "source_sha256": input_hash,
        "copied_input_sha256": copied_hash,
        "official_command": "cd /home/youngseok3/Dxcel/TabDiff && conda run --no-capture-output -n tabdiff python process_dataset.py --dataname fraud_detection",
        "randomness_note": "Official process_dataset.py uses its internal seed=1234 and increments it until every categorical value is present in the internal training subset; this is not the prior external random_state=42 split.",
        "reference_rules": {
            "fidelity_primary_real_reference": "TabDiff actual training subset: data/fraud_detection/train.csv and X_*_train.npy",
            "privacy_training_reference": "TabDiff actual training subset",
            "privacy_holdout": "data/processed/fraud_detection/privacy_holdout.csv (not read)",
            "utility_trtr_training": "data/processed/fraud_detection/real_train.csv (1,167,007 rows)",
            "utility_tstr_training": "future synthetic train (not created)",
            "external_utility_test": "data/processed/fraud_detection/real_test.csv (not read)",
        },
        "runtime": runtime,
        "resource_note": "Exact peak RSS was unavailable because /usr/bin/time is not installed. One in-run ps sample observed the Python process at approximately 875,752 KiB RSS (~855 MiB); this is an observed sample, not a guaranteed peak.",
        "disk_usage": {
            "tabdiff_dataset_dir_bytes": directory_size(DATASET_DIR),
            "tabdiff_dataset_dir_mib": directory_size(DATASET_DIR) / 1024**2,
            "audit_dir_bytes_before_metadata": directory_size(AUDIT_DIR),
        },
        "not_performed": [
            "TabDiff model training",
            "synthetic generation",
            "density/fidelity/SDMetrics/C2ST/TSTR/DCR/Anonymeter",
            "Privacy Holdout or External Real Test use",
            "row sampling, feature dropping, rare-category grouping",
        ],
    }
    (AUDIT_DIR / "run_metadata.json").write_text(
        json.dumps(jsonable(metadata), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print("Input Real Train:", input_profile["rows"], input_profile["target_counts"], input_profile["fraud_ratio"])
    print("TabDiff actual train:", train_target)
    print("TabDiff validation rows:", info.get("val_num") or 0)
    print("TabDiff internal test:", test_target)
    print("Arrays:")
    for row in array_profiles:
        print(" ", row)
    print("High-cardinality:")
    for column in ["merchant", "city", "job"]:
        row = next(item for item in category_rows if item["column"] == column)
        print(" ", row)
    print("Validation:", json.dumps(jsonable(validation), ensure_ascii=False))
    print("Runtime:", runtime)
    print("Dataset output disk MiB:", directory_size(DATASET_DIR) / 1024**2)
    print("Audit files:", sorted(str(path) for path in AUDIT_DIR.iterdir() if path.is_file()))


if __name__ == "__main__":
    main()
