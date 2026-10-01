"""Prepare the UCI Default of Credit Card Clients data for TabPC.

This project-side preparation script does not modify the downloaded workbook.
It removes the identifier, keeps the target as a categorical joint-model column,
and writes stratified train/validation/test artifacts.  The official TabPC
training script receives the outer training pool and creates its own 10%
validation split, matching the repository/paper protocol.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = PROJECT_ROOT / "data/raw/default_credit/default of credit card clients.xls"
OUTPUT_DIR = PROJECT_ROOT / "data/processed/default_credit"
SEED = 42
TARGET = "default payment next month"

NUMERICAL_COLUMNS = [
    "LIMIT_BAL",
    "AGE",
    "BILL_AMT1",
    "BILL_AMT2",
    "BILL_AMT3",
    "BILL_AMT4",
    "BILL_AMT5",
    "BILL_AMT6",
    "PAY_AMT1",
    "PAY_AMT2",
    "PAY_AMT3",
    "PAY_AMT4",
    "PAY_AMT5",
    "PAY_AMT6",
]

CATEGORICAL_COLUMNS = [
    "SEX",
    "EDUCATION",
    "MARRIAGE",
    "PAY_0",
    "PAY_2",
    "PAY_3",
    "PAY_4",
    "PAY_5",
    "PAY_6",
]

# Preserve the official UCI/TabPC column order after dropping ID.  Role lists
# above are deliberately separate from this storage order.
FINAL_COLUMNS = [
    "LIMIT_BAL",
    "SEX",
    "EDUCATION",
    "MARRIAGE",
    "AGE",
    "PAY_0",
    "PAY_2",
    "PAY_3",
    "PAY_4",
    "PAY_5",
    "PAY_6",
    "BILL_AMT1",
    "BILL_AMT2",
    "BILL_AMT3",
    "BILL_AMT4",
    "BILL_AMT5",
    "BILL_AMT6",
    "PAY_AMT1",
    "PAY_AMT2",
    "PAY_AMT3",
    "PAY_AMT4",
    "PAY_AMT5",
    "PAY_AMT6",
    TARGET,
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def distribution(df: pd.DataFrame) -> dict[str, int | float]:
    counts = df[TARGET].value_counts().sort_index()
    total = len(df)
    return {
        "total": int(total),
        "class_0": int(counts.get(0, 0)),
        "class_1": int(counts.get(1, 0)),
        "class_0_proportion": float(counts.get(0, 0) / total),
        "class_1_proportion": float(counts.get(1, 0) / total),
    }


def official_internal_split_audit(training_pool: pd.DataFrame) -> dict:
    """Audit the split made by official Model.get_preprocessed_data().

    With the official default configuration, the input pool is transformed and
    split with torch.randperm after set_seeds(42).  No test data is involved.
    """

    torch.manual_seed(SEED)
    permutation = torch.randperm(len(training_pool)).numpy()
    train_size = int(len(training_pool) * 0.90)
    train_indices = permutation[:train_size]
    validation_indices = permutation[train_size:]
    return {
        "method": "official Model.get_preprocessed_data / split_torch_dataset",
        "seed": SEED,
        "training_rows": int(len(train_indices)),
        "validation_rows": int(len(validation_indices)),
        "training_distribution": distribution(training_pool.iloc[train_indices]),
        "validation_distribution": distribution(training_pool.iloc[validation_indices]),
    }


def main() -> None:
    if not RAW_PATH.exists():
        raise FileNotFoundError(f"UCI source file not found: {RAW_PATH}")

    raw = pd.read_excel(RAW_PATH, header=1)
    expected_raw_columns = ["ID", *FINAL_COLUMNS]
    if list(raw.columns) != expected_raw_columns:
        raise ValueError(
            "Unexpected UCI columns. "
            f"Expected {expected_raw_columns}, got {list(raw.columns)}"
        )

    if raw.isna().any().any():
        missing = raw.isna().sum()
        raise ValueError(f"Unexpected missing values in UCI source: {missing[missing > 0].to_dict()}")

    if not set(raw[TARGET].unique()).issubset({0, 1}):
        raise ValueError(f"Target must be binary 0/1, got {sorted(raw[TARGET].unique())}")

    # ID is an identifier only and is not passed to TabPC.
    data = raw.drop(columns=["ID"])[FINAL_COLUMNS].copy()

    # Paper-compatible outer split: 90% training pool / 10% untouched test.
    training_pool, test = train_test_split(
        data,
        test_size=0.10,
        random_state=SEED,
        stratify=data[TARGET],
    )
    train, validation = train_test_split(
        training_pool,
        test_size=0.10,
        random_state=SEED,
        stratify=training_pool[TARGET],
    )

    train = train.reset_index(drop=True)
    validation = validation.reset_index(drop=True)
    test = test.reset_index(drop=True)
    training_pool = pd.concat([train, validation], ignore_index=True)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    train.to_csv(OUTPUT_DIR / "train.csv", index=False)
    validation.to_csv(OUTPUT_DIR / "validation.csv", index=False)
    test.to_csv(OUTPUT_DIR / "test.csv", index=False)
    # Official pc_sota.py receives this pool and performs its own 10% internal
    # validation split, yielding 24,300 model-training and 2,700 validation rows.
    training_pool.to_csv(OUTPUT_DIR / "tabpc_training_pool.csv", index=False)

    schema = {
        "dataset": "UCI Default of Credit Card Clients",
        "source_file": str(RAW_PATH),
        "source_sha256": sha256(RAW_PATH),
        "seed": SEED,
        "dropped_columns": ["ID"],
        "target_column": TARGET,
        "numerical_columns": NUMERICAL_COLUMNS,
        "categorical_columns": CATEGORICAL_COLUMNS,
        "categorical_target": [TARGET],
        "column_order": FINAL_COLUMNS,
        "column_index_map": {
            str(FINAL_COLUMNS.index(column)): {"column": column, "role": "numerical"}
            for column in NUMERICAL_COLUMNS
        },
    }
    schema["column_index_map"].update(
        {
            str(FINAL_COLUMNS.index(column)): {"column": column, "role": "categorical"}
            for column in CATEGORICAL_COLUMNS
        }
    )
    schema["column_index_map"][str(FINAL_COLUMNS.index(TARGET))] = {
        "column": TARGET,
        "role": "categorical_target",
    }

    split_metadata = {
        "seed": SEED,
        "split_protocol": {
            "outer_test_fraction": 0.10,
            "validation_fraction_of_outer_training_pool": 0.10,
            "stratified": True,
            "random_state": SEED,
        },
        "files": {
            "train.csv": distribution(train),
            "validation.csv": distribution(validation),
            "test.csv": distribution(test),
            "tabpc_training_pool.csv": distribution(training_pool),
        },
        "official_internal_split": official_internal_split_audit(training_pool),
        "note": (
            "The official pc_sota.py consumes tabpc_training_pool.csv and creates "
            "its own 10% validation split. test.csv is never passed to training."
        ),
    }

    (OUTPUT_DIR / "tabpc_schema.json").write_text(json.dumps(schema, indent=2) + "\n")
    (OUTPUT_DIR / "split_metadata.json").write_text(json.dumps(split_metadata, indent=2) + "\n")

    print(json.dumps({"schema": schema, "splits": split_metadata}, indent=2))


if __name__ == "__main__":
    main()
