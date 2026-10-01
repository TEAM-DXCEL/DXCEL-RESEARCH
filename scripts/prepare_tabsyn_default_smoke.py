"""Register the fixed Default train/validation split for official TabSyn.

TabSyn's official process_dataset.py makes its own 90/10 split with seed 1234.
Only the *serialized row order* is changed here so that its resulting train
and internal test (validation) memberships equal the existing fixed splits.
The external test split is never read.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/processed/default_credit"
SCHEMA = SOURCE / "tabpc_schema.json"
DATASET = "default_credit_tabsyn"
OFFICIAL = ROOT / "TabSyn"
DATA_DIR = OFFICIAL / "data" / DATASET
INFO_PATH = OFFICIAL / "data/Info" / f"{DATASET}.json"
REPORT = ROOT / "results/tabsyn/default_credit/smoke/registration.json"


def fixed_data():
    schema = json.loads(SCHEMA.read_text())
    train = pd.read_csv(SOURCE / "train.csv")
    val = pd.read_csv(SOURCE / "validation.csv")
    columns = schema["column_order"]
    assert list(train.columns) == columns == list(val.columns)
    assert "ID" not in columns
    assert len(train) == 24300 and len(val) == 2700
    assert not train.isna().any().any() and not val.isna().any().any()
    assert len(schema["numerical_columns"]) == 14
    assert len(schema["categorical_columns"]) == 9
    return schema, train, val


def register():
    schema, train, val = fixed_data()
    columns = schema["column_order"]
    categoricals = schema["categorical_columns"]
    pool = pd.concat([train, val], ignore_index=True)

    for col in categoricals:
        if not set(pool[col].unique()).issubset(set(train[col].unique())):
            raise ValueError(f"Fixed train lacks a validation category: {col}")

    # Official train_val_test_split starts from np.arange(N), seeds 1234,
    # shuffles once if all categories remain represented in train.
    perm = np.random.RandomState(1234).permutation(len(pool))
    serialized = pool.iloc[np.argsort(perm)].reset_index(drop=True)
    assert_frame_equal(serialized.iloc[perm[: len(train)]].reset_index(drop=True), train)
    assert_frame_equal(serialized.iloc[perm[len(train) :]].reset_index(drop=True), val)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    serialized.to_csv(DATA_DIR / f"{DATASET}.csv", index=False)
    info = {
        "name": DATASET,
        "task_type": "binclass",
        "header": "infer",
        "column_names": None,
        "num_col_idx": [columns.index(c) for c in schema["numerical_columns"]],
        "cat_col_idx": [columns.index(c) for c in categoricals],
        "target_col_idx": [columns.index(schema["target_column"])],
        "file_type": "csv",
        "data_path": f"data/{DATASET}/{DATASET}.csv",
        "test_path": None,
    }
    INFO_PATH.parent.mkdir(parents=True, exist_ok=True)
    INFO_PATH.write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"registered": str(DATA_DIR / f"{DATASET}.csv"), "info": str(INFO_PATH), "rows": len(pool), "train": len(train), "validation": len(val), "schema": info}, ensure_ascii=False, indent=2))


def verify():
    schema, train, val = fixed_data()
    actual_train = pd.read_csv(DATA_DIR / "train.csv")
    actual_val = pd.read_csv(DATA_DIR / "test.csv")
    columns = schema["column_order"]
    nums = schema["numerical_columns"]
    for actual, expected in ((actual_train, train), (actual_val, val)):
        assert list(actual.columns) == columns
        expected = expected.copy()
        expected[nums] = expected[nums].astype(np.float32)
        actual[nums] = actual[nums].astype(np.float32)
        assert_frame_equal(actual.reset_index(drop=True), expected.reset_index(drop=True), check_dtype=False, check_exact=False, atol=1e-6, rtol=0)
    x_num = np.load(DATA_DIR / "X_num_train.npy")
    x_cat = np.load(DATA_DIR / "X_cat_train.npy", allow_pickle=True)
    y = np.load(DATA_DIR / "y_train.npy")
    info = json.loads((DATA_DIR / "info.json").read_text())
    assert x_num.shape == (24300, 14)
    assert x_cat.shape == (24300, 9)
    assert y.shape == (24300, 1)
    assert x_num.dtype == np.float32
    assert not np.isnan(x_num).any() and not np.isinf(x_num).any()
    assert not pd.isna(x_cat).any() and not pd.isna(y).any()
    assert info["train_num"] == 24300 and info["test_num"] == 2700
    assert info["target_col_idx"] == [23]
    report = {
        "dataset": DATASET,
        "fixed_train_unchanged": True,
        "fixed_validation_unchanged": True,
        "external_test_read": False,
        "official_internal_test_role": "existing validation, not external test",
        "train_shape": list(actual_train.shape),
        "validation_shape": list(actual_val.shape),
        "num_shape": list(x_num.shape),
        "cat_shape": list(x_cat.shape),
        "target_shape": list(y.shape),
        "num_dtype": str(x_num.dtype),
        "train_target_counts": {str(k): int(v) for k, v in actual_train[schema["target_column"]].value_counts().sort_index().items()},
        "validation_target_counts": {str(k): int(v) for k, v in actual_val[schema["target_column"]].value_counts().sort_index().items()},
        "numeric_columns": nums,
        "categorical_columns": schema["categorical_columns"],
        "target_column": schema["target_column"],
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["register", "verify"])
    args = parser.parse_args()
    register() if args.mode == "register" else verify()
