"""Register the fixed Default Train/Validation with official TabDiff custom input."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal


ROOT = Path(__file__).resolve().parents[1]
NAME = "default_credit_main"
BASE = ROOT / "TabDiff"
SOURCE = ROOT / "data/processed/default_credit"
DEST = BASE / "data" / NAME


def verify_frames() -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    schema = json.loads((SOURCE / "tabpc_schema.json").read_text())
    train = pd.read_csv(SOURCE / "train.csv")
    val = pd.read_csv(SOURCE / "validation.csv")
    assert train.shape == (24300, 24) and val.shape == (2700, 24)
    assert train.columns.tolist() == val.columns.tolist() == schema["column_order"]
    assert "ID" not in train.columns
    assert not train.isna().any().any() and not val.isna().any().any()
    for column in schema["categorical_columns"] + [schema["target_column"]]:
        assert set(val[column].unique()).issubset(set(train[column].unique())), column
    return schema, train, val


def register() -> None:
    schema, train, val = verify_frames()
    DEST.mkdir(parents=True, exist_ok=True)
    train.to_csv(DEST / f"{NAME}.csv", index=False)
    val.to_csv(DEST / "fixed_validation.csv", index=False)
    columns = schema["column_order"]
    info = {
        "name": NAME,
        "task_type": "binclass",
        "header": "infer",
        "column_names": None,
        "num_col_idx": [columns.index(c) for c in schema["numerical_columns"]],
        "cat_col_idx": [columns.index(c) for c in schema["categorical_columns"]],
        "target_col_idx": [columns.index(schema["target_column"])],
        "file_type": "csv",
        "data_path": f"data/{NAME}/{NAME}.csv",
        "val_path": None,
        "test_path": f"data/{NAME}/fixed_validation.csv",
    }
    (BASE / "data/Info" / f"{NAME}.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps({"registered": NAME, "train_rows": len(train), "validation_rows": len(val),
                      "external_test_read": False, "info": info}), flush=True)


def verify_processed() -> None:
    schema, train, val = verify_frames()
    for name, expected in (("train", train), ("test", val)):
        actual = pd.read_csv(DEST / f"{name}.csv")
        assert actual.shape == expected.shape
        assert actual.columns.tolist() == expected.columns.tolist()
        assert_frame_equal(actual.reset_index(drop=True), expected.reset_index(drop=True),
                           check_dtype=False, check_exact=False, atol=1e-5, rtol=0)
    assert np.load(DEST / "X_num_train.npy").shape == (24300, 14)
    assert np.load(DEST / "X_cat_train.npy", allow_pickle=True).shape == (24300, 9)
    assert np.load(DEST / "y_train.npy").shape == (24300, 1)
    assert np.load(DEST / "X_num_test.npy").shape == (2700, 14)
    assert np.load(DEST / "X_cat_test.npy", allow_pickle=True).shape == (2700, 9)
    assert np.load(DEST / "y_test.npy").shape == (2700, 1)
    info = json.loads((DEST / "info.json").read_text())
    assert info["num_col_idx"] == [schema["column_order"].index(c) for c in schema["numerical_columns"]]
    assert info["cat_col_idx"] == [schema["column_order"].index(c) for c in schema["categorical_columns"]]
    assert info["target_col_idx"] == [23]
    print(json.dumps({"status": "PASS", "tabdiff_optimization_rows": 24300,
                      "tabdiff_internal_test_role": "fixed Validation, not External Real Test",
                      "validation_rows": 2700, "num": 14, "cat": 9, "target": schema["target_column"],
                      "external_test_read": False}), flush=True)


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["register"]:
        register()
    elif sys.argv[1:] == ["verify"]:
        verify_processed()
    else:
        raise SystemExit("usage: prepare_tabdiff_default_full.py register|verify")
