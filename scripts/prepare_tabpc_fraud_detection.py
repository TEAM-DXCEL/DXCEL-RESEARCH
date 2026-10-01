"""Register the TabDiff fraud train/validation membership for official TabPC."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "TabDiff/data/fraud_detection"
DEST = ROOT / "TabPC/data/fraud_detection"
INFO = ROOT / "TabPC/data/Info/fraud_detection.json"
REPORT = ROOT / "results/tabpc/fraud_detection/preparation.json"
NUMERICAL = ["amt", "lat", "long", "city_pop", "merch_lat", "merch_long", "age"]
CATEGORICAL = ["transaction_hour", "transaction_weekday", "transaction_month", "merchant",
               "category", "gender", "city", "state", "job"]
TARGET = "is_fraud"
TRAIN_ROWS = 1_050_306
VALIDATION_ROWS = 116_701


def digest(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def main() -> None:
    if (DEST / "train.csv").exists() or REPORT.exists():
        raise FileExistsError("TabPC fraud preparation already exists")
    train = pd.read_csv(SOURCE / "train.csv")
    validation = pd.read_csv(SOURCE / "test.csv")
    columns = NUMERICAL + CATEGORICAL + [TARGET]
    if train.shape != (TRAIN_ROWS, 17) or validation.shape != (VALIDATION_ROWS, 17):
        raise RuntimeError("TabDiff split shape changed")
    if train.columns.tolist() != columns or validation.columns.tolist() != columns:
        raise RuntimeError("TabDiff schema changed")
    if train.isna().any().any() or validation.isna().any().any():
        raise RuntimeError("Unexpected missing values")
    if not set(validation[TARGET].unique()).issubset({0, 1}):
        raise RuntimeError("Invalid validation target")
    unseen = {name: sorted(set(validation[name]) - set(train[name])) for name in CATEGORICAL}
    if any(unseen.values()):
        raise RuntimeError(f"Validation-only categories: {unseen}")

    # TabPC infers numerical types from float32 CSV values. This matches the
    # TabDiff model's numerical arrays while preserving the original rows.
    for frame in (train, validation):
        frame[NUMERICAL] = frame[NUMERICAL].astype(np.float32)
    pool = pd.concat([train, validation], ignore_index=True)
    torch.manual_seed(42)
    permutation = torch.randperm(len(pool)).numpy().astype(np.int64)
    if int(len(pool) * 0.9) != TRAIN_ROWS:
        raise RuntimeError("Official TabPC 90/10 count changed")
    aligned = pool.iloc[np.argsort(permutation)].reset_index(drop=True)
    recovered_train = aligned.iloc[permutation[:TRAIN_ROWS]].reset_index(drop=True)
    recovered_validation = aligned.iloc[permutation[TRAIN_ROWS:]].reset_index(drop=True)
    pd.testing.assert_frame_equal(recovered_train, train, check_exact=True)
    pd.testing.assert_frame_equal(recovered_validation, validation, check_exact=True)

    DEST.mkdir(parents=True, exist_ok=False)
    aligned.to_csv(DEST / "train.csv", index=False)
    validation.to_csv(DEST / "validation.csv", index=False)
    loaded = pd.read_csv(DEST / "train.csv")
    for expected, actual in ((train, loaded.iloc[permutation[:TRAIN_ROWS]].reset_index(drop=True)),
                             (validation, loaded.iloc[permutation[TRAIN_ROWS:]].reset_index(drop=True))):
        pd.testing.assert_frame_equal(actual[NUMERICAL].astype(np.float32).reset_index(drop=True),
                                      expected[NUMERICAL].reset_index(drop=True), check_exact=True)
        pd.testing.assert_frame_equal(actual[CATEGORICAL + [TARGET]].reset_index(drop=True),
                                      expected[CATEGORICAL + [TARGET]].reset_index(drop=True), check_dtype=False)
    INFO.write_text(json.dumps({
        "name": "fraud_detection", "task_type": "binclass", "header": "infer",
        "column_names": None, "num_col_idx": list(range(7)),
        "cat_col_idx": list(range(7, 16)), "target_col_idx": [16],
        "file_type": "csv", "data_path": "data/fraud_detection/train.csv",
        "val_path": None, "test_path": None,
    }, ensure_ascii=False, indent=2) + "\n")
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "source_train_rows": TRAIN_ROWS, "source_validation_rows": VALIDATION_ROWS,
        "pool_rows": len(pool), "seed": 42, "same_membership_after_official_permutation": True,
        "numerical_serialization": "float32", "categorical_columns": CATEGORICAL,
        "validation_only_categories": unseen,
        "permutation_sha256": hashlib.sha256(permutation.tobytes()).hexdigest(),
        "source_train_sha256": digest(SOURCE / "train.csv"),
        "source_validation_sha256": digest(SOURCE / "test.csv"),
        "official_train_sha256": digest(DEST / "train.csv"),
    }
    REPORT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
