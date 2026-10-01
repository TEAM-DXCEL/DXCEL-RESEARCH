#!/usr/bin/env python3
"""Create reproducible TabDiff-ready splits for credit_card_fraud_10k.csv.

This script intentionally does not scale, encode, train, or install anything.
The source CSV is read-only; generated split files omit transaction_id so it
cannot be passed to a model as a feature.
"""

from __future__ import annotations

import csv
import hashlib
import os
import random
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Sequence


RAW_PATH = "data/kaggle/extracted/credit-card-fraud-detection-dataset/credit_card_fraud_10k.csv"
OUTPUT_DIR = "data/processed/credit_card_fraud_10k"
SEED = 42
TRAIN_RATIO = 0.80
HOLDOUT_RATIO = 0.10
TEST_RATIO = 0.10

EXPECTED_COLUMNS = [
    "transaction_id",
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

OUTPUT_COLUMNS = [column for column in EXPECTED_COLUMNS if column != "transaction_id"]


def sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_csv(path: str) -> tuple[List[str], List[Dict[str, str]]]:
    with open(path, "r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError("CSV header is missing")
        fieldnames = list(reader.fieldnames)
        rows = list(reader)
    return fieldnames, rows


def missing_counts(rows: Iterable[Dict[str, str]], columns: Sequence[str]) -> Dict[str, int]:
    counts = {column: 0 for column in columns}
    for row in rows:
        for column in columns:
            if row.get(column, "") == "":
                counts[column] += 1
    return counts


def duplicate_count(rows: Iterable[Dict[str, str]], columns: Sequence[str]) -> int:
    keys = [tuple(row[column] for column in columns) for row in rows]
    return len(keys) - len(set(keys))


def stratified_split(rows: List[Dict[str, str]], seed: int) -> Dict[str, List[Dict[str, str]]]:
    """Split each class independently into 80/10/10 with a fixed seed.

    Rounding is performed per class, then the remainder is split 50/50. For
    this 10,000-row source that gives exact output sizes of 8,000/1,000/1,000
    while preserving the class ratio as closely as integer counts allow.
    """

    rng = random.Random(seed)
    by_label: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_label[row["is_fraud"]].append(row)

    split_rows: Dict[str, List[Dict[str, str]]] = {
        "real_train": [],
        "privacy_holdout": [],
        "real_test": [],
    }

    for label in sorted(by_label):
        class_rows = list(by_label[label])
        rng.shuffle(class_rows)

        train_count = int(len(class_rows) * TRAIN_RATIO + 0.5)
        remaining = len(class_rows) - train_count
        holdout_count = int(remaining * (HOLDOUT_RATIO / (HOLDOUT_RATIO + TEST_RATIO)) + 0.5)

        split_rows["real_train"].extend(class_rows[:train_count])
        split_rows["privacy_holdout"].extend(class_rows[train_count : train_count + holdout_count])
        split_rows["real_test"].extend(class_rows[train_count + holdout_count :])

    for rows_for_split in split_rows.values():
        rng.shuffle(rows_for_split)

    expected_sizes = {
        "real_train": int(len(rows) * TRAIN_RATIO),
        "privacy_holdout": int(len(rows) * HOLDOUT_RATIO),
        "real_test": len(rows) - int(len(rows) * TRAIN_RATIO) - int(len(rows) * HOLDOUT_RATIO),
    }
    actual_sizes = {name: len(split) for name, split in split_rows.items()}
    if actual_sizes != expected_sizes:
        raise AssertionError(f"Unexpected split sizes: {actual_sizes} != {expected_sizes}")

    return split_rows


def write_split(path: str, rows: Sequence[Dict[str, str]]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTPUT_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows({column: row[column] for column in OUTPUT_COLUMNS} for row in rows)


def split_summary(rows: Sequence[Dict[str, str]]) -> dict:
    labels = Counter(row["is_fraud"] for row in rows)
    fraud = labels["1"]
    return {
        "rows": len(rows),
        "normal": labels["0"],
        "fraud": fraud,
        "fraud_rate": fraud / len(rows),
        "missing": missing_counts(rows, OUTPUT_COLUMNS),
        "duplicate_rows": duplicate_count(rows, OUTPUT_COLUMNS),
    }


def pct(value: float) -> str:
    return f"{value * 100:.4f}%"


def main() -> None:
    if not os.path.isfile(RAW_PATH):
        raise FileNotFoundError(f"Input CSV not found: {RAW_PATH}")

    source_hash_before = sha256(RAW_PATH)
    columns, rows = load_csv(RAW_PATH)

    if columns != EXPECTED_COLUMNS:
        raise ValueError(f"Unexpected columns: {columns}")
    if not rows:
        raise ValueError("Input CSV has no data rows")
    if any(row["is_fraud"] not in {"0", "1"} for row in rows):
        raise ValueError("is_fraud must contain only 0 and 1")

    source_missing = missing_counts(rows, columns)
    source_labels = Counter(row["is_fraud"] for row in rows)
    source_duplicate_rows = duplicate_count(rows, columns)
    source_duplicate_ids = len(rows) - len({row["transaction_id"] for row in rows})
    if source_duplicate_ids:
        raise ValueError("transaction_id is not unique; refusing to create provenance-safe splits")

    split_rows = stratified_split(rows, SEED)
    split_ids = {
        name: {row["transaction_id"] for row in split}
        for name, split in split_rows.items()
    }
    if len(set.union(*split_ids.values())) != len(rows):
        raise AssertionError("Split IDs do not cover the source exactly once")
    if any(split_ids[left] & split_ids[right] for left, right in (
        ("real_train", "privacy_holdout"),
        ("real_train", "real_test"),
        ("privacy_holdout", "real_test"),
    )):
        raise AssertionError("Split IDs overlap")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    output_paths = {
        "real_train": os.path.join(OUTPUT_DIR, "real_train.csv"),
        "privacy_holdout": os.path.join(OUTPUT_DIR, "privacy_holdout.csv"),
        "real_test": os.path.join(OUTPUT_DIR, "real_test.csv"),
    }
    for name, path in output_paths.items():
        write_split(path, split_rows[name])

    source_hash_after = sha256(RAW_PATH)
    if source_hash_before != source_hash_after:
        raise AssertionError("Source CSV changed during processing")

    print("[Input validation]")
    print(f"source: {RAW_PATH}")
    print(f"rows: {len(rows)}")
    print(f"columns: {len(columns)} ({', '.join(columns)})")
    print(f"missing_values: {sum(source_missing.values())}")
    print(f"missing_by_column: {source_missing}")
    print(f"duplicate_full_rows: {source_duplicate_rows}")
    print(f"duplicate_transaction_id: {source_duplicate_ids}")
    print(f"is_fraud_counts: 0={source_labels['0']}, 1={source_labels['1']}")
    print(f"is_fraud_rates: 0={pct(source_labels['0'] / len(rows))}, 1={pct(source_labels['1'] / len(rows))}")
    print(f"source_sha256_unchanged: {source_hash_before == source_hash_after}")
    print()

    print("[Split configuration]")
    print(f"seed: {SEED}")
    print(f"ratios: real_train={TRAIN_RATIO:.0%}, privacy_holdout={HOLDOUT_RATIO:.0%}, real_test={TEST_RATIO:.0%}")
    print("transaction_id_in_outputs: False")
    print()

    print("[Split validation]")
    for name in ("real_train", "privacy_holdout", "real_test"):
        summary = split_summary(split_rows[name])
        print(
            f"{name}: rows={summary['rows']}, normal={summary['normal']}, "
            f"fraud={summary['fraud']}, fraud_rate={pct(summary['fraud_rate'])}, "
            f"missing={sum(summary['missing'].values())}, "
            f"duplicate_rows_without_id={summary['duplicate_rows']}"
        )
        print(f"output: {output_paths[name]}")
    print(f"split_id_coverage: {sum(len(ids) for ids in split_ids.values())} unique source IDs")
    print("split_id_overlap: 0")
    print()

    print("[TabDiff column type plan]")
    print("excluded_from_model_input: transaction_id")
    print("numerical: amount, device_trust_score, velocity_last_24h, cardholder_age")
    print("categorical: transaction_hour, merchant_category, foreign_transaction, location_mismatch, is_fraud")
    print(
        "transaction_hour_opinion: categorical is reasonable for this first TabDiff run "
        "because it is a bounded 0-23 time slot and categorical treatment avoids "
        "imposing a linear distance between hours. If cyclic time structure is needed "
        "later, compare it with sin/cos features in a separate experiment; no such "
        "transformation was applied here."
    )
    print()
    print("[Scope guard]")
    print("scaling: not performed")
    print("one_hot_encoding: not performed")
    print("xgboost_training: not performed")
    print("tabdiff_installation_or_training: not performed")


if __name__ == "__main__":
    main()
