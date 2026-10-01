#!/usr/bin/env python3
"""Profile the second fraud dataset and propose, but do not create, splits.

The script reads fraudTrain.csv and fraudTest.csv in chunks.  It writes only
analysis artifacts under results/preparation/fraud_detection/; raw files are
never modified and no train/holdout CSV is created.
"""

from __future__ import annotations

import argparse
import csv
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


TRAIN_PATH = Path("data/kaggle/extracted/fraud-detection/fraudTrain.csv")
TEST_PATH = Path("data/kaggle/extracted/fraud-detection/fraudTest.csv")
DEFAULT_OUTPUT_DIR = Path("results/preparation/fraud_detection")
CHUNK_SIZE = 200_000
INDEX_COLUMN = "Unnamed: 0"
SECRET_COLUMN = "is_fraud"

EXPECTED_COLUMNS = [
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
    SECRET_COLUMN,
]

RAW_NUMERICAL = [
    "amt",
    "lat",
    "long",
    "city_pop",
    "merch_lat",
    "merch_long",
]

SOURCE_CATEGORICAL = [
    "merchant",
    "category",
    "first",
    "last",
    "gender",
    "street",
    "city",
    "state",
    "zip",
    "job",
]

DERIVED_CATEGORICAL = [
    "transaction_hour",
    "transaction_weekday",
    "transaction_month",
]

PROPOSED_NUMERICAL = RAW_NUMERICAL + ["age"]
PROPOSED_CATEGORICAL = DERIVED_CATEGORICAL + [
    "merchant",
    "category",
    "gender",
    "city",
    "state",
    "zip",
    "job",
]
OVERLAP_COLUMNS = SOURCE_CATEGORICAL + DERIVED_CATEGORICAL
HIGH_CARD_COLUMNS = ["merchant", "city", "zip", "job"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-path", type=Path, default=TRAIN_PATH)
    parser.add_argument("--test-path", type=Path, default=TEST_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--chunk-size", type=int, default=CHUNK_SIZE)
    return parser.parse_args()


def update_numeric_stats(stats: dict[str, dict[str, float]], name: str, values: Any) -> None:
    array = np.asarray(values, dtype=float)
    if not np.isfinite(array).all():
        raise ValueError(f"Non-finite values found in candidate numerical feature {name}")
    entry = stats.setdefault(
        name,
        {"count": 0, "sum": 0.0, "sum_sq": 0.0, "min": math.inf, "max": -math.inf},
    )
    entry["count"] += int(array.size)
    entry["sum"] += float(array.sum())
    entry["sum_sq"] += float(np.square(array).sum())
    if array.size:
        entry["min"] = min(entry["min"], float(array.min()))
        entry["max"] = max(entry["max"], float(array.max()))


def finalize_numeric_stats(stats: dict[str, dict[str, float]]) -> dict[str, dict[str, float]]:
    final: dict[str, dict[str, float]] = {}
    for name, entry in stats.items():
        count = entry["count"]
        mean_value = entry["sum"] / count
        variance = max((entry["sum_sq"] - count * mean_value**2) / max(count - 1, 1), 0.0)
        final[name] = {
            "count": count,
            "min": entry["min"],
            "max": entry["max"],
            "mean": mean_value,
            "std": math.sqrt(variance),
        }
    return final


def compute_age(transaction_time: pd.Series, dob: pd.Series) -> pd.Series:
    before_birthday = (
        (transaction_time.dt.month < dob.dt.month)
        | (
            (transaction_time.dt.month == dob.dt.month)
            & (transaction_time.dt.day < dob.dt.day)
        )
    )
    return transaction_time.dt.year - dob.dt.year - before_birthday.astype(int)


class DatasetAccumulator:
    def __init__(self, name: str, path: Path, chunk_size: int) -> None:
        self.name = name
        self.path = path
        self.chunk_size = chunk_size
        self.rows = 0
        self.columns: list[str] = []
        self.dtypes: dict[str, str] = {}
        self.missing: Counter[str] = Counter()
        self.fraud_counts: Counter[str] = Counter()
        self.date_min: pd.Timestamp | None = None
        self.date_max: pd.Timestamp | None = None
        self.cc_nums: set[str] = set()
        self.category_counts: dict[str, Counter[str]] = {
            column: Counter() for column in OVERLAP_COLUMNS
        }
        self.numeric_stats: dict[str, dict[str, float]] = {}
        self.duplicate_hashes: set[int] = set()
        self.index_sequential = True
        self.index_mismatch_count = 0
        self.unix_exact_count = 0
        self.unix_rows = 0
        self.unix_diff_counts: Counter[str] = Counter()
        self.unix_abs_diff_max = 0
        self.merchant_fraud_prefix_count = 0

    def update(self, chunk: pd.DataFrame) -> None:
        if not self.columns:
            self.columns = list(chunk.columns)
            self.dtypes = {column: str(dtype) for column, dtype in chunk.dtypes.items()}
        if self.columns != EXPECTED_COLUMNS:
            raise ValueError(
                f"{self.name} columns differ from expected schema. "
                f"Expected {EXPECTED_COLUMNS}, got {self.columns}"
            )

        offset = self.rows
        n_rows = len(chunk)
        self.rows += n_rows
        self.missing.update({column: int(value) for column, value in chunk.isna().sum().items()})

        index_values = pd.to_numeric(chunk[INDEX_COLUMN], errors="coerce").to_numpy()
        expected_index = np.arange(offset, offset + n_rows)
        mismatches = int(np.count_nonzero(index_values != expected_index))
        self.index_mismatch_count += mismatches
        if mismatches:
            self.index_sequential = False

        duplicate_frame = chunk.drop(columns=[INDEX_COLUMN])
        hashes = pd.util.hash_pandas_object(duplicate_frame, index=False).to_numpy(dtype=np.uint64)
        self.duplicate_hashes.update(int(value) for value in hashes.tolist())

        fraud = pd.to_numeric(chunk[SECRET_COLUMN], errors="coerce")
        if fraud.isna().any() or not fraud.isin([0, 1]).all():
            raise ValueError(f"{self.name}.{SECRET_COLUMN} must contain only 0/1")
        self.fraud_counts.update(str(int(value)) for value in fraud.tolist())

        transaction_time = pd.to_datetime(chunk["trans_date_trans_time"], errors="coerce")
        dob = pd.to_datetime(chunk["dob"], errors="coerce")
        if transaction_time.isna().any() or dob.isna().any():
            raise ValueError(f"{self.name} has unparseable transaction time or dob values")
        chunk_min = transaction_time.min()
        chunk_max = transaction_time.max()
        self.date_min = chunk_min if self.date_min is None else min(self.date_min, chunk_min)
        self.date_max = chunk_max if self.date_max is None else max(self.date_max, chunk_max)

        derived = {
            "transaction_hour": transaction_time.dt.hour,
            "transaction_weekday": transaction_time.dt.weekday,
            "transaction_month": transaction_time.dt.month,
        }
        for column in SOURCE_CATEGORICAL:
            self.category_counts[column].update(
                "<NA>" if value is None else str(value)
                for value in chunk[column].tolist()
            )
        for column, values in derived.items():
            self.category_counts[column].update(str(int(value)) for value in values.tolist())

        self.cc_nums.update(str(value) for value in chunk["cc_num"].tolist())
        self.merchant_fraud_prefix_count += int(
            chunk["merchant"].astype(str).str.startswith("fraud_").sum()
        )

        for column in RAW_NUMERICAL:
            values = pd.to_numeric(chunk[column], errors="coerce")
            if values.isna().any():
                raise ValueError(f"{self.name}.{column} has non-numeric values")
            update_numeric_stats(self.numeric_stats, column, values.to_numpy())
        age = compute_age(transaction_time, dob)
        update_numeric_stats(self.numeric_stats, "age", age.to_numpy())

        unix_values = pd.to_numeric(chunk["unix_time"], errors="coerce").to_numpy(dtype=np.int64)
        transaction_seconds = transaction_time.astype("int64").to_numpy() // 1_000_000_000
        signed_differences = transaction_seconds - unix_values
        differences = np.abs(signed_differences)
        self.unix_exact_count += int(np.count_nonzero(signed_differences == 0))
        self.unix_rows += n_rows
        self.unix_diff_counts.update(str(int(value)) for value in signed_differences.tolist())
        if differences.size:
            self.unix_abs_diff_max = max(self.unix_abs_diff_max, int(differences.max()))

    def finish(self) -> dict[str, Any]:
        if self.rows == 0:
            raise ValueError(f"{self.name} is empty")
        if self.fraud_counts.keys() != {"0", "1"}:
            raise ValueError(f"{self.name} fraud labels are {dict(self.fraud_counts)}")
        return {
            "name": self.name,
            "path": str(self.path),
            "rows": self.rows,
            "columns": self.columns,
            "dtypes": self.dtypes,
            "missing": dict(self.missing),
            "fraud_counts": dict(self.fraud_counts),
            "fraud_proportion": self.fraud_counts["1"] / self.rows,
            "date_min": self.date_min.isoformat() if self.date_min is not None else None,
            "date_max": self.date_max.isoformat() if self.date_max is not None else None,
            "unique_cc_num": len(self.cc_nums),
            "duplicate_rows_excluding_index_hash": self.rows - len(self.duplicate_hashes),
            "index_column": INDEX_COLUMN,
            "index_sequential_from_zero": self.index_sequential,
            "index_mismatch_count": self.index_mismatch_count,
            "unix_time_exact_match_count": self.unix_exact_count,
            "unix_time_exact_match_proportion": self.unix_exact_count / self.unix_rows,
            "unix_time_difference_min_seconds": min(int(value) for value in self.unix_diff_counts),
            "unix_time_difference_max_seconds": max(int(value) for value in self.unix_diff_counts),
            "unix_time_difference_unique_count": len(self.unix_diff_counts),
            "unix_time_difference_counts": dict(self.unix_diff_counts),
            "unix_time_max_absolute_difference_seconds": self.unix_abs_diff_max,
            "merchant_fraud_prefix_count": self.merchant_fraud_prefix_count,
            "category_counts": {
                column: dict(counter) for column, counter in self.category_counts.items()
            },
            "numeric_stats": finalize_numeric_stats(self.numeric_stats),
        }


def profile_file(name: str, path: Path, chunk_size: int) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"{name} file not found: {path}")
    accumulator = DatasetAccumulator(name, path, chunk_size)
    for chunk in pd.read_csv(path, chunksize=chunk_size, low_memory=False):
        accumulator.update(chunk)
        print(f"[{name}] processed_rows={accumulator.rows}")
    result = accumulator.finish()
    print_profile(result)
    return result


def print_profile(profile: dict[str, Any]) -> None:
    print(f"[{profile['name']}] shape=({profile['rows']}, {len(profile['columns'])})")
    print(f"[{profile['name']}] columns={profile['columns']}")
    print(f"[{profile['name']}] dtypes={json.dumps(profile['dtypes'], ensure_ascii=False)}")
    print(f"[{profile['name']}] missing_total={sum(profile['missing'].values())}")
    print(
        f"[{profile['name']}] duplicate_rows_excluding_index_hash="
        f"{profile['duplicate_rows_excluding_index_hash']}"
    )
    print(
        f"[{profile['name']}] is_fraud counts={profile['fraud_counts']}, "
        f"proportion={profile['fraud_proportion']:.8f}"
    )
    print(
        f"[{profile['name']}] date={profile['date_min']} -> {profile['date_max']}, "
        f"unique_cc_num={profile['unique_cc_num']}"
    )
    print(
        f"[{profile['name']}] index={profile['index_column']}, "
        f"sequential_from_zero={profile['index_sequential_from_zero']}, "
        f"mismatch_count={profile['index_mismatch_count']}"
    )
    print(
        f"[{profile['name']}] unix_time_exact_match="
        f"{profile['unix_time_exact_match_count']}/{profile['rows']} "
        f"({profile['unix_time_exact_match_proportion']:.8f}), "
        f"max_abs_diff_seconds={profile['unix_time_max_absolute_difference_seconds']}"
    )
    print(
        f"[{profile['name']}] unix_time_signed_difference_seconds="
        f"{profile['unix_time_difference_min_seconds']}.."
        f"{profile['unix_time_difference_max_seconds']} "
        f"({profile['unix_time_difference_unique_count']} unique offsets)"
    )


def category_sets(profile: dict[str, Any], column: str) -> set[str]:
    return set(profile["category_counts"][column])


def category_overlap_rows(train: dict[str, Any], test: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for column in OVERLAP_COLUMNS:
        train_set = category_sets(train, column)
        test_set = category_sets(test, column)
        shared = train_set & test_set
        rows.append(
            {
                "feature": column,
                "train_unique": len(train_set),
                "test_unique": len(test_set),
                "shared_categories": len(shared),
                "train_only_categories": len(train_set - test_set),
                "test_only_categories": len(test_set - train_set),
                "shared_over_train": len(shared) / len(train_set) if train_set else 0.0,
                "shared_over_test": len(shared) / len(test_set) if test_set else 0.0,
            }
        )
    return rows


def top_categories(profile: dict[str, Any], column: str, n: int = 5) -> list[list[Any]]:
    return [[key, count] for key, count in Counter(profile["category_counts"][column]).most_common(n)]


def recommendation_for(column: str, profile: dict[str, Any] | None = None) -> tuple[str, str]:
    if column == "merchant":
        return "유지 가능하지만 주의 필요", "merchant vocabulary is high-cardinality and contains a fraud_ name prefix; do not derive the target from the prefix."
    if column == "city":
        return "유지 가능하지만 주의 필요", "location quasi-identifier with high vocabulary; monitor sparse categories and privacy attack behavior."
    if column == "zip":
        return "제외 권장", "high-cardinality location quasi-identifier and partly redundant with city/state; retain in raw data and decide in the next schema review."
    if column == "job":
        return "유지 가능하지만 주의 필요", "large categorical vocabulary; inspect rare-category behavior and category mapping burden."
    if column in {"transaction_hour", "transaction_weekday", "transaction_month", "category", "gender", "state"}:
        return "유지 권장", "bounded or moderate vocabulary and directly interpretable as a candidate categorical feature."
    if column in PROPOSED_NUMERICAL:
        return "유지 권장", "candidate numerical feature; no recommendation to remove at this preparation stage."
    return "검토 필요", "not assigned to the proposed baseline schema."


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_dataset_profile_rows(profiles: list[dict[str, Any]]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for profile in profiles:
        name = profile["name"]
        scalar_values = {
            "shape": f"{profile['rows']} x {len(profile['columns'])}",
            "row_count": profile["rows"],
            "column_count": len(profile["columns"]),
            "column_names": json.dumps(profile["columns"], ensure_ascii=False),
            "duplicate_rows_excluding_index_hash": profile["duplicate_rows_excluding_index_hash"],
            "index_column": profile["index_column"],
            "index_sequential_from_zero": profile["index_sequential_from_zero"],
            "index_mismatch_count": profile["index_mismatch_count"],
            "is_fraud_0_count": profile["fraud_counts"]["0"],
            "is_fraud_1_count": profile["fraud_counts"]["1"],
            "fraud_proportion": profile["fraud_proportion"],
            "transaction_date_min": profile["date_min"],
            "transaction_date_max": profile["date_max"],
            "unique_cc_num": profile["unique_cc_num"],
            "unix_time_exact_match_count": profile["unix_time_exact_match_count"],
            "unix_time_exact_match_proportion": profile["unix_time_exact_match_proportion"],
            "unix_time_difference_min_seconds": profile["unix_time_difference_min_seconds"],
            "unix_time_difference_max_seconds": profile["unix_time_difference_max_seconds"],
            "unix_time_difference_unique_count": profile["unix_time_difference_unique_count"],
            "unix_time_max_absolute_difference_seconds": profile["unix_time_max_absolute_difference_seconds"],
            "merchant_fraud_prefix_count": profile["merchant_fraud_prefix_count"],
        }
        for metric, value in scalar_values.items():
            rows.append({"dataset": name, "metric": metric, "column": "", "value": str(value)})
        for column, dtype in profile["dtypes"].items():
            rows.append({"dataset": name, "metric": "dtype", "column": column, "value": dtype})
        for column, missing in profile["missing"].items():
            rows.append({"dataset": name, "metric": "missing_count", "column": column, "value": str(missing)})
    return rows


def build_feature_cardinality_rows(train: dict[str, Any], test: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    overlap = {row["feature"]: row for row in category_overlap_rows(train, test)}
    for feature in PROPOSED_NUMERICAL:
        stats = train["numeric_stats"][feature]
        recommendation, reason = recommendation_for(feature)
        rows.append(
            {
                "feature": feature,
                "role": "numerical",
                "train_unique_count": "",
                "train_min_frequency": "",
                "train_singleton_count": "",
                "train_cardinality_ratio": "",
                "train_top5": "",
                "test_unique_count": "",
                "train_only_count": "",
                "test_only_count": "",
                "train_min": stats["min"],
                "train_max": stats["max"],
                "train_mean": stats["mean"],
                "train_std": stats["std"],
                "recommendation": recommendation,
                "reason": reason,
            }
        )
    for feature in PROPOSED_CATEGORICAL:
        train_counts = Counter(train["category_counts"][feature])
        test_set = category_sets(test, feature)
        train_set = set(train_counts)
        overlap_row = overlap[feature]
        recommendation, reason = recommendation_for(feature)
        rows.append(
            {
                "feature": feature,
                "role": "categorical",
                "train_unique_count": len(train_set),
                "train_min_frequency": min(train_counts.values()),
                "train_singleton_count": sum(value == 1 for value in train_counts.values()),
                "train_cardinality_ratio": len(train_set) / train["rows"],
                "train_top5": json.dumps(top_categories(train, feature), ensure_ascii=False),
                "test_unique_count": len(test_set),
                "train_only_count": len(train_set - test_set),
                "test_only_count": len(test_set - train_set),
                "train_min": "",
                "train_max": "",
                "train_mean": "",
                "train_std": "",
                "recommendation": recommendation,
                "reason": reason,
            }
        )
    return rows


def build_schema_rows(train: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    derivation = {"age": "derived from trans_date_trans_time and dob at transaction time"}
    for feature in PROPOSED_NUMERICAL:
        recommendation, reason = recommendation_for(feature)
        rows.append(
            {
                "feature": feature,
                "role": "numerical",
                "source_or_derivation": derivation.get(feature, feature),
                "tabdiff_type": "numerical",
                "train_cardinality": "",
                "recommendation": recommendation,
                "reason": reason,
            }
        )
    for feature in PROPOSED_CATEGORICAL:
        recommendation, reason = recommendation_for(feature)
        rows.append(
            {
                "feature": feature,
                "role": "categorical",
                "source_or_derivation": feature,
                "tabdiff_type": "categorical",
                "train_cardinality": len(train["category_counts"][feature]),
                "recommendation": recommendation,
                "reason": reason,
            }
        )
    rows.append(
        {
            "feature": SECRET_COLUMN,
            "role": "target",
            "source_or_derivation": SECRET_COLUMN,
            "tabdiff_type": "categorical target",
            "train_cardinality": 2,
            "recommendation": "유지 권장",
            "reason": "fixed binary target; never use as an input feature.",
        }
    )
    return rows


def build_split_rows(train: dict[str, Any], test: dict[str, Any]) -> list[dict[str, Any]]:
    train_rows = train["rows"]
    holdout_rows = math.ceil(train_rows * 0.10)
    real_train_rows = train_rows - holdout_rows
    fraud_total = int(train["fraud_counts"]["1"])
    fraud_holdout = int(math.floor(fraud_total * 0.10 + 0.5))
    fraud_real_train = fraud_total - fraud_holdout
    overall_ratio = train["fraud_proportion"]
    return [
        {
            "split": "Real Train",
            "source": "fraudTrain.csv",
            "rows": real_train_rows,
            "fraud_count": fraud_real_train,
            "fraud_proportion": fraud_real_train / real_train_rows,
            "status": "proposal only; no split CSV created",
        },
        {
            "split": "Privacy Holdout",
            "source": "fraudTrain.csv",
            "rows": holdout_rows,
            "fraud_count": fraud_holdout,
            "fraud_proportion": fraud_holdout / holdout_rows,
            "status": "proposal only; stratified row split, random_state=42",
        },
        {
            "split": "External Real Test",
            "source": "fraudTest.csv",
            "rows": test["rows"],
            "fraud_count": int(test["fraud_counts"]["1"]),
            "fraud_proportion": test["fraud_proportion"],
            "status": "existing time-based file; not modified",
        },
        {
            "split": "Overall fraudTrain reference",
            "source": "fraudTrain.csv",
            "rows": train_rows,
            "fraud_count": fraud_total,
            "fraud_proportion": overall_ratio,
            "status": "reference for proportional expectation",
        },
    ]


def format_number(value: float, digits: int = 4) -> str:
    return f"{value:.{digits}f}"


def write_notes(
    path: Path,
    train: dict[str, Any],
    test: dict[str, Any],
    overlaps: list[dict[str, Any]],
    cardinality: list[dict[str, Any]],
    split_rows: list[dict[str, Any]],
    cc_overlap: dict[str, Any],
) -> None:
    high = {row["feature"]: row for row in cardinality if row["feature"] in HIGH_CARD_COLUMNS}
    overlap_by_feature = {row["feature"]: row for row in overlaps}
    numerical = [row for row in cardinality if row["role"] == "numerical"]
    numerical_table = "\n".join(
        f"| {row['feature']} | {format_number(float(row['train_min']))} | {format_number(float(row['train_max']))} | {format_number(float(row['train_mean']))} | {format_number(float(row['train_std']))} |"
        for row in numerical
    )
    high_table = "\n".join(
        f"| {feature} | {high[feature]['train_unique_count']} | {high[feature]['train_min_frequency']} | {high[feature]['train_singleton_count']} | {float(high[feature]['train_cardinality_ratio']):.6f} | {high[feature]['recommendation']} |"
        for feature in HIGH_CARD_COLUMNS
    )
    category_table = "\n".join(
        f"| {feature} | {overlap_by_feature[feature]['train_unique']} | {overlap_by_feature[feature]['test_unique']} | {overlap_by_feature[feature]['shared_categories']} | {overlap_by_feature[feature]['train_only_categories']} | {overlap_by_feature[feature]['test_only_categories']} |"
        for feature in OVERLAP_COLUMNS
    )
    split_table = "\n".join(
        f"| {row['split']} | {row['rows']:,} | {row['fraud_count']:,} | {float(row['fraud_proportion']) * 100:.4f}% | {row['status']} |"
        for row in split_rows[:3]
    )
    text = f"""# 2차 실험 데이터 구조 및 protocol 준비

## 범위

이번 단계는 `fraudTrain.csv`와 `fraudTest.csv`의 구조 분석과 향후 schema/split protocol 제안만 수행했다. 원본 파일을 수정하지 않았고, train/privacy/test split CSV를 생성하지 않았다. XGBoost, TabDiff preprocessing/training, synthetic generation, Fidelity/Utility/Privacy metric은 실행하지 않았다.

## 데이터 구조

| Dataset | Rows | Columns | Fraud count | Fraud proportion | Transaction range | Unique cc_num |
|---|---:|---:|---:|---:|---|---:|
| fraudTrain | {train['rows']:,} | {len(train['columns'])} | {train['fraud_counts']['1']:,} | {train['fraud_proportion'] * 100:.6f}% | {train['date_min']} ~ {train['date_max']} | {train['unique_cc_num']:,} |
| fraudTest | {test['rows']:,} | {len(test['columns'])} | {test['fraud_counts']['1']:,} | {test['fraud_proportion'] * 100:.6f}% | {test['date_min']} ~ {test['date_max']} | {test['unique_cc_num']:,} |

두 파일 모두 첫 번째 빈 header column이 pandas에서 `{INDEX_COLUMN}`으로 읽혔고, 값은 각 파일에서 0부터 연속하는 row index였다. 따라서 feature로 사용하지 않는다. 결측치와 index를 제외한 hash 기반 중복 row 검사는 각각 fraudTrain `{train['duplicate_rows_excluding_index_hash']}`건, fraudTest `{test['duplicate_rows_excluding_index_hash']}`건이었다.

`unix_time`은 `trans_date_trans_time`의 Unix seconds와 정확히 일치하지 않았다. 정확히 일치한 row는 fraudTrain {train['unix_time_exact_match_count']:,}/{train['rows']:,}, fraudTest {test['unix_time_exact_match_count']:,}/{test['rows']:,}였다. Signed difference는 fraudTrain에서 {train['unix_time_difference_min_seconds']:,}~{train['unix_time_difference_max_seconds']:,}초의 두 offset, fraudTest에서 {test['unix_time_difference_min_seconds']:,}초의 offset으로 일정했다. 즉 raw datetime과 중복되는 shifted time encoding으로 보이며, baseline schema에서는 `unix_time`을 제외하는 방향을 제안한다.

## Train/Test overlap

| Feature | Train unique | Test unique | Shared | Train-only | Test-only |
|---|---:|---:|---:|---:|---:|
{category_table}

`cc_num`은 train/test 각각 {train['unique_cc_num']:,}/{test['unique_cc_num']:,}개이고, shared card는 {cc_overlap['shared']:,}개다. Shared 비율은 train 기준 {cc_overlap['shared_over_train'] * 100:.4f}%, test 기준 {cc_overlap['shared_over_test'] * 100:.4f}%다. 반복 transaction 구조가 있으므로 row-level 시간 분할 또는 이후 train/privacy row split에서 같은 cardholder가 양쪽에 존재할 수 있다.

## 제외 검토

| Column | 처리 제안 | 이유 |
|---|---|---|
| `{INDEX_COLUMN}` | 제외 | 의미 없는 row index이며 sequential index로 확인됨. |
| `cc_num` | 제외 | card/account direct identifier이자 high-cardinality 식별자. 포함하면 record/card memorization 해석이 오염됨. |
| `first`, `last` | 제외 | 이름 기반 개인정보/identity quasi-identifier. 합성 feature로 사용 시 person-level disclosure 해석이 어려워짐. |
| `street` | 제외 | 주소 기반 quasi-identifier이며 location linkage/privacy attack surface를 키움. |
| `trans_num` | 제외 | transaction-level high-cardinality identifier; 거의 unique record ID 역할. |

원본 column은 삭제하지 않고, 다음 단계에서 생성할 processed experiment data의 schema에서만 제외한다.

## Derived feature 제안

- `transaction_hour`: 0–23 categorical. 시간대의 비선형 관계를 보존하기 위해 categorical로 우선 사용한다.
- `transaction_weekday`: 0–6 categorical. 요일별 pattern을 보존한다.
- `transaction_month`: 1–12 categorical. 계절/월별 pattern을 보존한다.
- `age`: 각 transaction 시점의 `trans_date_trans_time`과 `dob`로 계산한 numerical age를 사용한다. 현재 연도 기준 age를 사용하지 않는다.
- `unix_time`: transaction datetime과 정확히 중복되므로 baseline schema에서 제외한다.

## Proposed feature schema

Numerical: `{', '.join(PROPOSED_NUMERICAL)}`

Categorical: `{', '.join(PROPOSED_CATEGORICAL)}`

Target: `is_fraud`

### Numerical train statistics

| Feature | Min | Max | Mean | Std |
|---|---:|---:|---:|---:|
{numerical_table}

### High-cardinality check

| Feature | Unique | Min frequency | Singleton categories | Cardinality / rows | Recommendation |
|---|---:|---:|---:|---:|---|
{high_table}

`merchant` 값에 `fraud_` prefix가 포함되어도 target 정보로 해석하지 않는다. 이는 merchant name/category string의 일부로만 취급하고 target은 `is_fraud`만 사용한다.

현재 제안은 최종 확정이 아니다. `zip`은 location quasi-identifier와 중복성이 커서 제외 권장, `merchant/city/job`은 cardinality 부담과 rare-category/privacy 영향 때문에 유지 가능하지만 주의 필요로 분류했다. 다음 단계에서 최종 schema를 결정한다.

## Proposed split protocol

`fraudTest.csv` 전체는 시간적으로 뒤의 External Real Test 후보로 유지한다. `fraudTrain.csv` 내부에는 `random_state=42`, `stratify=is_fraud`의 90% Real Train / 10% Privacy Holdout row split을 제안한다. 아래 수치는 비율 기반 예상치이며 실제 split CSV는 아직 생성하지 않았다.

| Split | Rows | Fraud | Fraud proportion | Status |
|---|---:|---:|---:|---|
{split_table}

이 baseline은 record-level memorization/disclosure threat model이다. 동일 `cc_num`의 transaction이 Real Train과 Privacy Holdout 양쪽에 포함될 수 있으므로 person/cardholder-level privacy를 직접 평가하는 split은 아니다. 필요하면 다음 robustness analysis에서 `cc_num` group split을 별도로 검토한다.

## Dataset limitation

이 dataset은 계획 문서의 전제대로 Sparkov 기반 simulated transaction benchmark로 취급한다. 따라서 결과를 실제 금융기관 고객 데이터의 privacy guarantee나 실제 개인 재식별 위험으로 확대 해석하지 않고, statistical fidelity·record-level memorization·disclosure behavior benchmark로 해석한다.

## Decision needed before next step

다음 단계에서 `merchant`, `city`, `zip`, `job` 중 어떤 high-cardinality feature를 최종 TabDiff schema에 남길지 결정해야 한다. 이번 단계에서는 임의로 drop하거나 processed split을 생성하지 않았다.
"""
    path.write_text(text, encoding="utf-8")


def main() -> None:
    args = parse_args()
    train = profile_file("fraudTrain", args.train_path, args.chunk_size)
    test = profile_file("fraudTest", args.test_path, args.chunk_size)

    overlaps = category_overlap_rows(train, test)
    # The accumulator stores category counts for all analysis columns; card IDs
    # are intentionally kept as a set only, so calculate the cross-file overlap
    # in a separate streaming pass with compact string sets.
    train_cc: set[str] = set()
    test_cc: set[str] = set()
    for chunk in pd.read_csv(args.train_path, usecols=["cc_num"], chunksize=args.chunk_size, low_memory=False):
        train_cc.update(str(value) for value in chunk["cc_num"].tolist())
    for chunk in pd.read_csv(args.test_path, usecols=["cc_num"], chunksize=args.chunk_size, low_memory=False):
        test_cc.update(str(value) for value in chunk["cc_num"].tolist())
    shared_cc_set = train_cc & test_cc
    shared_cc_count = len(shared_cc_set)
    cc_overlap = {
        "train_unique": len(train_cc),
        "test_unique": len(test_cc),
        "shared": shared_cc_count,
        "shared_over_train": shared_cc_count / len(train_cc),
        "shared_over_test": shared_cc_count / len(test_cc),
    }

    feature_cardinality = build_feature_cardinality_rows(train, test)
    schema_rows = build_schema_rows(train)
    split_rows = build_split_rows(train, test)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(
        args.output_dir / "dataset_profile.csv",
        ["dataset", "metric", "column", "value"],
        build_dataset_profile_rows([train, test]),
    )
    write_csv(
        args.output_dir / "feature_cardinality.csv",
        [
            "feature", "role", "train_unique_count", "train_min_frequency",
            "train_singleton_count", "train_cardinality_ratio", "train_top5",
            "test_unique_count", "train_only_count", "test_only_count",
            "train_min", "train_max", "train_mean", "train_std",
            "recommendation", "reason",
        ],
        feature_cardinality,
    )
    write_csv(
        args.output_dir / "train_test_category_overlap.csv",
        [
            "feature", "train_unique", "test_unique", "shared_categories",
            "train_only_categories", "test_only_categories", "shared_over_train",
            "shared_over_test",
        ],
        overlaps,
    )
    write_csv(
        args.output_dir / "proposed_feature_schema.csv",
        ["feature", "role", "source_or_derivation", "tabdiff_type", "train_cardinality", "recommendation", "reason"],
        schema_rows,
    )
    write_csv(
        args.output_dir / "proposed_split_summary.csv",
        ["split", "source", "rows", "fraud_count", "fraud_proportion", "status"],
        split_rows,
    )

    train_for_notes = dict(train)
    train_for_notes["category_counts"] = dict(train["category_counts"])
    train_for_notes["category_counts"]["__cc_num__"] = {value: 1 for value in train_cc}
    write_notes(
        args.output_dir / "preparation_notes.md",
        train_for_notes,
        test,
        overlaps,
        feature_cardinality,
        split_rows,
        cc_overlap,
    )

    metadata = {
        "experiment": "credit_fraud_detection_protocol_preparation",
        "python": sys.version,
        "platform": platform.platform(),
        "packages": {"pandas": pd.__version__, "numpy": np.__version__},
        "input_files": {"fraudTrain": str(args.train_path), "fraudTest": str(args.test_path)},
        "output_dir": str(args.output_dir),
        "chunk_size": args.chunk_size,
        "raw_files_modified": False,
        "actual_split_csv_created": False,
        "external_real_test_used_as_analysis_target": False,
        "cc_num_overlap": cc_overlap,
        "profiles": {"fraudTrain": train, "fraudTest": test},
        "proposed_schema": {
            "numerical": PROPOSED_NUMERICAL,
            "categorical": PROPOSED_CATEGORICAL,
            "target": SECRET_COLUMN,
        },
        "proposed_split": {
            "real_train_fraction": 0.90,
            "privacy_holdout_fraction": 0.10,
            "random_state": 42,
            "stratify": SECRET_COLUMN,
            "threat_model": "record-level memorization/disclosure risk",
            "group_split_by_cc_num_performed": False,
        },
        "not_run": [
            "actual train/privacy split CSV creation",
            "XGBoost training",
            "TRTR/TSTR",
            "TabDiff preprocessing/training",
            "synthetic generation",
            "Fidelity evaluation",
            "DCR",
            "Anonymeter",
            "hyperparameter tuning",
        ],
    }
    (args.output_dir / "run_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )

    print("[Train/Test cc_num overlap]")
    print(
        json.dumps(
            {
                "train_unique": len(train_cc),
                "test_unique": len(test_cc),
                "shared": shared_cc_count,
                "shared_over_train": shared_cc_count / len(train_cc),
                "shared_over_test": shared_cc_count / len(test_cc),
            },
            indent=2,
        )
    )
    print("[Train/Test category overlap]")
    for row in overlaps:
        print(row)
    print("[Proposed split summary]")
    for row in split_rows:
        print(row)
    for filename in [
        "dataset_profile.csv",
        "feature_cardinality.csv",
        "train_test_category_overlap.csv",
        "proposed_feature_schema.csv",
        "proposed_split_summary.csv",
        "preparation_notes.md",
        "run_metadata.json",
    ]:
        print(f"[Saved] {args.output_dir / filename}")


if __name__ == "__main__":
    main()
