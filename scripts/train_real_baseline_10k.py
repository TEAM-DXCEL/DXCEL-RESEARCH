#!/usr/bin/env python3
"""TRTR real-data classification baseline for credit_card_fraud_10k.

The pipeline is deliberately reusable for a later TSTR run:
1. load and validate train/test CSVs;
2. fit preprocessing on train only;
3. transform test without fitting;
4. fit XGBoost and evaluate at a fixed threshold of 0.5.

No privacy holdout, synthetic data, SMOTE, scaling, or hyperparameter search is
used in this stage.
"""

from __future__ import annotations

import argparse
import csv
import os
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier


TRAIN_PATH = "data/processed/credit_card_fraud_10k/real_train.csv"
TEST_PATH = "data/processed/credit_card_fraud_10k/real_test.csv"
TARGET = "is_fraud"
SEED = 42
THRESHOLD = 0.5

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
]
MODEL_COLUMNS = NUMERICAL_COLUMNS + CATEGORICAL_COLUMNS + [TARGET]
OPTIONAL_ID_COLUMNS = ["transaction_id"]


@dataclass
class Dataset:
    name: str
    rows: List[Dict[str, str]]
    columns: List[str]


@dataclass
class Metrics:
    pr_auc: float
    roc_auc: float
    f1: float
    precision: float
    recall: float
    balanced_accuracy: float
    accuracy: float
    confusion_matrix: List[List[int]]


def load_csv(path: str, name: str) -> Dataset:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"{name} file not found: {path}")
    with open(path, "r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"{name} CSV header is missing")
        columns = list(reader.fieldnames)
        rows = list(reader)
    required = set(MODEL_COLUMNS)
    missing_columns = sorted(required - set(columns))
    if missing_columns:
        raise ValueError(f"{name} is missing required columns: {missing_columns}")
    missing_values = {
        column: sum(row.get(column, "") == "" for row in rows)
        for column in MODEL_COLUMNS
    }
    if any(missing_values.values()):
        raise ValueError(f"{name} contains missing values: {missing_values}")
    invalid_labels = sorted({row[TARGET] for row in rows} - {"0", "1"})
    if invalid_labels:
        raise ValueError(f"{name} has invalid {TARGET} values: {invalid_labels}")
    return Dataset(name=name, rows=rows, columns=columns)


def duplicate_rows(dataset: Dataset) -> int:
    keys = [tuple(row[column] for column in dataset.columns) for row in dataset.rows]
    return len(keys) - len(set(keys))


def class_counts(dataset: Dataset) -> Counter:
    return Counter(row[TARGET] for row in dataset.rows)


def rate(count: int, total: int) -> float:
    return count / total if total else 0.0


def print_dataset_summary(dataset: Dataset) -> None:
    counts = class_counts(dataset)
    print(f"{dataset.name}: rows={len(dataset.rows)}, columns={len(dataset.columns)}")
    print(f"  columns: {', '.join(dataset.columns)}")
    print(f"  missing_values: 0")
    print(f"  duplicate_rows: {duplicate_rows(dataset)}")
    print(
        f"  is_fraud: 0={counts['0']} ({rate(counts['0'], len(dataset.rows)):.4%}), "
        f"1={counts['1']} ({rate(counts['1'], len(dataset.rows)):.4%})"
    )


def make_arrays(dataset: Dataset) -> Tuple[np.ndarray, np.ndarray]:
    numeric = [
        [float(row[column]) for column in NUMERICAL_COLUMNS]
        for row in dataset.rows
    ]
    categorical = [
        [row[column] for column in CATEGORICAL_COLUMNS]
        for row in dataset.rows
    ]
    # Keep categorical values as strings while allowing numeric columns to be
    # selected by ColumnTransformer using fixed column positions.
    features = np.asarray(
        [numeric_row + categorical_row for numeric_row, categorical_row in zip(numeric, categorical)],
        dtype=object,
    )
    labels = np.asarray([int(row[TARGET]) for row in dataset.rows], dtype=np.int32)
    return features, labels


def build_preprocessor() -> ColumnTransformer:
    numeric_pipeline = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="median"))]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                    dtype=np.float32,
                ),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numerical", numeric_pipeline, list(range(len(NUMERICAL_COLUMNS)))),
            (
                "categorical",
                categorical_pipeline,
                list(range(len(NUMERICAL_COLUMNS), len(MODEL_COLUMNS) - 1)),
            ),
        ],
        remainder="drop",
    )


def build_classifier(scale_pos_weight: float) -> XGBClassifier:
    return XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        min_child_weight=1,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_lambda=1.0,
        gamma=0.0,
        scale_pos_weight=scale_pos_weight,
        random_state=SEED,
        n_jobs=1,
        tree_method="hist",
        device="cpu",
    )


def evaluate_predictions(y_true: np.ndarray, probabilities: np.ndarray) -> Metrics:
    predictions = (probabilities >= THRESHOLD).astype(np.int32)
    matrix = confusion_matrix(y_true, predictions, labels=[0, 1]).tolist()
    return Metrics(
        pr_auc=average_precision_score(y_true, probabilities),
        roc_auc=roc_auc_score(y_true, probabilities),
        f1=f1_score(y_true, predictions, zero_division=0),
        precision=precision_score(y_true, predictions, zero_division=0),
        recall=recall_score(y_true, predictions, zero_division=0),
        balanced_accuracy=balanced_accuracy_score(y_true, predictions),
        accuracy=accuracy_score(y_true, predictions),
        confusion_matrix=matrix,
    )


def fit_and_evaluate(
    train_x: np.ndarray,
    train_y: np.ndarray,
    test_x: np.ndarray,
    test_y: np.ndarray,
    scale_pos_weight: float,
) -> Tuple[Metrics, int]:
    preprocessor = build_preprocessor()
    train_transformed = preprocessor.fit_transform(train_x, train_y)
    test_transformed = preprocessor.transform(test_x)
    if train_transformed.shape[1] != test_transformed.shape[1]:
        raise AssertionError("Train and test transformed feature counts differ")

    classifier = build_classifier(scale_pos_weight)
    classifier.fit(train_transformed, train_y)
    probabilities = classifier.predict_proba(test_transformed)[:, 1]
    return evaluate_predictions(test_y, probabilities), train_transformed.shape[1]


def print_metrics(label: str, metrics: Metrics, transformed_features: int) -> None:
    print(label)
    print(f"  transformed_feature_count: {transformed_features}")
    print(f"  threshold: {THRESHOLD}")
    print(f"  PR-AUC (Average Precision): {metrics.pr_auc:.6f}")
    print(f"  ROC-AUC: {metrics.roc_auc:.6f}")
    print(f"  F1: {metrics.f1:.6f}")
    print(f"  Precision: {metrics.precision:.6f}")
    print(f"  Recall: {metrics.recall:.6f}")
    print(f"  Balanced Accuracy: {metrics.balanced_accuracy:.6f}")
    print(f"  Accuracy (reference only): {metrics.accuracy:.6f}")
    print(f"  Confusion Matrix [[TN, FP], [FN, TP]]: {metrics.confusion_matrix}")


def run(train: Dataset, test: Dataset, compare_scale_pos_weight: bool) -> None:
    train_x, train_y = make_arrays(train)
    test_x, test_y = make_arrays(test)
    train_counts = class_counts(train)
    imbalance_ratio = train_counts["0"] / train_counts["1"]

    print("[Scope and preprocessing]")
    print("privacy_holdout_used: False")
    print("test_used_for_fit_or_selection: False")
    print("preprocessing_fit_on: real_train only")
    print("preprocessing_applied_to_test: transform only")
    print("categorical_preprocessing: OneHotEncoder(handle_unknown=ignore)")
    print("scaling: not performed")
    print("oversampling_or_smote: not performed")
    print("target_in_features: False")
    print("categorical_reason: one-hot encoding is transparent, handles unseen test categories, and is suitable for this small mixed-type baseline")
    print()

    unweighted_metrics, feature_count = fit_and_evaluate(
        train_x, train_y, test_x, test_y, scale_pos_weight=1.0
    )
    print_metrics("TRTR Baseline (unweighted, scale_pos_weight=1.0)", unweighted_metrics, feature_count)

    if compare_scale_pos_weight:
        weighted_metrics, weighted_feature_count = fit_and_evaluate(
            train_x, train_y, test_x, test_y, scale_pos_weight=imbalance_ratio
        )
        print()
        print(
            f"TRTR Baseline (class-weighted comparison, scale_pos_weight={imbalance_ratio:.6f})"
        )
        print_metrics("  metrics", weighted_metrics, weighted_feature_count)
        print("  note: original training rows were unchanged; only the XGBoost positive-class loss weight changed")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--compare-scale-pos-weight",
        action="store_true",
        help="Run a separate imbalance-aware comparison; never mixed with the unweighted result.",
    )
    args = parser.parse_args()

    train = load_csv(TRAIN_PATH, "real_train")
    test = load_csv(TEST_PATH, "real_test")

    print("[Input validation]")
    print_dataset_summary(train)
    print_dataset_summary(test)
    print(f"random_seed: {SEED}")
    print(f"target: {TARGET}")
    print(f"excluded_id_columns: {', '.join(OPTIONAL_ID_COLUMNS)}")
    print(f"numerical_columns: {', '.join(NUMERICAL_COLUMNS)}")
    print(f"categorical_columns: {', '.join(CATEGORICAL_COLUMNS)}")
    print()

    run(train, test, compare_scale_pos_weight=args.compare_scale_pos_weight)
    print()
    print("[Scope guard]")
    print("tabdiff_installation_or_training: not performed")
    print("synthetic_data_generation: not performed")
    print("hyperparameter_search_or_test_threshold_tuning: not performed")


if __name__ == "__main__":
    main()
