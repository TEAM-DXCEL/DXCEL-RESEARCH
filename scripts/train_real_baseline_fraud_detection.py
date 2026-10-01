#!/usr/bin/env python3
"""TRTR baseline for the processed fraud_detection dataset.

This stage trains one fixed, unweighted XGBoost classifier on Real Train and
evaluates it once on the untouched External Real Test.  Preprocessing is fit
on Real Train only.  The implementation keeps OneHotEncoder output sparse so
the large second-experiment dataset is not materialized as a dense matrix.

No privacy holdout, TabDiff, synthetic data, resampling, class weighting,
hyperparameter search, or threshold tuning is performed.
"""

from __future__ import annotations

import argparse
import gc
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.compose import ColumnTransformer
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
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier


TRAIN_PATH = Path("data/processed/fraud_detection/real_train.csv")
TEST_PATH = Path("data/processed/fraud_detection/real_test.csv")
DEFAULT_OUTPUT_DIR = Path("results/utility/fraud_detection/trtr")

TARGET = "is_fraud"
SEED = 42
THRESHOLD = 0.5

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
FEATURE_COLUMNS = NUMERICAL_COLUMNS + CATEGORICAL_COLUMNS
MODEL_COLUMNS = FEATURE_COLUMNS + [TARGET]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-path", type=Path, default=TRAIN_PATH)
    parser.add_argument("--test-path", type=Path, default=TEST_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--save-predictions", action="store_true",
                        help="Also write row-level External Test predictions (test_predictions.csv).")
    return parser.parse_args()


def validate_input_frame(frame: pd.DataFrame, name: str) -> tuple[pd.DataFrame, np.ndarray]:
    if list(frame.columns) != MODEL_COLUMNS:
        raise ValueError(
            f"{name} columns differ from the required order. "
            f"Expected {MODEL_COLUMNS}, got {list(frame.columns)}"
        )
    missing = frame.isna().sum()
    missing = {column: int(value) for column, value in missing.items() if value}
    if missing:
        raise ValueError(f"{name} contains missing values: {missing}")
    target = pd.to_numeric(frame[TARGET], errors="coerce")
    if target.isna().any() or not target.isin([0, 1]).all():
        raise ValueError(f"{name}.{TARGET} must contain only 0/1")
    labels = target.to_numpy(dtype=np.int8)
    return frame, labels


def class_summary(labels: np.ndarray) -> dict[str, Any]:
    counts = np.bincount(labels.astype(np.int8), minlength=2)
    return {
        "rows": int(labels.size),
        "normal_count": int(counts[0]),
        "fraud_count": int(counts[1]),
        "fraud_ratio": float(counts[1] / labels.size),
    }


def category_unseen_counts(train_x: pd.DataFrame, test_x: pd.DataFrame) -> dict[str, int]:
    result: dict[str, int] = {}
    for column in CATEGORICAL_COLUMNS:
        train_values = set(train_x[column].astype(str).unique().tolist())
        test_values = set(test_x[column].astype(str).unique().tolist())
        result[column] = len(test_values - train_values)
    return result


def build_preprocessor() -> ColumnTransformer:
    # Numerical columns are passed through without scaling or imputation.
    # The explicit sparse_threshold keeps the combined result sparse.
    return ColumnTransformer(
        transformers=[
            ("numerical", "passthrough", NUMERICAL_COLUMNS),
            (
                "categorical",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=True,
                    dtype=np.float32,
                ),
                CATEGORICAL_COLUMNS,
            ),
        ],
        remainder="drop",
        sparse_threshold=1.0,
        verbose_feature_names_out=False,
    )


def build_classifier(n_jobs: int) -> XGBClassifier:
    return XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        tree_method="hist",
        random_state=SEED,
        n_jobs=n_jobs,
        scale_pos_weight=1.0,
        device="cpu",
    )


def evaluate_predictions(y_true: np.ndarray, probabilities: np.ndarray) -> dict[str, Any]:
    predictions = (probabilities >= THRESHOLD).astype(np.int8)
    matrix = confusion_matrix(y_true, predictions, labels=[0, 1]).astype(int)
    return {
        "PR-AUC (Average Precision)": float(average_precision_score(y_true, probabilities)),
        "ROC-AUC": float(roc_auc_score(y_true, probabilities)),
        "F1": float(f1_score(y_true, predictions, zero_division=0)),
        "Precision": float(precision_score(y_true, predictions, zero_division=0)),
        "Recall": float(recall_score(y_true, predictions, zero_division=0)),
        "Balanced Accuracy": float(balanced_accuracy_score(y_true, predictions)),
        "Accuracy": float(accuracy_score(y_true, predictions)),
        "true_negative": int(matrix[0, 0]),
        "false_positive": int(matrix[0, 1]),
        "false_negative": int(matrix[1, 0]),
        "true_positive": int(matrix[1, 1]),
    }


def probability_summary(probabilities: np.ndarray, predictions: np.ndarray) -> pd.DataFrame:
    quantiles = np.quantile(probabilities, [0.0, 0.01, 0.25, 0.5, 0.75, 0.99, 1.0])
    rows = [
        {"statistic": "count", "value": float(probabilities.size)},
        {"statistic": "mean", "value": float(np.mean(probabilities))},
        {"statistic": "std", "value": float(np.std(probabilities))},
        {"statistic": "min", "value": float(quantiles[0])},
        {"statistic": "q01", "value": float(quantiles[1])},
        {"statistic": "q25", "value": float(quantiles[2])},
        {"statistic": "median", "value": float(quantiles[3])},
        {"statistic": "q75", "value": float(quantiles[4])},
        {"statistic": "q99", "value": float(quantiles[5])},
        {"statistic": "max", "value": float(quantiles[6])},
        {"statistic": "predicted_positive_at_threshold_0.5", "value": float(predictions.sum())},
        {"statistic": "predicted_positive_ratio_at_threshold_0.5", "value": float(predictions.mean())},
    ]
    return pd.DataFrame(rows)


def save_test_predictions(output_dir: Path, labels: np.ndarray, probabilities: np.ndarray) -> None:
    """Row-level External Test predictions; test_row is the row position in the test CSV."""
    pd.DataFrame({
        "test_row": np.arange(len(labels)), TARGET: labels, "probability": probabilities,
        "prediction": (probabilities >= THRESHOLD).astype(np.int8),
    }).to_csv(output_dir / "test_predictions.csv", index=False)


def jsonable(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    return value


def write_outputs(
    output_dir: Path,
    metrics: dict[str, Any],
    train_summary: dict[str, Any],
    test_summary: dict[str, Any],
    preprocessing_summary: dict[str, Any],
    probabilities: np.ndarray,
    predictions: np.ndarray,
    metadata: dict[str, Any],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [{"metric": name, "value": value} for name, value in metrics.items() if name not in {
            "true_negative", "false_positive", "false_negative", "true_positive"
        }]
    ).to_csv(output_dir / "trtr_metrics.csv", index=False)
    pd.DataFrame(
        [
            {"actual": "normal", "predicted": "normal", "count": metrics["true_negative"]},
            {"actual": "normal", "predicted": "fraud", "count": metrics["false_positive"]},
            {"actual": "fraud", "predicted": "normal", "count": metrics["false_negative"]},
            {"actual": "fraud", "predicted": "fraud", "count": metrics["true_positive"]},
        ]
    ).to_csv(output_dir / "confusion_matrix.csv", index=False)

    preprocessing_rows = []
    for key, value in preprocessing_summary.items():
        preprocessing_rows.append({"item": key, "value": json.dumps(jsonable(value), ensure_ascii=False)})
    pd.DataFrame(preprocessing_rows).to_csv(output_dir / "preprocessing_summary.csv", index=False)
    probability_summary(probabilities, predictions).to_csv(
        output_dir / "prediction_probability_summary.csv", index=False
    )

    metadata["train_summary"] = train_summary
    metadata["test_summary"] = test_summary
    metadata["metrics"] = metrics
    (output_dir / "run_metadata.json").write_text(
        json.dumps(jsonable(metadata), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    args = parse_args()
    if args.n_jobs <= 0:
        raise ValueError("--n-jobs must be positive")
    if not args.train_path.exists():
        raise FileNotFoundError(f"Real Train not found: {args.train_path}")
    if not args.test_path.exists():
        raise FileNotFoundError(f"External Real Test not found: {args.test_path}")

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    started_at = datetime.now(timezone.utc)
    started_monotonic = time.monotonic()
    print("[Scope]")
    print("experiment: TRTR (Train Real, Test Real)")
    print("privacy_holdout_used: False")
    print("test_used_for_fit_or_selection: False")
    print("tabdiff_or_synthetic_data_used: False")
    print("resampling_or_class_weighting: False")
    print()

    print("[Loading Real Train]")
    train_frame = pd.read_csv(args.train_path, usecols=MODEL_COLUMNS)
    train_frame, train_y = validate_input_frame(train_frame, "real_train")
    train_summary = class_summary(train_y)
    print(train_summary)
    train_x = train_frame.drop(columns=[TARGET])
    print(f"train feature memory: {train_x.memory_usage(deep=True).sum() / 1024**2:.2f} MiB")
    print()

    print("[Fitting preprocessing on Real Train only]")
    preprocessor = build_preprocessor()
    prep_started = time.monotonic()
    train_encoded = preprocessor.fit_transform(train_x, train_y)
    prep_seconds = time.monotonic() - prep_started
    train_feature_count = int(train_encoded.shape[1])
    train_is_sparse = bool(hasattr(train_encoded, "tocsr"))
    print(f"encoded train shape: {train_encoded.shape}")
    print(f"encoded train sparse: {train_is_sparse}")
    print(f"encoded feature count: {train_feature_count}")
    print(f"preprocessing fit/transform seconds: {prep_seconds:.3f}")
    print()

    # The raw training frame is no longer needed after the train matrix and
    # category vocabulary have been fitted.
    del train_frame, train_x
    gc.collect()

    print("[Loading and transforming External Real Test]")
    test_frame = pd.read_csv(args.test_path, usecols=MODEL_COLUMNS)
    test_frame, test_y = validate_input_frame(test_frame, "real_test")
    test_summary = class_summary(test_y)
    test_x = test_frame.drop(columns=[TARGET])
    # The preprocessor's fitted OneHotEncoder is the authoritative vocabulary.
    encoder = preprocessor.named_transformers_["categorical"]
    unseen_counts = {
        column: int(
            len(
                set(test_x[column].astype(str).unique().tolist())
                - set(map(str, categories.tolist()))
            )
        )
        for column, categories in zip(CATEGORICAL_COLUMNS, encoder.categories_)
    }
    test_encoded = preprocessor.transform(test_x)
    if train_encoded.shape[1] != test_encoded.shape[1]:
        raise AssertionError("Encoded train/test feature counts differ")
    test_is_sparse = bool(hasattr(test_encoded, "tocsr"))
    print(test_summary)
    print(f"unseen categories handled by ignore: {unseen_counts}")
    print(f"encoded test shape: {test_encoded.shape}")
    print(f"encoded test sparse: {test_is_sparse}")
    print()

    print("[Training fixed XGBoost classifier]")
    model = build_classifier(args.n_jobs)
    print(model.get_params())
    fit_started = time.monotonic()
    model.fit(train_encoded, train_y)
    fit_seconds = time.monotonic() - fit_started
    print(f"model fit seconds: {fit_seconds:.3f}")

    print("[Final evaluation on External Real Test]")
    eval_started = time.monotonic()
    probabilities = model.predict_proba(test_encoded)[:, 1]
    predictions = (probabilities >= THRESHOLD).astype(np.int8)
    metrics = evaluate_predictions(test_y, probabilities)
    eval_seconds = time.monotonic() - eval_started
    for key, value in metrics.items():
        print(f"{key}: {value}")
    print(f"threshold: {THRESHOLD}")
    print(f"evaluation seconds: {eval_seconds:.3f}")
    if args.save_predictions:
        save_test_predictions(output_dir, test_y, probabilities)

    elapsed_seconds = time.monotonic() - started_monotonic
    preprocessing_summary = {
        "numerical_columns": NUMERICAL_COLUMNS,
        "categorical_columns": CATEGORICAL_COLUMNS,
        "target_excluded_from_features": TARGET not in FEATURE_COLUMNS,
        "numerical_transform": "passthrough; no scaling or imputation",
        "categorical_transform": "OneHotEncoder(handle_unknown=ignore, sparse_output=True)",
        "preprocessing_fit_dataset": "real_train only",
        "test_operation": "transform only",
        "encoded_train_shape": list(train_encoded.shape),
        "encoded_test_shape": list(test_encoded.shape),
        "encoded_feature_count": train_feature_count,
        "encoded_train_sparse": train_is_sparse,
        "encoded_test_sparse": test_is_sparse,
        "unseen_test_category_counts": unseen_counts,
        "preprocessing_seconds": prep_seconds,
    }
    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "started_at_utc": started_at.isoformat(),
        "script": str(Path(__file__).resolve()),
        "command": " ".join(sys.argv),
        "python_version": sys.version,
        "platform": platform.platform(),
        "package_versions": {
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
            "xgboost": xgboost.__version__,
        },
        "input_paths": {
            "real_train": str(args.train_path),
            "external_real_test": str(args.test_path),
            "privacy_holdout": "not read or used",
        },
        "seed": SEED,
        "threshold": THRESHOLD,
        "model_parameters": {
            "objective": "binary:logistic",
            "eval_metric": "logloss",
            "n_estimators": 300,
            "max_depth": 4,
            "learning_rate": 0.05,
            "subsample": 0.9,
            "colsample_bytree": 0.9,
            "tree_method": "hist",
            "device": "cpu",
            "random_state": SEED,
            "n_jobs": args.n_jobs,
            "scale_pos_weight": 1.0,
        },
        "preprocessing": preprocessing_summary,
        "timing_seconds": {
            "preprocessing": prep_seconds,
            "model_fit": fit_seconds,
            "evaluation": eval_seconds,
            "total": elapsed_seconds,
        },
        "not_performed": [
            "privacy holdout use",
            "TabDiff preprocessing/training",
            "synthetic generation",
            "Fidelity, TSTR, DCR, Anonymeter",
            "hyperparameter tuning",
            "threshold tuning",
            "SMOTE/oversampling/undersampling",
            "weighted XGBoost comparison",
        ],
    }
    write_outputs(
        output_dir=output_dir,
        metrics=metrics,
        train_summary=train_summary,
        test_summary=test_summary,
        preprocessing_summary=preprocessing_summary,
        probabilities=probabilities,
        predictions=predictions,
        metadata=metadata,
    )
    print()
    print(f"Created results under: {output_dir}")
    print(f"total seconds: {elapsed_seconds:.3f}")


if __name__ == "__main__":
    main()
