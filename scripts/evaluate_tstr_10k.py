#!/usr/bin/env python3
"""TSTR evaluation for the credit_fraud_10k TabDiff experiment.

This script reuses the preprocessing, classifier, and fixed-threshold
evaluation functions from train_real_baseline_10k.py.  The model is fit on
the final TabDiff synthetic train data and evaluated once on the external
real test set.  The prior TRTR metrics are treated as a fixed reference and
are not re-fit in this stage.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from train_real_baseline_10k import (
    CATEGORICAL_COLUMNS,
    NUMERICAL_COLUMNS,
    TARGET,
    THRESHOLD,
    class_counts,
    fit_and_evaluate,
    load_csv,
    make_arrays,
    print_dataset_summary,
)


DEFAULT_SYNTHETIC_PATH = Path(
    "data/synthetic/credit_fraud_10k/tabdiff_final_8000.csv"
)
DEFAULT_REAL_TEST_PATH = Path(
    "data/processed/credit_card_fraud_10k/real_test.csv"
)
DEFAULT_OUTPUT_DIR = Path("results/utility/credit_fraud_10k/tstr")

# These are the already completed main TRTR baseline values supplied in the
# experiment record.  They are used as a comparison reference; TRTR is not
# re-fit or re-selected in this stage.
TRTR_REFERENCE = {
    "pr_auc": 0.995833,
    "roc_auc": 0.999932,
    "f1": 0.846154,
    "precision": 1.000000,
    "recall": 0.733333,
    "balanced_accuracy": 0.866667,
    "accuracy": 0.996000,
}
TRTR_CONFUSION_MATRIX = [[985, 0], [4, 11]]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic-path", type=Path, default=DEFAULT_SYNTHETIC_PATH)
    parser.add_argument("--real-test-path", type=Path, default=DEFAULT_REAL_TEST_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def inspect_with_pandas(path: Path, name: str) -> pd.DataFrame:
    frame = pd.read_csv(path)
    print(f"{name} pandas shape: {frame.shape}")
    print(f"{name} columns: {list(frame.columns)}")
    print(f"{name} dtypes:\n{frame.dtypes.to_string()}")
    print(
        f"{name} target distribution: "
        f"{frame[TARGET].value_counts().sort_index().to_dict()}"
    )
    return frame


def metrics_dict(metrics: object) -> dict[str, object]:
    return {
        "pr_auc": float(metrics.pr_auc),
        "roc_auc": float(metrics.roc_auc),
        "f1": float(metrics.f1),
        "precision": float(metrics.precision),
        "recall": float(metrics.recall),
        "balanced_accuracy": float(metrics.balanced_accuracy),
        "accuracy": float(metrics.accuracy),
        "confusion_matrix": metrics.confusion_matrix,
    }


def write_metric_csv(output_dir: Path, tstr_metrics: dict[str, object]) -> None:
    rows = [
        {"metric": metric, "value": tstr_metrics[metric]}
        for metric in [
            "pr_auc",
            "roc_auc",
            "f1",
            "precision",
            "recall",
            "balanced_accuracy",
            "accuracy",
        ]
    ]
    pd.DataFrame(rows).to_csv(output_dir / "tstr_metrics.csv", index=False)


def write_comparison_csv(output_dir: Path, tstr_metrics: dict[str, object]) -> None:
    rows = []
    for metric in [
        "pr_auc",
        "roc_auc",
        "f1",
        "precision",
        "recall",
        "balanced_accuracy",
        "accuracy",
    ]:
        trtr = float(TRTR_REFERENCE[metric])
        tstr = float(tstr_metrics[metric])
        rows.append(
            {
                "metric": metric,
                "trtr": trtr,
                "tstr": tstr,
                "difference_tstr_minus_trtr": tstr - trtr,
                "absolute_difference": abs(tstr - trtr),
            }
        )
    pd.DataFrame(rows).to_csv(output_dir / "trtr_vs_tstr.csv", index=False)


def write_retention_csv(output_dir: Path, tstr_metrics: dict[str, object]) -> None:
    rows = []
    for metric in ["pr_auc", "roc_auc", "f1"]:
        trtr = float(TRTR_REFERENCE[metric])
        tstr = float(tstr_metrics[metric])
        rows.append(
            {
                "metric": metric,
                "trtr": trtr,
                "tstr": tstr,
                "retention_ratio": tstr / trtr if trtr else None,
                "absolute_difference": tstr - trtr,
                "absolute_difference_magnitude": abs(tstr - trtr),
            }
        )
    pd.DataFrame(rows).to_csv(output_dir / "utility_retention.csv", index=False)


def write_confusion_matrix_csv(output_dir: Path, tstr_metrics: dict[str, object]) -> None:
    tstr_matrix = tstr_metrics["confusion_matrix"]
    rows = [
        {
            "evaluation": "TRTR",
            "TN": TRTR_CONFUSION_MATRIX[0][0],
            "FP": TRTR_CONFUSION_MATRIX[0][1],
            "FN": TRTR_CONFUSION_MATRIX[1][0],
            "TP": TRTR_CONFUSION_MATRIX[1][1],
        },
        {
            "evaluation": "TSTR",
            "TN": tstr_matrix[0][0],
            "FP": tstr_matrix[0][1],
            "FN": tstr_matrix[1][0],
            "TP": tstr_matrix[1][1],
        },
    ]
    pd.DataFrame(rows).to_csv(output_dir / "confusion_matrix.csv", index=False)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print("=== TSTR input inspection ===")
    synthetic_frame = inspect_with_pandas(args.synthetic_path, "Synthetic Train")
    real_test_frame = inspect_with_pandas(args.real_test_path, "External Real Test")

    synthetic = load_csv(str(args.synthetic_path), "synthetic_train")
    real_test = load_csv(str(args.real_test_path), "external_real_test")
    print_dataset_summary(synthetic)
    print_dataset_summary(real_test)

    print("=== TSTR configuration ===")
    print("train: final TabDiff synthetic train (8,000 rows)")
    print("test: external real test (1,000 rows), final evaluation only")
    print("privacy_holdout_used: False")
    print("smote_or_oversampling_or_undersampling: False")
    print("hyperparameter_tuning: False")
    print("threshold_tuning: False")
    print(f"target: {TARGET}")
    print(f"numerical_columns: {NUMERICAL_COLUMNS}")
    print(f"categorical_columns: {CATEGORICAL_COLUMNS}")
    print(f"threshold: {THRESHOLD}")
    print("preprocessing: reused train_real_baseline_10k.build_preprocessor")
    print("classifier: reused train_real_baseline_10k.build_classifier(scale_pos_weight=1.0)")
    print()

    train_x, train_y = make_arrays(synthetic)
    test_x, test_y = make_arrays(real_test)
    started = time.perf_counter()
    tstr_result, transformed_feature_count = fit_and_evaluate(
        train_x=train_x,
        train_y=train_y,
        test_x=test_x,
        test_y=test_y,
        scale_pos_weight=1.0,
    )
    elapsed_seconds = time.perf_counter() - started
    tstr_metrics = metrics_dict(tstr_result)

    print("=== TSTR result ===")
    print(f"transformed_feature_count: {transformed_feature_count}")
    print(f"training_and_final_evaluation_seconds: {elapsed_seconds:.6f}")
    print(f"PR-AUC (Average Precision): {tstr_metrics['pr_auc']:.6f}")
    print(f"ROC-AUC: {tstr_metrics['roc_auc']:.6f}")
    print(f"F1: {tstr_metrics['f1']:.6f}")
    print(f"Precision: {tstr_metrics['precision']:.6f}")
    print(f"Recall: {tstr_metrics['recall']:.6f}")
    print(f"Balanced Accuracy: {tstr_metrics['balanced_accuracy']:.6f}")
    print(f"Accuracy: {tstr_metrics['accuracy']:.6f}")
    print(f"Confusion Matrix [[TN, FP], [FN, TP]]: {tstr_metrics['confusion_matrix']}")

    write_metric_csv(args.output_dir, tstr_metrics)
    write_comparison_csv(args.output_dir, tstr_metrics)
    write_retention_csv(args.output_dir, tstr_metrics)
    write_confusion_matrix_csv(args.output_dir, tstr_metrics)

    synthetic_counts = class_counts(synthetic)
    real_test_counts = class_counts(real_test)
    metadata = {
        "synthetic_train_path": str(args.synthetic_path),
        "external_real_test_path": str(args.real_test_path),
        "output_dir": str(args.output_dir),
        "target": TARGET,
        "numerical_columns": NUMERICAL_COLUMNS,
        "categorical_columns": CATEGORICAL_COLUMNS,
        "synthetic_train_rows": len(synthetic.rows),
        "external_real_test_rows": len(real_test.rows),
        "synthetic_train_target_counts": dict(synthetic_counts),
        "external_real_test_target_counts": dict(real_test_counts),
        "synthetic_train_fraud_proportion": synthetic_counts["1"] / len(synthetic.rows),
        "external_real_test_fraud_proportion": real_test_counts["1"] / len(real_test.rows),
        "preprocessing_source": "scripts/train_real_baseline_10k.py",
        "preprocessing": {
            "numerical": "SimpleImputer(strategy='median')",
            "categorical": "SimpleImputer(strategy='most_frequent') + OneHotEncoder(handle_unknown='ignore', sparse_output=False, dtype=float32)",
            "fit_on": "Synthetic Train only",
            "external_real_test_operation": "transform only",
        },
        "classifier": {
            "class": "xgboost.XGBClassifier",
            "n_estimators": 300,
            "max_depth": 4,
            "learning_rate": 0.05,
            "subsample": 0.9,
            "colsample_bytree": 0.9,
            "tree_method": "hist",
            "random_state": 42,
            "n_jobs": 1,
            "scale_pos_weight": 1.0,
            "threshold": THRESHOLD,
            "device": "cpu",
        },
        "trtr_reference": {
            "source": "previous completed TRTR baseline; not refit in this stage",
            "metrics": TRTR_REFERENCE,
            "confusion_matrix": TRTR_CONFUSION_MATRIX,
        },
        "restrictions": {
            "privacy_holdout_used": False,
            "external_real_test_used_for": "final evaluation only",
            "smote": False,
            "oversampling": False,
            "undersampling": False,
            "threshold_tuning": False,
            "hyperparameter_tuning": False,
            "additional_synthetic_generation": False,
            "additional_tabdiff_training": False,
        },
        "elapsed_seconds": elapsed_seconds,
    }
    (args.output_dir / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("=== TRTR vs TSTR ===")
    comparison = pd.read_csv(args.output_dir / "trtr_vs_tstr.csv")
    print(comparison.to_string(index=False))
    print("=== Utility retention ===")
    print(pd.read_csv(args.output_dir / "utility_retention.csv").to_string(index=False))
    print(f"Saved outputs to: {args.output_dir}")


if __name__ == "__main__":
    main()
