#!/usr/bin/env python3
"""TSTR utility evaluation for the fraud_detection dataset.

Train one fixed, unweighted XGBoost classifier on the raw TabDiff synthetic
train data and evaluate it once on the untouched External Real Test.  The
preprocessing and classifier are reused from the TRTR baseline module.

This script deliberately does not use the Privacy Holdout, resample either
class, calibrate fraud prevalence, tune a threshold, or tune hyperparameters.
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

from train_real_baseline_fraud_detection import (
    CATEGORICAL_COLUMNS,
    FEATURE_COLUMNS,
    MODEL_COLUMNS,
    NUMERICAL_COLUMNS,
    SEED,
    TARGET,
    THRESHOLD,
    build_classifier,
    build_preprocessor,
    class_summary,
    evaluate_predictions,
    probability_summary,
    save_test_predictions,
    validate_input_frame,
)


SYNTHETIC_TRAIN_PATH = Path(
    "data/synthetic/fraud_detection/tabdiff_final_1167007.csv"
)
EXTERNAL_TEST_PATH = Path("data/processed/fraud_detection/real_test.csv")
DEFAULT_OUTPUT_DIR = Path("results/utility/fraud_detection/tstr")

TRTR_METRICS = {
    "PR-AUC (Average Precision)": 0.801597,
    "ROC-AUC": 0.993420,
    "F1": 0.742692,
    "Precision": 0.853511,
    "Recall": 0.657343,
    "Balanced Accuracy": 0.828453,
    "Accuracy": 0.998242,
    "true_negative": 553332,
    "false_positive": 242,
    "false_negative": 735,
    "true_positive": 1410,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic-train-path", type=Path, default=SYNTHETIC_TRAIN_PATH)
    parser.add_argument("--external-test-path", type=Path, default=EXTERNAL_TEST_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--save-predictions", action="store_true",
                        help="Also write row-level External Test predictions (test_predictions.csv).")
    return parser.parse_args()


def validate_schema_and_frame(path: Path, name: str) -> tuple[pd.DataFrame, np.ndarray]:
    frame = pd.read_csv(path, usecols=MODEL_COLUMNS)
    return validate_input_frame(frame, name)


def metric_comparison(tstr_metrics: dict[str, Any]) -> pd.DataFrame:
    rows = []
    metric_names = [
        "PR-AUC (Average Precision)",
        "ROC-AUC",
        "F1",
        "Precision",
        "Recall",
        "Balanced Accuracy",
        "Accuracy",
    ]
    for metric in metric_names:
        trtr = float(TRTR_METRICS[metric])
        tstr = float(tstr_metrics[metric])
        rows.append(
            {
                "metric": metric,
                "TRTR": trtr,
                "TSTR": tstr,
                "difference_TSTR_minus_TRTR": tstr - trtr,
                "retention_TSTR_over_TRTR": tstr / trtr if trtr else np.nan,
            }
        )
    return pd.DataFrame(rows)


def confusion_comparison(tstr_metrics: dict[str, Any]) -> pd.DataFrame:
    labels = [
        ("TN", "true_negative"),
        ("FP", "false_positive"),
        ("FN", "false_negative"),
        ("TP", "true_positive"),
    ]
    rows = []
    for label, key in labels:
        trtr = int(TRTR_METRICS[key])
        tstr = int(tstr_metrics[key])
        rows.append(
            {
                "cell": label,
                "TRTR": trtr,
                "TSTR": tstr,
                "difference_TSTR_minus_TRTR": tstr - trtr,
            }
        )
    return pd.DataFrame(rows)


def group_probability_summary(
    probabilities: np.ndarray, labels: np.ndarray, group_value: int, group_name: str
) -> pd.DataFrame:
    group_probabilities = probabilities[labels == group_value]
    summary = probability_summary(
        group_probabilities,
        (group_probabilities >= THRESHOLD).astype(np.int8),
    )
    summary.insert(0, "group", group_name)
    return summary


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


def main() -> None:
    args = parse_args()
    if args.n_jobs <= 0:
        raise ValueError("--n-jobs must be positive")
    if not args.synthetic_train_path.exists():
        raise FileNotFoundError(f"Synthetic Train not found: {args.synthetic_train_path}")
    if not args.external_test_path.exists():
        raise FileNotFoundError(f"External Real Test not found: {args.external_test_path}")

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    started_at = datetime.now(timezone.utc)
    started_monotonic = time.monotonic()
    print("[Scope]", flush=True)
    print("experiment: TSTR (Train Synthetic, Test Real)", flush=True)
    print("privacy_holdout_used: False", flush=True)
    print("external_real_test_used_for: final evaluation only", flush=True)
    print("resampling_or_class_weighting: False", flush=True)
    print("fraud_prevalence_correction: False", flush=True)
    print("threshold_tuning: False; threshold=0.5", flush=True)
    print("gpu_used: False; XGBoost device=cpu", flush=True)
    print(flush=True)

    print("[Loading raw Synthetic Train]", flush=True)
    synthetic_frame, synthetic_y = validate_schema_and_frame(
        args.synthetic_train_path, "synthetic_train"
    )
    synthetic_summary = class_summary(synthetic_y)
    print(synthetic_summary, flush=True)
    synthetic_x = synthetic_frame.drop(columns=[TARGET])
    print(
        f"synthetic raw feature memory: {synthetic_x.memory_usage(deep=True).sum() / 1024**2:.2f} MiB",
        flush=True,
    )
    print(flush=True)

    print("[Fitting preprocessing on Synthetic Train only]", flush=True)
    preprocessor = build_preprocessor()
    prep_started = time.monotonic()
    train_encoded = preprocessor.fit_transform(synthetic_x, synthetic_y)
    prep_seconds = time.monotonic() - prep_started
    train_feature_count = int(train_encoded.shape[1])
    train_is_sparse = bool(hasattr(train_encoded, "tocsr"))
    print(f"encoded train shape: {train_encoded.shape}", flush=True)
    print(f"encoded train sparse: {train_is_sparse}", flush=True)
    print(f"encoded feature count: {train_feature_count}", flush=True)
    print(f"preprocessing fit/transform seconds: {prep_seconds:.3f}", flush=True)
    print(flush=True)

    encoder = preprocessor.named_transformers_["categorical"]
    del synthetic_frame, synthetic_x
    gc.collect()

    print("[Loading and transforming External Real Test]", flush=True)
    test_frame, test_y = validate_schema_and_frame(args.external_test_path, "real_test")
    test_summary = class_summary(test_y)
    test_x = test_frame.drop(columns=[TARGET])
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
    print(test_summary, flush=True)
    print(f"unseen categories handled by ignore: {unseen_counts}", flush=True)
    print(f"encoded test shape: {test_encoded.shape}", flush=True)
    print(f"encoded test sparse: {test_is_sparse}", flush=True)
    print(flush=True)

    print("[Training fixed XGBoost classifier on raw Synthetic Train]", flush=True)
    model = build_classifier(args.n_jobs)
    print(model.get_params(), flush=True)
    fit_started = time.monotonic()
    model.fit(train_encoded, synthetic_y)
    fit_seconds = time.monotonic() - fit_started
    print(f"model fit seconds: {fit_seconds:.3f}", flush=True)

    print("[Final evaluation on External Real Test]", flush=True)
    eval_started = time.monotonic()
    probabilities = model.predict_proba(test_encoded)[:, 1]
    predictions = (probabilities >= THRESHOLD).astype(np.int8)
    tstr_metrics = evaluate_predictions(test_y, probabilities)
    eval_seconds = time.monotonic() - eval_started
    for key, value in tstr_metrics.items():
        print(f"{key}: {value}", flush=True)
    print(f"threshold: {THRESHOLD}", flush=True)
    print(f"evaluation seconds: {eval_seconds:.3f}", flush=True)
    if args.save_predictions:
        save_test_predictions(output_dir, test_y, probabilities)

    comparison = metric_comparison(tstr_metrics)
    confusion_delta = confusion_comparison(tstr_metrics)
    probability_rows = pd.concat(
        [
            group_probability_summary(probabilities, test_y, 1, "real_fraud"),
            group_probability_summary(probabilities, test_y, 0, "real_normal"),
        ],
        ignore_index=True,
    )

    preprocessing_summary = {
        "numerical_columns": NUMERICAL_COLUMNS,
        "categorical_columns": CATEGORICAL_COLUMNS,
        "target_excluded_from_features": TARGET not in FEATURE_COLUMNS,
        "numerical_transform": "passthrough; no scaling or imputation",
        "categorical_transform": "OneHotEncoder(handle_unknown=ignore, sparse_output=True)",
        "preprocessing_fit_dataset": "synthetic_train only",
        "test_operation": "external_real_test transform only",
        "encoded_train_shape": list(train_encoded.shape),
        "encoded_test_shape": list(test_encoded.shape),
        "encoded_feature_count": train_feature_count,
        "encoded_train_sparse": train_is_sparse,
        "encoded_test_sparse": test_is_sparse,
        "unseen_test_category_counts": unseen_counts,
        "preprocessing_seconds": prep_seconds,
    }
    elapsed_seconds = time.monotonic() - started_monotonic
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
            "scikit_learn": __import__("sklearn").__version__,
            "xgboost": __import__("xgboost").__version__,
        },
        "input_paths": {
            "synthetic_train": str(args.synthetic_train_path),
            "external_real_test": str(args.external_test_path),
            "privacy_holdout": "not read or used",
        },
        "seed": SEED,
        "threshold": THRESHOLD,
        "trtr_reference_metrics": TRTR_METRICS,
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
            "fraud prevalence correction",
            "synthetic resampling",
            "class weighting",
            "SMOTE/oversampling/undersampling",
            "hyperparameter tuning",
            "threshold tuning",
            "DCR/Anonymeter",
            "additional fidelity analysis",
            "additional synthetic generation",
        ],
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [{"metric": name, "value": value} for name, value in tstr_metrics.items()
         if name not in {"true_negative", "false_positive", "false_negative", "true_positive"}]
    ).to_csv(output_dir / "tstr_metrics.csv", index=False)
    comparison.to_csv(output_dir / "trtr_vs_tstr.csv", index=False)
    pd.DataFrame(
        [
            {"actual": "normal", "predicted": "normal", "count": tstr_metrics["true_negative"]},
            {"actual": "normal", "predicted": "fraud", "count": tstr_metrics["false_positive"]},
            {"actual": "fraud", "predicted": "normal", "count": tstr_metrics["false_negative"]},
            {"actual": "fraud", "predicted": "fraud", "count": tstr_metrics["true_positive"]},
        ]
    ).to_csv(output_dir / "confusion_matrix.csv", index=False)
    confusion_delta.to_csv(output_dir / "confusion_matrix_comparison.csv", index=False)
    probability_rows.to_csv(output_dir / "probability_summary.csv", index=False)
    pd.DataFrame(
        [{"item": key, "value": json.dumps(jsonable(value), ensure_ascii=False)}
         for key, value in preprocessing_summary.items()]
    ).to_csv(output_dir / "preprocessing_summary.csv", index=False)
    metadata["synthetic_train_summary"] = class_summary(synthetic_y) if "synthetic_y" in locals() else None
    metadata["external_real_test_summary"] = test_summary
    metadata["tstr_metrics"] = tstr_metrics
    metadata["comparison"] = comparison.to_dict(orient="records")
    metadata["confusion_matrix_comparison"] = confusion_delta.to_dict(orient="records")
    (output_dir / "run_metadata.json").write_text(
        json.dumps(jsonable(metadata), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(flush=True)
    print(f"Created results under: {output_dir}", flush=True)
    print(f"total seconds: {elapsed_seconds:.3f}", flush=True)


if __name__ == "__main__":
    main()
