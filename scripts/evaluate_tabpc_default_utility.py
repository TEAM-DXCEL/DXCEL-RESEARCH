"""TRTR/TSTR utility for main TabPC / UCI Default, per EVALUATION_PROTOCOL.md.

Only fixed Real Train, final Synthetic Train, and External Real Test are read.
No validation or privacy holdout, resampling, or test-based tuning is performed.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, accuracy_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier


ROOT = Path(__file__).resolve().parents[1]
REAL_TRAIN = ROOT / "data/processed/default_credit/train.csv"
SYNTHETIC_TRAIN = ROOT / "data/synthetic/default_credit/tabpc_main_best_24300.csv"
REAL_TEST = ROOT / "data/processed/default_credit/test.csv"
SCHEMA = ROOT / "data/processed/default_credit/tabpc_schema.json"
OUT = ROOT / "results/utility/default_credit/tabpc_main"
SEED = 42
THRESHOLD = 0.5
SETTINGS = {"n_estimators": 300, "max_depth": 4, "learning_rate": 0.05,
            "subsample": 0.9, "colsample_bytree": 0.9, "tree_method": "hist",
            "random_state": SEED, "n_jobs": 1, "eval_metric": "logloss",
            "objective": "binary:logistic", "scale_pos_weight": 1.0}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def check_frame(frame: pd.DataFrame, name: str, rows: int, columns: list[str], num: list[str], target: str) -> None:
    if frame.shape != (rows, len(columns)) or frame.columns.tolist() != columns:
        raise ValueError(f"{name} schema/shape mismatch: {frame.shape}, {frame.columns.tolist()}")
    if frame.isna().any().any() or not np.isfinite(frame[num].to_numpy(dtype=float)).all():
        raise ValueError(f"{name} contains missing/nonfinite values")
    if set(frame[target].unique().tolist()) != {0, 1}:
        raise ValueError(f"{name} target is not binary 0/1")


def make_pipeline(num: list[str], cat: list[str]) -> Pipeline:
    processor = ColumnTransformer([
        ("numerical", "passthrough", num),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), cat),
    ])
    return Pipeline([("preprocessor", processor), ("classifier", XGBClassifier(**SETTINGS))])


def evaluate(name: str, train: pd.DataFrame, test: pd.DataFrame,
             features: list[str], num: list[str], cat: list[str], target: str) -> tuple[dict, np.ndarray, np.ndarray]:
    pipeline = make_pipeline(num, cat)
    started = time.perf_counter()
    pipeline.fit(train[features], train[target].astype(int))
    fit_seconds = time.perf_counter() - started
    probabilities = pipeline.predict_proba(test[features])[:, 1]
    predicted = (probabilities >= THRESHOLD).astype(int)
    truth = test[target].to_numpy(dtype=int)
    results = {
        "experiment": name,
        "train_rows": len(train),
        "test_rows": len(test),
        "train_class_0": int((train[target] == 0).sum()),
        "train_class_1": int((train[target] == 1).sum()),
        "test_class_0": int((test[target] == 0).sum()),
        "test_class_1": int((test[target] == 1).sum()),
        "pr_auc": float(average_precision_score(truth, probabilities)),
        "roc_auc": float(roc_auc_score(truth, probabilities)),
        "f1": float(f1_score(truth, predicted, zero_division=0)),
        "precision": float(precision_score(truth, predicted, zero_division=0)),
        "recall": float(recall_score(truth, predicted, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(truth, predicted)),
        "accuracy": float(accuracy_score(truth, predicted)),
        "confusion_matrix": confusion_matrix(truth, predicted, labels=[0, 1]).tolist(),
        "fit_seconds": fit_seconds,
    }
    return results, probabilities, predicted


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    status_path = OUT / "status.json"
    try:
        write_json(status_path, {"stage": "checking_inputs"})
        schema = json.loads(SCHEMA.read_text())
        columns = schema["column_order"]
        num = schema["numerical_columns"]
        cat = schema["categorical_columns"]
        target = schema["target_column"]
        features = [column for column in columns if column != target]
        real_train = pd.read_csv(REAL_TRAIN)
        synthetic_train = pd.read_csv(SYNTHETIC_TRAIN)
        real_test = pd.read_csv(REAL_TEST)
        for name, frame, expected in (("Real Train", real_train, 24300),
                                      ("Synthetic Train", synthetic_train, 24300),
                                      ("External Real Test", real_test, 3000)):
            check_frame(frame, name, expected, columns, num, target)
            print(f"{name}: shape={frame.shape}, target={frame[target].value_counts().sort_index().to_dict()}", flush=True)
        write_json(status_path, {"stage": "training_TRTR"})
        trtr, prob_real, pred_real = evaluate("TRTR", real_train, real_test, features, num, cat, target)
        print("TRTR", json.dumps(trtr), flush=True)
        write_json(status_path, {"stage": "training_TSTR", "trtr": trtr})
        tstr, prob_syn, pred_syn = evaluate("TSTR", synthetic_train, real_test, features, num, cat, target)
        print("TSTR", json.dumps(tstr), flush=True)
        metrics = ["pr_auc", "roc_auc", "f1", "precision", "recall", "balanced_accuracy", "accuracy"]
        comparison = pd.DataFrame([{"metric": metric, "trtr": trtr[metric], "tstr": tstr[metric],
                                    "tstr_minus_trtr": tstr[metric] - trtr[metric],
                                    "retention_percent": 100 * tstr[metric] / trtr[metric] if trtr[metric] else np.nan}
                                   for metric in metrics])
        comparison.to_csv(OUT / "trtr_vs_tstr.csv", index=False)
        pd.DataFrame([trtr, tstr]).drop(columns="confusion_matrix").to_csv(OUT / "metrics.csv", index=False)
        pd.DataFrame({"real_test_target": real_test[target].astype(int),
                      "trtr_fraud_probability": prob_real, "trtr_prediction": pred_real,
                      "tstr_fraud_probability": prob_syn, "tstr_prediction": pred_syn}).to_csv(
            OUT / "test_predictions.csv", index=False)
        summary = {"trtr": trtr, "tstr": tstr, "comparison": comparison.to_dict(orient="records"),
                   "threshold": THRESHOLD, "settings": SETTINGS,
                   "preprocessing": "numerical passthrough; categorical OneHotEncoder(handle_unknown='ignore'); fit on each training set only",
                   "test_usage": "final evaluation only; no hyperparameter or threshold tuning",
                   "input_files": {"real_train": str(REAL_TRAIN), "synthetic_train": str(SYNTHETIC_TRAIN),
                                   "real_test": str(REAL_TEST)},
                   "sha256": {"real_train": sha256(REAL_TRAIN), "synthetic_train": sha256(SYNTHETIC_TRAIN),
                              "real_test": sha256(REAL_TEST)},
                   "versions": {"pandas": pd.__version__, "sklearn": sklearn.__version__,
                                "xgboost": xgboost.__version__},
                   "source_code": str(Path(__file__).resolve()),
                   "excluded_inputs": ["Validation", "Privacy Holdout"],
                   "utility_only": True}
        write_json(OUT / "summary.json", summary)
        write_json(status_path, {"stage": "complete", "result": str(OUT / "summary.json")})
    except Exception as error:
        write_json(status_path, {"stage": "failed", "error": str(error), "traceback": traceback.format_exc()})
        raise


if __name__ == "__main__":
    main()
