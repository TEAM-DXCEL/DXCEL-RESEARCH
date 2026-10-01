#!/usr/bin/env python3
"""Leakage-safe C2ST evaluation for the credit_fraud_10k TabDiff experiment.

The C2ST target is source_label (0=real, 1=synthetic).  The original
is_fraud column remains an input feature.  Every fold creates and fits a fresh
ColumnTransformer/Pipeline using only that fold's training portion.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import scipy
from scipy import stats
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
import xgboost
from xgboost import XGBClassifier


ALL_COLUMNS = [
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
    "is_fraud",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--real-path",
        type=Path,
        default=Path("TabDiff/data/credit_fraud_10k/train.csv"),
    )
    parser.add_argument(
        "--synthetic-path",
        type=Path,
        default=Path("data/synthetic/credit_fraud_10k/tabdiff_final_8000.csv"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/fidelity/credit_fraud_10k/c2st"),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-splits", type=int, default=5)
    return parser.parse_args()


def validate_input_frame(frame: pd.DataFrame, name: str) -> pd.DataFrame:
    missing = [column for column in ALL_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")

    extra = [column for column in frame.columns if column not in ALL_COLUMNS]
    if extra:
        print(f"[WARN] {name} has extra columns; they will be ignored: {extra}")

    frame = frame.loc[:, ALL_COLUMNS].copy()
    if frame.isna().any().any():
        missing_counts = frame.isna().sum()
        raise ValueError(
            f"{name} contains missing values: "
            f"{missing_counts[missing_counts > 0].to_dict()}"
        )

    for column in NUMERICAL_COLUMNS:
        if not pd.api.types.is_numeric_dtype(frame[column]):
            raise TypeError(f"{name}.{column} must be numeric")
        values = frame[column].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"{name}.{column} contains NaN or infinite values")

    fraud_values = set(frame["is_fraud"].unique().tolist())
    if not fraud_values.issubset({0, 1, 0.0, 1.0, False, True}):
        raise ValueError(f"{name}.is_fraud contains values outside 0/1: {fraud_values}")

    return frame


def build_balanced_dataset(
    real: pd.DataFrame,
    synthetic: pd.DataFrame,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    if len(synthetic) < len(real):
        raise ValueError(
            f"Synthetic data has {len(synthetic)} rows, fewer than real data "
            f"({len(real)}); cannot create a balanced sample without replacement."
        )

    rng = np.random.default_rng(seed)
    sampled_positions = rng.choice(len(synthetic), size=len(real), replace=False)
    synthetic_sample = synthetic.iloc[sampled_positions].copy()

    real_part = real.copy()
    real_part["source_label"] = 0
    synthetic_part = synthetic_sample.copy()
    synthetic_part["source_label"] = 1
    combined = pd.concat([real_part, synthetic_part], ignore_index=True)

    X = combined.loc[:, ALL_COLUMNS].copy()
    y = combined["source_label"].astype(int)
    return combined, X, y


def make_pipeline(seed: int) -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", NUMERICAL_COLUMNS),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_COLUMNS,
            ),
        ],
        remainder="drop",
    )

    classifier = XGBClassifier(
        objective="binary:logistic",
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        tree_method="hist",
        random_state=seed,
        n_jobs=1,
        eval_metric="logloss",
        importance_type="gain",
        verbosity=0,
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )


def map_transformed_feature_to_original(name: str) -> str:
    if name.startswith("num__"):
        original = name[len("num__") :]
        if original not in NUMERICAL_COLUMNS:
            raise ValueError(f"Could not map numerical transformed feature: {name}")
        return original

    if name.startswith("cat__"):
        category_feature = name[len("cat__") :]
        # Longest-first prevents a shorter feature name from matching a prefix
        # of another feature name if the schema is extended later.
        for original in sorted(CATEGORICAL_COLUMNS, key=len, reverse=True):
            if category_feature == original or category_feature.startswith(original + "_"):
                return original
        raise ValueError(f"Could not map categorical transformed feature: {name}")

    raise ValueError(f"Unexpected transformed feature name: {name}")


def collect_original_column_importance(
    model: Pipeline,
    fold: int,
    importance_rows: list[dict[str, object]],
) -> None:
    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]
    transformed_names = preprocessor.get_feature_names_out()
    importances = classifier.feature_importances_
    if len(transformed_names) != len(importances):
        raise RuntimeError(
            "Feature-name and XGBoost-importance lengths differ: "
            f"{len(transformed_names)} != {len(importances)}"
        )

    aggregated: defaultdict[str, float] = defaultdict(float)
    for transformed_name, importance in zip(transformed_names, importances):
        original = map_transformed_feature_to_original(transformed_name)
        aggregated[original] += float(importance)

    for original in ALL_COLUMNS:
        importance_rows.append(
            {
                "fold": fold,
                "original_column": original,
                "importance": aggregated[original],
            }
        )


def evaluate_fixed_splits(
    X: pd.DataFrame,
    y: pd.Series,
    folds: Iterable[tuple[np.ndarray, np.ndarray]],
    seed: int,
    collect_importance: bool,
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    fold_rows: list[dict[str, object]] = []
    importance_rows: list[dict[str, object]] = []

    for fold_number, (train_index, validation_index) in enumerate(folds, start=1):
        started = time.perf_counter()
        model = make_pipeline(seed)
        X_train = X.iloc[train_index]
        X_validation = X.iloc[validation_index]
        y_train = y.iloc[train_index]
        y_validation = y.iloc[validation_index]

        model.fit(X_train, y_train)
        probabilities = model.predict_proba(X_validation)[:, 1]
        predictions = (probabilities >= 0.5).astype(int)

        fold_rows.append(
            {
                "fold": fold_number,
                "roc_auc": roc_auc_score(y_validation, probabilities),
                "accuracy": accuracy_score(y_validation, predictions),
                "balanced_accuracy": balanced_accuracy_score(y_validation, predictions),
                "validation_rows": len(validation_index),
                "fit_seconds": time.perf_counter() - started,
            }
        )

        if collect_importance:
            collect_original_column_importance(model, fold_number, importance_rows)

        print(
            f"[FOLD {fold_number}/5] "
            f"ROC-AUC={fold_rows[-1]['roc_auc']:.6f}, "
            f"Accuracy={fold_rows[-1]['accuracy']:.6f}, "
            f"Balanced Accuracy={fold_rows[-1]['balanced_accuracy']:.6f}, "
            f"time={fold_rows[-1]['fit_seconds']:.2f}s"
        )

    fold_results = pd.DataFrame(fold_rows)
    importance_results = pd.DataFrame(importance_rows) if collect_importance else None
    return fold_results, importance_results


def summarize_metrics(fold_results: pd.DataFrame, run_type: str) -> pd.DataFrame:
    summary_rows: list[dict[str, object]] = []
    for metric in ["roc_auc", "accuracy", "balanced_accuracy"]:
        values = fold_results[metric].to_numpy(dtype=float)
        mean = float(np.mean(values))
        std = float(np.std(values, ddof=1))
        standard_error = std / np.sqrt(len(values))
        t_critical = float(stats.t.ppf(0.975, df=len(values) - 1))
        margin = t_critical * standard_error
        lower = max(0.0, mean - margin)
        upper = min(1.0, mean + margin)
        summary_rows.append(
            {
                "run_type": run_type,
                "metric": metric,
                "mean": mean,
                "std": std,
                "ci_lower": lower,
                "ci_upper": upper,
                "mean_percent": mean * 100.0,
                "std_percent": std * 100.0,
                "ci_lower_percent": lower * 100.0,
                "ci_upper_percent": upper * 100.0,
                "n_folds": len(values),
                "ci_method": "95% t interval across fold metrics",
            }
        )
    return pd.DataFrame(summary_rows)


def build_importance_summary(importance_by_fold: pd.DataFrame) -> pd.DataFrame:
    summary = (
        importance_by_fold.groupby("original_column", as_index=False)["importance"]
        .agg(mean_importance="mean", std_importance="std")
        .sort_values("mean_importance", ascending=False)
        .reset_index(drop=True)
    )
    total = float(summary["mean_importance"].sum())
    summary["importance_percent"] = (
        summary["mean_importance"] / total * 100.0 if total > 0 else 0.0
    )
    summary["rank"] = np.arange(1, len(summary) + 1)
    summary["n_folds"] = importance_by_fold["fold"].nunique()
    return summary[
        [
            "rank",
            "original_column",
            "mean_importance",
            "std_importance",
            "importance_percent",
            "n_folds",
        ]
    ]


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print("=== C2ST input inspection ===")
    real = validate_input_frame(pd.read_csv(args.real_path), "Real")
    synthetic = validate_input_frame(pd.read_csv(args.synthetic_path), "Synthetic")
    print(f"Real shape: {real.shape}")
    print(real.dtypes.to_string())
    print(f"Synthetic shape: {synthetic.shape}")
    print(synthetic.dtypes.to_string())
    print(f"Real is_fraud counts: {real['is_fraud'].value_counts().sort_index().to_dict()}")
    print(
        "Synthetic is_fraud counts: "
        f"{synthetic['is_fraud'].value_counts().sort_index().to_dict()}"
    )

    combined, X, y = build_balanced_dataset(real, synthetic, args.seed)
    print("=== Balanced C2ST dataset ===")
    print(f"Balanced shape including source_label: {combined.shape}")
    print(f"Feature shape: {X.shape}")
    print(f"source_label counts: {y.value_counts().sort_index().to_dict()}")
    print(
        "Synthetic sampling: "
        f"{len(real)} rows sampled without replacement from {len(synthetic)} "
        f"using seed={args.seed}"
    )
    print(f"Numerical features: {NUMERICAL_COLUMNS}")
    print(f"Categorical features: {CATEGORICAL_COLUMNS}")

    splitter = StratifiedKFold(
        n_splits=args.n_splits,
        shuffle=True,
        random_state=args.seed,
    )
    # Reuse the same row partitions for the observed and permutation runs.
    # This isolates the effect of shuffling source_label from fold construction.
    folds = list(splitter.split(X, y))

    print("=== Observed C2ST ===")
    observed_folds, importance_by_fold = evaluate_fixed_splits(
        X=X,
        y=y,
        folds=folds,
        seed=args.seed,
        collect_importance=True,
    )
    observed_folds.to_csv(args.output_dir / "c2st_fold_results.csv", index=False)

    observed_summary = summarize_metrics(observed_folds, run_type="observed")

    print("=== Permutation sanity check ===")
    permutation_rng = np.random.default_rng(args.seed)
    y_permuted = pd.Series(
        permutation_rng.permutation(y.to_numpy()), index=y.index, name="source_label"
    )
    permutation_folds, _ = evaluate_fixed_splits(
        X=X,
        y=y_permuted,
        folds=folds,
        seed=args.seed,
        collect_importance=False,
    )
    permutation_summary = summarize_metrics(
        permutation_folds, run_type="permutation"
    )

    permutation_roc = permutation_summary.loc[
        permutation_summary["metric"] == "roc_auc"
    ].iloc[0]
    permutation_output = permutation_folds.copy()
    permutation_output.insert(0, "row_type", "fold")
    permutation_output["summary_mean_roc_auc"] = float(permutation_roc["mean"])
    permutation_output["summary_std_roc_auc"] = float(permutation_roc["std"])
    permutation_output["summary_ci_lower"] = float(permutation_roc["ci_lower"])
    permutation_output["summary_ci_upper"] = float(permutation_roc["ci_upper"])
    permutation_output.to_csv(args.output_dir / "permutation_check.csv", index=False)

    summary = pd.concat([observed_summary, permutation_summary], ignore_index=True)
    summary.to_csv(args.output_dir / "c2st_summary.csv", index=False)

    if importance_by_fold is None:
        raise RuntimeError("Observed feature importance was not collected")
    importance_summary = build_importance_summary(importance_by_fold)
    importance_summary.to_csv(
        args.output_dir / "feature_importance_by_column.csv", index=False
    )

    metadata = {
        "real_path": str(args.real_path),
        "synthetic_path": str(args.synthetic_path),
        "output_dir": str(args.output_dir),
        "seed": args.seed,
        "n_splits": args.n_splits,
        "real_rows": len(real),
        "synthetic_rows": len(synthetic),
        "synthetic_sampled_rows": len(real),
        "balanced_rows": len(combined),
        "source_label_mapping": {"real": 0, "synthetic": 1},
        "source_label_is_only_c2st_target": True,
        "is_fraud_retained_as_feature": True,
        "numerical_columns": NUMERICAL_COLUMNS,
        "categorical_columns": CATEGORICAL_COLUMNS,
        "preprocessing": {
            "numeric": "passthrough",
            "categorical": "OneHotEncoder(handle_unknown='ignore')",
            "fit_scope": "fresh Pipeline/ColumnTransformer per CV training fold",
        },
        "classifier": {
            "class": "xgboost.XGBClassifier",
            "n_estimators": 300,
            "max_depth": 4,
            "learning_rate": 0.05,
            "subsample": 0.9,
            "colsample_bytree": 0.9,
            "tree_method": "hist",
            "random_state": args.seed,
            "n_jobs": 1,
            "importance_type": "gain",
        },
        "versions": {
            "python": __import__("sys").version,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
            "xgboost": xgboost.__version__,
        },
        "permutation_protocol": (
            "source_label shuffled with seed 42; the observed run's exact CV row "
            "partitions were reused"
        ),
        "forbidden_data_used": [
            "Privacy Holdout",
            "External Real Test",
        ],
    }
    (args.output_dir / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    observed_roc = observed_summary.loc[
        observed_summary["metric"] == "roc_auc"
    ].iloc[0]
    observed_accuracy = observed_summary.loc[
        observed_summary["metric"] == "accuracy"
    ].iloc[0]
    observed_balanced_accuracy = observed_summary.loc[
        observed_summary["metric"] == "balanced_accuracy"
    ].iloc[0]

    print("=== C2ST summary ===")
    print(
        f"ROC-AUC mean={observed_roc['mean']:.6f}, "
        f"std={observed_roc['std']:.6f}, "
        f"95% CI=[{observed_roc['ci_lower']:.6f}, {observed_roc['ci_upper']:.6f}]"
    )
    print(f"Accuracy mean={observed_accuracy['mean']:.6f}")
    print(f"Balanced Accuracy mean={observed_balanced_accuracy['mean']:.6f}")
    print(
        f"Permutation ROC-AUC mean={permutation_roc['mean']:.6f}, "
        f"std={permutation_roc['std']:.6f}, "
        f"95% CI=[{permutation_roc['ci_lower']:.6f}, "
        f"{permutation_roc['ci_upper']:.6f}]"
    )
    print("=== Feature importance by original column ===")
    print(importance_summary.to_string(index=False))
    print(f"Saved outputs to: {args.output_dir}")


if __name__ == "__main__":
    main()
