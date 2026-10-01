#!/usr/bin/env python3
"""Leakage-safe C2ST for the fraud_detection second experiment.

Primary: all 17 table columns, including is_fraud, are features.
Secondary: is_fraud is excluded as a target-prevalence diagnostic.

The Real reference is TabDiff/data/fraud_detection/train.csv, the actual
TabDiff training subset. Synthetic is sampled without replacement to the same
row count. Privacy Holdout and External Real Test are never loaded.

The observed primary and target-excluded runs use the full balanced dataset.
The permutation run is intentionally a separately labeled diagnostic on a
fixed 100,000-row-per-source balanced subset because a full-size permutation
would require five additional model fits on 2.1M rows without changing the
main result.
"""

from __future__ import annotations

import gc
import html
import json
import platform
import resource
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import scipy
from scipy import stats
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
import xgboost
from xgboost import XGBClassifier


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REAL_PATH = PROJECT_ROOT / "TabDiff/data/fraud_detection/train.csv"
SYNTHETIC_PATH = PROJECT_ROOT / (
    "data/synthetic/fraud_detection/tabdiff_final_1167007.csv"
)
OUTPUT_DIR = PROJECT_ROOT / "results/fidelity/fraud_detection/c2st"
PLOTS_DIR = OUTPUT_DIR / "plots"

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
    "is_fraud",
]
TARGET_EXCLUDED_CATEGORICAL_COLUMNS = [
    column for column in CATEGORICAL_COLUMNS if column != "is_fraud"
]
PRIMARY_COLUMNS = NUMERICAL_COLUMNS + CATEGORICAL_COLUMNS
TARGET_EXCLUDED_COLUMNS = NUMERICAL_COLUMNS + TARGET_EXCLUDED_CATEGORICAL_COLUMNS
SOURCE_LABEL = "source_label"
EXPECTED_COUNTS = {
    "real_rows": 1_050_306,
    "real_fraud": 6_099,
    "synthetic_rows": 1_167_007,
    "synthetic_fraud": 11_633,
}
RANDOM_SEED = 42
N_SPLITS = 5
PERMUTATION_SOURCE_ROWS = 100_000


# ---------------------------------------------------------------------------
# Input and protocol
# ---------------------------------------------------------------------------


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def observed_max_rss_gib() -> float:
    # Linux ru_maxrss is reported in KiB.
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / (1024.0 * 1024.0)


def validate_input_frame(frame: pd.DataFrame, name: str, expected_rows: int, expected_fraud: int) -> pd.DataFrame:
    if list(frame.columns) != PRIMARY_COLUMNS:
        raise ValueError(
            f"{name} schema mismatch. Expected {PRIMARY_COLUMNS}, got {frame.columns.tolist()}"
        )
    if len(frame) != expected_rows:
        raise ValueError(f"{name} rows={len(frame)}; expected {expected_rows}")
    if int(frame["is_fraud"].sum()) != expected_fraud:
        raise ValueError(
            f"{name} fraud={int(frame['is_fraud'].sum())}; expected {expected_fraud}"
        )
    if frame.isna().any().any():
        missing = frame.isna().sum()
        raise ValueError(
            f"{name} contains missing values: {missing[missing > 0].to_dict()}"
        )
    for column in NUMERICAL_COLUMNS:
        if not pd.api.types.is_numeric_dtype(frame[column]):
            raise TypeError(f"{name}.{column} must be numeric")
        values = frame[column].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"{name}.{column} contains NaN or infinite values")
    target_values = set(frame["is_fraud"].unique().tolist())
    if not target_values.issubset({0, 1, 0.0, 1.0, False, True}):
        raise ValueError(f"{name}.is_fraud contains values outside 0/1: {target_values}")
    return frame


def build_balanced_dataset(
    real: pd.DataFrame,
    synthetic: pd.DataFrame,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, np.ndarray]:
    if len(synthetic) < len(real):
        raise ValueError(
            f"Synthetic data has {len(synthetic)} rows, fewer than Real data {len(real)}"
        )
    rng = np.random.default_rng(seed)
    sampled_positions = rng.choice(len(synthetic), size=len(real), replace=False)
    synthetic_sample = synthetic.iloc[sampled_positions].copy()
    real_part = real.copy()
    synthetic_part = synthetic_sample.copy()
    combined = pd.concat([real_part, synthetic_part], ignore_index=True)
    X = combined.loc[:, PRIMARY_COLUMNS]
    y = pd.Series(
        np.concatenate(
            [np.zeros(len(real), dtype=np.int8), np.ones(len(synthetic_sample), dtype=np.int8)]
        ),
        name=SOURCE_LABEL,
    )
    return combined, X, y, sampled_positions


def make_pipeline(categorical_columns: list[str], seed: int) -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", NUMERICAL_COLUMNS),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=True),
                categorical_columns,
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


def map_transformed_feature_to_original(name: str, categorical_columns: list[str]) -> str:
    if name.startswith("num__"):
        original = name[len("num__") :]
        if original not in NUMERICAL_COLUMNS:
            raise ValueError(f"Could not map numerical transformed feature: {name}")
        return original
    if name.startswith("cat__"):
        category_feature = name[len("cat__") :]
        for original in sorted(categorical_columns, key=len, reverse=True):
            if category_feature == original or category_feature.startswith(original + "_"):
                return original
        raise ValueError(f"Could not map categorical transformed feature: {name}")
    raise ValueError(f"Unexpected transformed feature name: {name}")


def collect_original_column_importance(
    model: Pipeline,
    fold: int,
    categorical_columns: list[str],
    output_columns: list[str],
    importance_rows: list[dict[str, object]],
) -> int:
    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]
    transformed_names = preprocessor.get_feature_names_out()
    importances = classifier.feature_importances_
    if len(transformed_names) != len(importances):
        raise RuntimeError(
            f"Feature-name and importance lengths differ: {len(transformed_names)} != {len(importances)}"
        )
    aggregated: defaultdict[str, float] = defaultdict(float)
    for transformed_name, importance in zip(transformed_names, importances):
        original = map_transformed_feature_to_original(transformed_name, categorical_columns)
        aggregated[original] += float(importance)
    for original in output_columns:
        importance_rows.append(
            {
                "fold": fold,
                "original_column": original,
                "importance": aggregated[original],
            }
        )
    return len(transformed_names)


def evaluate_fixed_splits(
    X: pd.DataFrame,
    y: pd.Series,
    folds: Iterable[tuple[np.ndarray, np.ndarray]],
    seed: int,
    categorical_columns: list[str],
    run_type: str,
    collect_importance: bool,
) -> tuple[pd.DataFrame, pd.DataFrame | None, pd.DataFrame]:
    fold_rows: list[dict[str, object]] = []
    importance_rows: list[dict[str, object]] = []
    preprocessing_rows: list[dict[str, object]] = []
    folds = list(folds)
    for fold_number, (train_index, validation_index) in enumerate(folds, start=1):
        started = time.perf_counter()
        model = make_pipeline(categorical_columns, seed)
        X_train = X.iloc[train_index]
        X_validation = X.iloc[validation_index]
        y_train = y.iloc[train_index]
        y_validation = y.iloc[validation_index]
        model.fit(X_train, y_train)
        probabilities = model.predict_proba(X_validation)[:, 1]
        predictions = (probabilities >= 0.5).astype(int)
        preprocessor = model.named_steps["preprocessor"]
        encoded_feature_count = len(preprocessor.get_feature_names_out())
        sparse_output = bool(getattr(preprocessor, "sparse_output_", True))
        elapsed = time.perf_counter() - started
        fold_rows.append(
            {
                "run_type": run_type,
                "fold": fold_number,
                "roc_auc": roc_auc_score(y_validation, probabilities),
                "accuracy": accuracy_score(y_validation, predictions),
                "balanced_accuracy": balanced_accuracy_score(y_validation, predictions),
                "training_rows": len(train_index),
                "validation_rows": len(validation_index),
                "encoded_feature_count": encoded_feature_count,
                "sparse_output": sparse_output,
                "fit_seconds": elapsed,
                "observed_max_rss_gib": observed_max_rss_gib(),
            }
        )
        if collect_importance:
            collect_original_column_importance(
                model,
                fold_number,
                categorical_columns,
                NUMERICAL_COLUMNS + categorical_columns,
                importance_rows,
            )
        preprocessing_rows.append(
            {
                "run_type": run_type,
                "fold": fold_number,
                "training_rows": len(train_index),
                "validation_rows": len(validation_index),
                "encoded_feature_count": encoded_feature_count,
                "sparse_output": sparse_output,
                "fit_seconds": elapsed,
                "observed_max_rss_gib": observed_max_rss_gib(),
            }
        )
        print(
            f"[{run_type} FOLD {fold_number}/{len(folds)}] "
            f"ROC-AUC={fold_rows[-1]['roc_auc']:.6f}, "
            f"Accuracy={fold_rows[-1]['accuracy']:.6f}, "
            f"Balanced Accuracy={fold_rows[-1]['balanced_accuracy']:.6f}, "
            f"encoded={encoded_feature_count}, time={elapsed:.2f}s, "
            f"max_rss={preprocessing_rows[-1]['observed_max_rss_gib']:.2f}GiB"
        )
        del model, X_train, X_validation, y_train, y_validation, probabilities, predictions
        gc.collect()
    return (
        pd.DataFrame(fold_rows),
        pd.DataFrame(importance_rows) if collect_importance else None,
        pd.DataFrame(preprocessing_rows),
    )


def summarize_metrics(fold_results: pd.DataFrame, run_type: str) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for metric in ["roc_auc", "accuracy", "balanced_accuracy"]:
        values = fold_results[metric].to_numpy(dtype=float)
        mean = float(np.mean(values))
        std = float(np.std(values, ddof=1))
        standard_error = std / np.sqrt(len(values))
        t_critical = float(stats.t.ppf(0.975, df=len(values) - 1))
        margin = t_critical * standard_error
        lower = max(0.0, mean - margin)
        upper = min(1.0, mean + margin)
        rows.append(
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
    return pd.DataFrame(rows)


def build_importance_summary(importance_by_fold: pd.DataFrame) -> pd.DataFrame:
    summary = (
        importance_by_fold.groupby("original_column", as_index=False)["importance"]
        .agg(mean_importance="mean", std_importance="std")
        .sort_values("mean_importance", ascending=False)
        .reset_index(drop=True)
    )
    total = float(summary["mean_importance"].sum())
    summary["importance_percent"] = summary["mean_importance"] / total * 100.0 if total > 0 else 0.0
    summary["rank"] = np.arange(1, len(summary) + 1)
    summary["n_folds"] = importance_by_fold["fold"].nunique()
    return summary[["rank", "original_column", "mean_importance", "std_importance", "importance_percent", "n_folds"]]


# ---------------------------------------------------------------------------
# Small dependency-free SVG plots
# ---------------------------------------------------------------------------


def svg_header(title: str, width: int, height: int) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<style>text{font-family:Arial,sans-serif;font-size:13px}.title{font-size:18px;font-weight:600}.axis{stroke:#444;stroke-width:1}.grid{stroke:#dddddd;stroke-width:1}.bar{fill:#4C78A8}.ci{stroke:#F58518;stroke-width:3}.point{fill:#F58518}</style>',
        f'<text x="60" y="28" class="title">{html.escape(title)}</text>',
    ]


def save_fold_auc_svg(fold_results: pd.DataFrame, path: Path, title: str) -> None:
    width, height = 900, 520
    left, right, top, bottom = 75, 35, 60, 70
    plot_w, plot_h = width - left - right, height - top - bottom
    values = fold_results["roc_auc"].to_numpy(dtype=float)
    low = min(0.5, float(values.min()) - 0.02)
    high = max(0.6, float(values.max()) + 0.02)
    lines = svg_header(title, width, height)
    for i in range(5):
        value = low + (high - low) * i / 4
        y = top + plot_h * (1 - i / 4)
        lines.append(f'<line x1="{left}" y1="{y:.2f}" x2="{left+plot_w}" y2="{y:.2f}" class="grid"/>')
        lines.append(f'<text x="20" y="{y+4:.2f}">{value:.3f}</text>')
    baseline_y = top + plot_h * (1 - (0.5 - low) / (high - low))
    lines.append(f'<line x1="{left}" y1="{baseline_y:.2f}" x2="{left+plot_w}" y2="{baseline_y:.2f}" stroke="#999" stroke-dasharray="5,5"/>')
    bar_w = plot_w / max(len(values), 1) * 0.55
    for index, value in enumerate(values):
        x = left + plot_w * (index + 0.5) / len(values)
        y = top + plot_h * (1 - (value - low) / (high - low))
        lines.append(f'<rect x="{x-bar_w/2:.2f}" y="{y:.2f}" width="{bar_w:.2f}" height="{top+plot_h-y:.2f}" class="bar"/>')
        lines.append(f'<text x="{x-5:.2f}" y="{height-45}">{index+1}</text>')
        lines.append(f'<text x="{x-22:.2f}" y="{y-8:.2f}">{value:.4f}</text>')
    lines.append(f'<line x1="{left}" y1="{top+plot_h}" x2="{left+plot_w}" y2="{top+plot_h}" class="axis"/>')
    lines.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top+plot_h}" class="axis"/>')
    lines.append(f'<text x="{left}" y="{height-15}">Fold</text>')
    lines.append(f'<text x="{left+plot_w-125}" y="{height-15}">Dashed line = AUC 0.5</text>')
    lines.append('</svg>')
    path.write_text("\n".join(lines), encoding="utf-8")


def save_importance_svg(importance: pd.DataFrame, path: Path, title: str) -> None:
    top = importance.sort_values("importance_percent", ascending=False).head(10).iloc[::-1]
    width, height = 1100, 600
    left, right, top_margin, bottom = 260, 60, 60, 55
    plot_w, plot_h = width - left - right, height - top_margin - bottom
    max_value = max(float(top["importance_percent"].max()), 1e-9)
    row_h = plot_h / max(len(top), 1)
    lines = svg_header(title, width, height)
    for index, (_, row) in enumerate(top.iterrows()):
        y = top_margin + index * row_h + row_h * 0.25
        bar_width = plot_w * float(row["importance_percent"]) / max_value
        label = str(row["original_column"])
        lines.append(f'<text x="{left-10}" y="{y+row_h*0.28:.2f}" text-anchor="end">{html.escape(label)}</text>')
        lines.append(f'<rect x="{left}" y="{y:.2f}" width="{bar_width:.2f}" height="{row_h*0.5:.2f}" class="bar"/>')
        lines.append(f'<text x="{left+bar_width+6:.2f}" y="{y+row_h*0.28:.2f}">{float(row["importance_percent"]):.2f}%</text>')
    lines.append('</svg>')
    path.write_text("\n".join(lines), encoding="utf-8")


def save_permutation_diagnostic(
    X: pd.DataFrame,
    original_y: pd.Series,
    seed: int,
    source_rows: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed + 1)
    real_positions = rng.choice(np.flatnonzero(original_y.to_numpy() == 0), size=source_rows, replace=False)
    synthetic_positions = rng.choice(np.flatnonzero(original_y.to_numpy() == 1), size=source_rows, replace=False)
    positions = np.concatenate([real_positions, synthetic_positions])
    diagnostic_X = X.iloc[positions].reset_index(drop=True)
    diagnostic_original_y = pd.Series(
        np.concatenate([np.zeros(source_rows, dtype=np.int8), np.ones(source_rows, dtype=np.int8)]),
        name=SOURCE_LABEL,
    )
    shuffled_y = pd.Series(
        np.random.default_rng(seed).permutation(diagnostic_original_y.to_numpy()),
        name=SOURCE_LABEL,
    )
    splitter = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
    folds = list(splitter.split(np.zeros(len(diagnostic_original_y)), diagnostic_original_y))
    fold_results, _, preprocessing = evaluate_fixed_splits(
        diagnostic_X,
        shuffled_y,
        folds,
        seed,
        CATEGORICAL_COLUMNS,
        "permutation_diagnostic",
        collect_importance=False,
    )
    fold_results["diagnostic_source_rows_per_class"] = source_rows
    fold_results["diagnostic_total_rows"] = len(diagnostic_X)
    preprocessing["diagnostic_source_rows_per_class"] = source_rows
    preprocessing["diagnostic_total_rows"] = len(diagnostic_X)
    summary = summarize_metrics(fold_results, "permutation_diagnostic")
    return fold_results, summary, preprocessing


def main() -> None:
    started_at = utc_now()
    started_clock = time.perf_counter()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    print("=== 1st C2ST protocol reused ===")
    print("Pipeline/ColumnTransformer per fold; numerical passthrough; OneHotEncoder(handle_unknown='ignore')")
    print("XGBClassifier: n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.9, colsample_bytree=0.9, hist, n_jobs=1")
    print("StratifiedKFold: n_splits=5, shuffle=True, random_state=42")
    print("CI: 95% t interval across fold metrics")
    print("Full-size observed runs: primary and target-excluded; permutation: fixed 100,000/source diagnostic subset")

    real = validate_input_frame(
        pd.read_csv(REAL_PATH, low_memory=False),
        "Real",
        EXPECTED_COUNTS["real_rows"],
        EXPECTED_COUNTS["real_fraud"],
    )
    synthetic = validate_input_frame(
        pd.read_csv(SYNTHETIC_PATH, low_memory=False),
        "Synthetic",
        EXPECTED_COUNTS["synthetic_rows"],
        EXPECTED_COUNTS["synthetic_fraud"],
    )
    print(f"Real shape: {real.shape}; Synthetic shape: {synthetic.shape}")
    print(f"Real is_fraud counts: {real['is_fraud'].value_counts().sort_index().to_dict()}")
    print(f"Synthetic is_fraud counts: {synthetic['is_fraud'].value_counts().sort_index().to_dict()}")
    print("Privacy Holdout / External Real Test: not loaded")

    combined, X_primary, y, sampled_positions = build_balanced_dataset(real, synthetic, RANDOM_SEED)
    np.save(OUTPUT_DIR / "synthetic_sampled_positions.npy", sampled_positions)
    print("=== Balanced C2ST dataset ===")
    print(f"Rows: {len(X_primary)}; source balance: {y.value_counts().sort_index().to_dict()}")
    print(f"Synthetic sampling: {len(real)} rows without replacement from {len(synthetic)} with seed={RANDOM_SEED}")
    print(f"Primary features ({len(PRIMARY_COLUMNS)}): {PRIMARY_COLUMNS}")
    print(f"Target-excluded features ({len(TARGET_EXCLUDED_COLUMNS)}): {TARGET_EXCLUDED_COLUMNS}")

    splitter = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_SEED)
    folds = list(splitter.split(np.zeros(len(y)), y))
    print("=== Primary C2ST: all columns including is_fraud ===")
    primary_folds, primary_importance_by_fold, primary_preprocessing = evaluate_fixed_splits(
        X_primary,
        y,
        folds,
        RANDOM_SEED,
        CATEGORICAL_COLUMNS,
        "primary",
        collect_importance=True,
    )
    primary_summary = summarize_metrics(primary_folds, "primary")

    print("=== Target-excluded diagnostic: is_fraud removed from features ===")
    X_target_excluded = X_primary.loc[:, TARGET_EXCLUDED_COLUMNS]
    target_folds, _, target_preprocessing = evaluate_fixed_splits(
        X_target_excluded,
        y,
        folds,
        RANDOM_SEED,
        TARGET_EXCLUDED_CATEGORICAL_COLUMNS,
        "target_excluded",
        collect_importance=False,
    )
    target_summary = summarize_metrics(target_folds, "target_excluded")

    primary_roc = float(primary_summary.loc[primary_summary.metric == "roc_auc", "mean"].iloc[0])
    target_roc = float(target_summary.loc[target_summary.metric == "roc_auc", "mean"].iloc[0])
    comparison = pd.DataFrame(
        [
            {
                "primary_mean_roc_auc": primary_roc,
                "target_excluded_mean_roc_auc": target_roc,
                "primary_minus_target_excluded_auc": primary_roc - target_roc,
                "primary_feature_count": len(PRIMARY_COLUMNS),
                "target_excluded_feature_count": len(TARGET_EXCLUDED_COLUMNS),
            }
        ]
    )
    comparison.to_csv(OUTPUT_DIR / "primary_vs_target_excluded.csv", index=False)

    print(f"=== Permutation Sanity Diagnostic: {PERMUTATION_SOURCE_ROWS:,}/source subset ===")
    permutation_folds, permutation_summary, permutation_preprocessing = save_permutation_diagnostic(
        X_primary,
        y,
        RANDOM_SEED,
        PERMUTATION_SOURCE_ROWS,
    )

    primary_folds.to_csv(OUTPUT_DIR / "primary_fold_metrics.csv", index=False)
    target_folds.to_csv(OUTPUT_DIR / "target_excluded_fold_metrics.csv", index=False)
    permutation_folds.to_csv(OUTPUT_DIR / "permutation_diagnostic.csv", index=False)
    summary = pd.concat(
        [primary_summary, target_summary, permutation_summary], ignore_index=True
    )
    summary.to_csv(OUTPUT_DIR / "c2st_summary.csv", index=False)
    preprocessing = pd.concat(
        [primary_preprocessing, target_preprocessing, permutation_preprocessing],
        ignore_index=True,
    )
    preprocessing.to_csv(OUTPUT_DIR / "preprocessing_summary.csv", index=False)

    if primary_importance_by_fold is None:
        raise RuntimeError("Primary feature importance was not collected")
    importance_summary = build_importance_summary(primary_importance_by_fold)
    importance_summary.to_csv(OUTPUT_DIR / "feature_importance.csv", index=False)
    save_fold_auc_svg(primary_folds, PLOTS_DIR / "primary_fold_auc.svg", "Primary C2ST ROC-AUC by fold")
    save_fold_auc_svg(target_folds, PLOTS_DIR / "target_excluded_fold_auc.svg", "Target-excluded C2ST ROC-AUC by fold")
    save_importance_svg(importance_summary, PLOTS_DIR / "primary_feature_importance_top10.svg", "Primary C2ST original-column importance")

    finished_at = utc_now()
    metadata = {
        "analysis": "fraud_detection C2ST fidelity",
        "started_at_utc": started_at,
        "finished_at_utc": finished_at,
        "total_runtime_seconds": time.perf_counter() - started_clock,
        "real_path": str(REAL_PATH),
        "synthetic_path": str(SYNTHETIC_PATH),
        "real_rows": len(real),
        "synthetic_rows": len(synthetic),
        "synthetic_sampled_rows": len(real),
        "balanced_rows": len(X_primary),
        "source_label_mapping": {"real": 0, "synthetic": 1},
        "source_balance": y.value_counts().sort_index().to_dict(),
        "synthetic_sampling": {
            "method": "numpy.default_rng(seed).choice without replacement",
            "seed": RANDOM_SEED,
            "sampled_position_file": str(OUTPUT_DIR / "synthetic_sampled_positions.npy"),
            "sampled_rows": len(sampled_positions),
        },
        "primary_features": PRIMARY_COLUMNS,
        "target_excluded_features": TARGET_EXCLUDED_COLUMNS,
        "target_is_feature_in_primary": True,
        "preprocessing": {
            "numeric": "passthrough",
            "categorical": "OneHotEncoder(handle_unknown='ignore', sparse_output=True)",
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
            "random_state": RANDOM_SEED,
            "n_jobs": 1,
            "importance_type": "gain",
        },
        "cv": {
            "class": "StratifiedKFold",
            "n_splits": N_SPLITS,
            "shuffle": True,
            "random_state": RANDOM_SEED,
            "stratify_target": SOURCE_LABEL,
        },
        "ci": "95% t interval across fold metrics",
        "permutation_diagnostic": {
            "label": "Permutation Sanity Diagnostic",
            "full_size_permutation_not_run": True,
            "reason": "Avoid five additional full 2.1M-row model fits; primary full-size C2ST is unchanged",
            "source_rows_per_class": PERMUTATION_SOURCE_ROWS,
            "total_rows": PERMUTATION_SOURCE_ROWS * 2,
            "label_shuffle_seed": RANDOM_SEED,
            "cv_protocol": "same 5-fold protocol on fixed balanced diagnostic subset",
        },
        "resources": {
            "device": "CPU (XGBoost tree_method=hist; no GPU parameter used)",
            "observed_max_rss_gib": observed_max_rss_gib(),
            "available_memory_at_start_note": "Checked before run; approximately 980 GiB available",
        },
        "versions": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
            "xgboost": xgboost.__version__,
        },
        "forbidden_data_used": ["Privacy Holdout", "External Real Test"],
        "other_evaluations_run": {
            "tstr": False,
            "dcr": False,
            "anonymeter": False,
            "additional_tabdiff_training": False,
            "synthetic_regeneration": False,
            "feature_drop": False,
        },
    }
    (OUTPUT_DIR / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )

    print("=== C2ST summary ===")
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.6f}"))
    print("=== Primary feature importance by original column ===")
    print(importance_summary.to_string(index=False, float_format=lambda value: f"{value:.6f}"))
    print("=== Primary vs target-excluded ===")
    print(comparison.to_string(index=False, float_format=lambda value: f"{value:.6f}"))
    print(f"Observed max RSS: {observed_max_rss_gib():.2f} GiB")
    print(f"Total runtime seconds: {metadata['total_runtime_seconds']:.2f}")
    print(f"Saved outputs to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
