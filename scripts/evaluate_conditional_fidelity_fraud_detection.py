#!/usr/bin/env python3
"""Evaluate conditional distribution fidelity for fraud_detection.

The primary comparison is the Actual TabDiff Train subset against the final
synthetic dataset, separately within is_fraud=0 and is_fraud=1. All metrics
use the complete subgroup data. Plots may use a fixed, seed-42 rendering
sample only; no sampling is used for any reported metric.

This script intentionally does not load the Privacy Holdout or External Real
Test and does not run any utility, privacy, SDMetrics, or C2ST evaluation.
"""

from __future__ import annotations

import json
import platform
import sys
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from evaluate_marginal_fidelity_fraud_detection import (
    categorical_svg,
    numeric_ecdf_svg,
    numeric_histogram_svg,
)
import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.stats import ks_2samp, wasserstein_distance


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REAL_PATH = PROJECT_ROOT / "TabDiff/data/fraud_detection/train.csv"
SYNTHETIC_PATH = PROJECT_ROOT / (
    "data/synthetic/fraud_detection/tabdiff_final_1167007.csv"
)
MARGINAL_DIR = PROJECT_ROOT / "results/fidelity/fraud_detection/marginal"
OUTPUT_DIR = PROJECT_ROOT / "results/fidelity/fraud_detection/conditional"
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
]
TARGET = "is_fraud"
ALL_COLUMNS = NUMERICAL_COLUMNS + CATEGORICAL_COLUMNS + [TARGET]
GROUPS = {"normal": 0, "fraud": 1}
EXPECTED_COUNTS = {
    "real_rows": 1_050_306,
    "real_fraud": 6_099,
    "synthetic_rows": 1_167_007,
    "synthetic_fraud": 11_633,
}
RANDOM_SEED = 42
BOOTSTRAP_REPLICATES = 200
PLOT_SAMPLE_SIZE = 100_000


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def package_version(package_name: str) -> str:
    try:
        return version(package_name)
    except PackageNotFoundError:
        return "not-installed"


def write_csv(frame: pd.DataFrame, filename: str) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUTPUT_DIR / filename, index=False)


def require_schema(frame: pd.DataFrame, label: str) -> None:
    if list(frame.columns) != ALL_COLUMNS:
        raise ValueError(
            f"{label} schema mismatch. Expected {ALL_COLUMNS}, "
            f"got {frame.columns.tolist()}"
        )


def read_inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    # Only the actual TabDiff train subset and final synthetic CSV are read.
    real = pd.read_csv(REAL_PATH, low_memory=False)
    synthetic = pd.read_csv(SYNTHETIC_PATH, low_memory=False)
    return real, synthetic


def validate_inputs(real: pd.DataFrame, synthetic: pd.DataFrame) -> None:
    require_schema(real, "Actual TabDiff Train")
    require_schema(synthetic, "Synthetic")

    count_checks = [
        (
            len(real) == EXPECTED_COUNTS["real_rows"],
            f"Actual TabDiff Train rows={len(real)}",
        ),
        (
            int(real[TARGET].sum()) == EXPECTED_COUNTS["real_fraud"],
            f"Actual TabDiff Train fraud={int(real[TARGET].sum())}",
        ),
        (
            len(synthetic) == EXPECTED_COUNTS["synthetic_rows"],
            f"Synthetic rows={len(synthetic)}",
        ),
        (
            int(synthetic[TARGET].sum()) == EXPECTED_COUNTS["synthetic_fraud"],
            f"Synthetic fraud={int(synthetic[TARGET].sum())}",
        ),
    ]
    failed = [message for ok, message in count_checks if not ok]
    if failed:
        raise ValueError(
            "Input count validation failed; no substitute reference was used: "
            + "; ".join(failed)
        )

    for label, frame in (("Actual TabDiff Train", real), ("Synthetic", synthetic)):
        missing = frame[ALL_COLUMNS].isna().sum()
        if int(missing.sum()) != 0:
            raise ValueError(f"{label} contains missing values: {missing.to_dict()}")
        for column in NUMERICAL_COLUMNS:
            values = pd.to_numeric(frame[column], errors="coerce").to_numpy()
            if np.isnan(values).any() or not np.isfinite(values).all():
                raise ValueError(f"{label}.{column} contains NaN/Inf/non-numeric values")
        target_values = set(frame[TARGET].astype(int).unique().tolist())
        if target_values != {0, 1}:
            raise ValueError(f"{label}.{TARGET} is not exactly binary 0/1: {target_values}")


def print_input_summary(real: pd.DataFrame, synthetic: pd.DataFrame) -> None:
    print("PRIMARY COMPARISON")
    print(f"Real reference: {REAL_PATH.relative_to(PROJECT_ROOT)}")
    print(f"Synthetic: {SYNTHETIC_PATH.relative_to(PROJECT_ROOT)}")
    print("Privacy Holdout / External Real Test: not loaded")
    for label, frame in (("REAL", real), ("SYNTHETIC", synthetic)):
        print(f"\n{label} SHAPE: {frame.shape}")
        print(f"{label} FRAUD COUNTS:\n{frame[TARGET].value_counts().sort_index().to_string()}")
        print(f"{label} DTYPES:\n{frame.dtypes.to_string()}")


def subgroup_frames(
    real: pd.DataFrame, synthetic: pd.DataFrame, group_value: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    return real[real[TARGET] == group_value], synthetic[synthetic[TARGET] == group_value]


def numerical_conditional_metrics(
    real: pd.DataFrame, synthetic: pd.DataFrame
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for group, group_value in GROUPS.items():
        real_group, synthetic_group = subgroup_frames(real, synthetic, group_value)
        for feature in NUMERICAL_COLUMNS:
            real_values = real_group[feature].to_numpy(dtype=np.float64)
            synthetic_values = synthetic_group[feature].to_numpy(dtype=np.float64)
            ks_statistic = float(ks_2samp(real_values, synthetic_values).statistic)
            rows.append(
                {
                    "group": group,
                    "is_fraud": group_value,
                    "real_rows": len(real_group),
                    "synthetic_rows": len(synthetic_group),
                    "feature": feature,
                    "real_mean": float(np.mean(real_values)),
                    "synthetic_mean": float(np.mean(synthetic_values)),
                    "real_std": float(np.std(real_values, ddof=1)),
                    "synthetic_std": float(np.std(synthetic_values, ddof=1)),
                    "real_median": float(np.median(real_values)),
                    "synthetic_median": float(np.median(synthetic_values)),
                    "ks_statistic": ks_statistic,
                    "ks_complement": 1.0 - ks_statistic,
                    "wasserstein_distance": float(
                        wasserstein_distance(real_values, synthetic_values)
                    ),
                }
            )
    return pd.DataFrame(rows)


def categorical_distribution(
    real_series: pd.Series, synthetic_series: pd.Series
) -> tuple[pd.DataFrame, dict[str, object]]:
    # String labels make the union robust across integer/object categorical dtypes.
    real_labels = real_series.astype(str)
    synthetic_labels = synthetic_series.astype(str)
    real_counts = real_labels.value_counts(dropna=False)
    synthetic_counts = synthetic_labels.value_counts(dropna=False)
    real_category_set = set(real_counts.index)
    synthetic_category_set = set(synthetic_counts.index)
    categories = pd.Index(real_counts.index).union(pd.Index(synthetic_counts.index))
    real_counts = real_counts.reindex(categories, fill_value=0).astype(np.int64)
    synthetic_counts = synthetic_counts.reindex(categories, fill_value=0).astype(np.int64)
    real_props = real_counts / len(real_labels)
    synthetic_props = synthetic_counts / len(synthetic_labels)
    abs_diff = (real_props - synthetic_props).abs()
    distribution = pd.DataFrame(
        {
            "category": categories.astype(str),
            "real_count": real_counts.to_numpy(),
            "synthetic_count": synthetic_counts.to_numpy(),
            "real_proportion": real_props.to_numpy(dtype=float),
            "synthetic_proportion": synthetic_props.to_numpy(dtype=float),
            "absolute_proportion_difference": abs_diff.to_numpy(dtype=float),
        }
    )
    jsd = float(
        jensenshannon(
            real_props.to_numpy(dtype=float),
            synthetic_props.to_numpy(dtype=float),
            base=2,
        )
        ** 2
    )
    max_category = str(abs_diff.idxmax())
    summary = {
        "real_unique_count": int(real_counts.astype(bool).sum()),
        "synthetic_unique_count": int(synthetic_counts.astype(bool).sum()),
        "new_category_count": int(
            len(synthetic_category_set - real_category_set)
        ),
        "jsd": jsd,
        "total_variation_distance": float(0.5 * abs_diff.sum()),
        "max_category_proportion_difference": float(abs_diff.max()),
        "largest_difference_category": max_category,
        "real_proportion_at_largest_difference": float(real_props.loc[max_category]),
        "synthetic_proportion_at_largest_difference": float(
            synthetic_props.loc[max_category]
        ),
    }
    return distribution, summary


def categorical_conditional_metrics(
    real: pd.DataFrame, synthetic: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, pd.DataFrame]]:
    summary_rows: list[dict[str, object]] = []
    distribution_rows: list[pd.DataFrame] = []
    by_group: dict[str, pd.DataFrame] = {}
    for group, group_value in GROUPS.items():
        real_group, synthetic_group = subgroup_frames(real, synthetic, group_value)
        group_distributions: list[pd.DataFrame] = []
        for feature in CATEGORICAL_COLUMNS:
            distribution, summary = categorical_distribution(
                real_group[feature], synthetic_group[feature]
            )
            distribution.insert(0, "feature", feature)
            distribution.insert(0, "is_fraud", group_value)
            distribution.insert(0, "group", group)
            group_distributions.append(distribution)
            row = {
                "group": group,
                "is_fraud": group_value,
                "real_rows": len(real_group),
                "synthetic_rows": len(synthetic_group),
                "feature": feature,
            }
            row.update(summary)
            summary_rows.append(row)
        group_frame = pd.concat(group_distributions, ignore_index=True)
        by_group[group] = group_frame
        distribution_rows.append(group_frame)
    return (
        pd.DataFrame(summary_rows),
        pd.concat(distribution_rows, ignore_index=True),
        by_group,
    )


def load_marginal_results() -> tuple[pd.DataFrame, pd.DataFrame]:
    numerical_path = MARGINAL_DIR / "numerical_marginal.csv"
    categorical_path = MARGINAL_DIR / "categorical_marginal.csv"
    if not numerical_path.exists() or not categorical_path.exists():
        raise FileNotFoundError(
            "Required prior marginal outputs are missing: "
            f"{numerical_path} and/or {categorical_path}"
        )
    numerical = pd.read_csv(numerical_path)
    categorical = pd.read_csv(categorical_path)
    return numerical, categorical


def marginal_to_fraud_comparisons(
    numerical_fraud: pd.DataFrame,
    categorical_fraud: pd.DataFrame,
    marginal_numerical: pd.DataFrame,
    marginal_categorical: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    marginal_num = marginal_numerical[["column", "ks_complement"]].rename(
        columns={"column": "feature", "ks_complement": "marginal_ks_complement"}
    )
    fraud_num = numerical_fraud[numerical_fraud["group"] == "fraud"][
        ["feature", "ks_complement"]
    ].rename(columns={"ks_complement": "fraud_ks_complement"})
    numerical = marginal_num.merge(fraud_num, on="feature", how="inner")
    numerical["conditional_drop"] = (
        numerical["marginal_ks_complement"] - numerical["fraud_ks_complement"]
    )
    numerical = numerical.sort_values(
        "conditional_drop", ascending=False, ignore_index=True
    )

    marginal_cat = marginal_categorical[
        marginal_categorical["column"].isin(CATEGORICAL_COLUMNS)
    ][["column", "jsd"]].rename(
        columns={"column": "feature", "jsd": "marginal_jsd"}
    )
    fraud_cat = categorical_fraud[categorical_fraud["group"] == "fraud"][
        ["feature", "jsd"]
    ].rename(columns={"jsd": "fraud_jsd"})
    categorical = marginal_cat.merge(fraud_cat, on="feature", how="inner")
    categorical["jsd_increase"] = categorical["fraud_jsd"] - categorical["marginal_jsd"]
    categorical = categorical.sort_values(
        "jsd_increase", ascending=False, ignore_index=True
    )
    return numerical, categorical


def bootstrap_ks_complement(
    real_values: np.ndarray,
    synthetic_values: np.ndarray,
    replicates: int,
    rng: np.random.Generator,
) -> np.ndarray:
    results = np.empty(replicates, dtype=float)
    for index in range(replicates):
        real_sample = real_values[
            rng.integers(0, len(real_values), size=len(real_values))
        ]
        synthetic_sample = synthetic_values[
            rng.integers(0, len(synthetic_values), size=len(synthetic_values))
        ]
        results[index] = 1.0 - float(ks_2samp(real_sample, synthetic_sample).statistic)
    return results


def bootstrap_jsd(
    real_values: np.ndarray,
    synthetic_values: np.ndarray,
    replicates: int,
    rng: np.random.Generator,
) -> np.ndarray:
    # Both inputs are string labels. np.unique gives one stable, duplicate-free
    # support for the full Real/Synthetic union, including synthetic-only values.
    all_values = np.concatenate([real_values, synthetic_values])
    categories, encoded_all = np.unique(all_values, return_inverse=True)
    real_labels = encoded_all[: len(real_values)]
    synthetic_labels = encoded_all[len(real_values) :]
    category_count = len(categories)
    results = np.empty(replicates, dtype=float)
    for index in range(replicates):
        real_sample = real_labels[
            rng.integers(0, len(real_labels), size=len(real_labels))
        ]
        synthetic_sample = synthetic_labels[
            rng.integers(0, len(synthetic_labels), size=len(synthetic_labels))
        ]
        real_probs = np.bincount(real_sample, minlength=category_count).astype(float)
        synthetic_probs = np.bincount(
            synthetic_sample, minlength=category_count
        ).astype(float)
        real_probs /= len(real_sample)
        synthetic_probs /= len(synthetic_sample)
        results[index] = float(
            jensenshannon(real_probs, synthetic_probs, base=2) ** 2
        )
    return results


def bootstrap_fraud_metrics(
    real: pd.DataFrame,
    synthetic: pd.DataFrame,
    replicates: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    real_group, synthetic_group = subgroup_frames(real, synthetic, 1)
    rng = np.random.default_rng(seed)
    numerical_rows: list[dict[str, object]] = []
    categorical_rows: list[dict[str, object]] = []

    for feature in NUMERICAL_COLUMNS:
        real_values = real_group[feature].to_numpy(dtype=np.float64)
        synthetic_values = synthetic_group[feature].to_numpy(dtype=np.float64)
        observed = 1.0 - float(ks_2samp(real_values, synthetic_values).statistic)
        values = bootstrap_ks_complement(
            real_values, synthetic_values, replicates, rng
        )
        numerical_rows.append(
            {
                "group": "fraud",
                "metric": "ks_complement",
                "feature": feature,
                "observed_value": observed,
                "ci_lower": float(np.quantile(values, 0.025)),
                "ci_upper": float(np.quantile(values, 0.975)),
                "bootstrap_mean": float(np.mean(values)),
                "bootstrap_std": float(np.std(values, ddof=1)),
                "bootstrap_min": float(np.min(values)),
                "bootstrap_max": float(np.max(values)),
                "bootstrap_replicates": replicates,
                "seed": seed,
            }
        )

    for feature in CATEGORICAL_COLUMNS:
        real_values = real_group[feature].astype(str).to_numpy()
        synthetic_values = synthetic_group[feature].astype(str).to_numpy()
        observed_distribution, observed_summary = categorical_distribution(
            pd.Series(real_values), pd.Series(synthetic_values)
        )
        del observed_distribution
        values = bootstrap_jsd(real_values, synthetic_values, replicates, rng)
        categorical_rows.append(
            {
                "group": "fraud",
                "metric": "jsd",
                "feature": feature,
                "observed_value": float(observed_summary["jsd"]),
                "ci_lower": float(np.quantile(values, 0.025)),
                "ci_upper": float(np.quantile(values, 0.975)),
                "bootstrap_mean": float(np.mean(values)),
                "bootstrap_std": float(np.std(values, ddof=1)),
                "bootstrap_min": float(np.min(values)),
                "bootstrap_max": float(np.max(values)),
                "bootstrap_replicates": replicates,
                "seed": seed,
            }
        )
    return pd.DataFrame(numerical_rows), pd.DataFrame(categorical_rows)


def group_summary(
    numerical: pd.DataFrame, categorical: pd.DataFrame, group: str
) -> pd.DataFrame:
    num = numerical[numerical["group"] == group].copy()
    cat = categorical[categorical["group"] == group].copy()
    num_worst = num.loc[num["ks_complement"].idxmin()]
    num_best = num.loc[num["ks_complement"].idxmax()]
    cat_worst = cat.loc[cat["jsd"].idxmax()]
    return pd.DataFrame(
        [
            {
                "group": group,
                "metric_family": "numerical",
                "main_metric": "ks_complement",
                "mean": float(num["ks_complement"].mean()),
                "median": float(num["ks_complement"].median()),
                "minimum": float(num["ks_complement"].min()),
                "worst_feature": num_worst["feature"],
                "worst_value": float(num_worst["ks_complement"]),
                "maximum": float(num["ks_complement"].max()),
                "best_feature": num_best["feature"],
                "best_value": float(num_best["ks_complement"]),
            },
            {
                "group": group,
                "metric_family": "categorical",
                "main_metric": "jsd",
                "mean": float(cat["jsd"].mean()),
                "median": float(cat["jsd"].median()),
                "minimum": float(cat["jsd"].min()),
                "worst_feature": cat_worst["feature"],
                "worst_value": float(cat_worst["jsd"]),
                "maximum": float(cat["jsd"].max()),
                "best_feature": cat.loc[cat["jsd"].idxmin(), "feature"],
                "best_value": float(cat["jsd"].min()),
            },
        ]
    )


def sample_for_plot(values: np.ndarray, seed_offset: int) -> np.ndarray:
    if len(values) <= PLOT_SAMPLE_SIZE:
        return values
    rng = np.random.default_rng(RANDOM_SEED + seed_offset)
    indices = rng.choice(len(values), size=PLOT_SAMPLE_SIZE, replace=False)
    return values[indices]


def save_numeric_plots(
    real: pd.DataFrame,
    synthetic: pd.DataFrame,
    group: str,
    group_value: int,
    features: list[str],
    prefix: str,
) -> None:
    real_group, synthetic_group = subgroup_frames(real, synthetic, group_value)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    for feature_index, feature in enumerate(features):
        real_values = sample_for_plot(
            real_group[feature].to_numpy(dtype=float), feature_index
        )
        synthetic_values = sample_for_plot(
            synthetic_group[feature].to_numpy(dtype=float), feature_index + 100
        )
        numeric_histogram_svg(
            f"{group.title()} conditional {feature}",
            real_values,
            synthetic_values,
            PLOTS_DIR / f"{prefix}_{feature}_histogram.svg",
        )
        numeric_ecdf_svg(
            f"{group.title()} conditional {feature}",
            real_values,
            synthetic_values,
            PLOTS_DIR / f"{prefix}_{feature}_ecdf.svg",
        )


def save_categorical_plots(
    real: pd.DataFrame,
    synthetic: pd.DataFrame,
    group: str,
    group_value: int,
    features: list[str],
    prefix: str,
) -> None:
    real_group, synthetic_group = subgroup_frames(real, synthetic, group_value)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    for feature in features:
        categorical_svg(
            f"{group.title()} conditional {feature}",
            real_group[feature],
            synthetic_group[feature],
            PLOTS_DIR / f"{prefix}_{feature}_top20_proportions.svg",
            top20_only=True,
        )


def save_schema_summary(real: pd.DataFrame, synthetic: pd.DataFrame) -> None:
    rows = []
    for label, frame in (("real", real), ("synthetic", synthetic)):
        for index, column in enumerate(frame.columns):
            rows.append(
                {
                    "dataset": label,
                    "row_count": len(frame),
                    "column_index": index,
                    "column": column,
                    "dtype": str(frame[column].dtype),
                }
            )
    write_csv(pd.DataFrame(rows), "input_schema.csv")


def print_results(
    real: pd.DataFrame,
    synthetic: pd.DataFrame,
    numerical: pd.DataFrame,
    categorical: pd.DataFrame,
    num_drop: pd.DataFrame,
    cat_increase: pd.DataFrame,
    bootstrap_num: pd.DataFrame,
    bootstrap_cat: pd.DataFrame,
) -> None:
    fraud_num = numerical[numerical["group"] == "fraud"]
    normal_num = numerical[numerical["group"] == "normal"]
    fraud_cat = categorical[categorical["group"] == "fraud"]
    normal_cat = categorical[categorical["group"] == "normal"]
    print("\nSAMPLE SIZE")
    print(
        f"Real Fraud={int((real[TARGET] == 1).sum())}; "
        f"Synthetic Fraud={int((synthetic[TARGET] == 1).sum())}; "
        f"Real Normal={int((real[TARGET] == 0).sum())}; "
        f"Synthetic Normal={int((synthetic[TARGET] == 0).sum())}"
    )
    print("\nFRAUD NUMERICAL")
    print(
        f"Mean KS Complement={fraud_num['ks_complement'].mean():.6f}; "
        f"Median={fraud_num['ks_complement'].median():.6f}; "
        f"Worst={fraud_num.loc[fraud_num['ks_complement'].idxmin(), 'feature']} "
        f"({fraud_num['ks_complement'].min():.6f}); "
        f"Best={fraud_num.loc[fraud_num['ks_complement'].idxmax(), 'feature']} "
        f"({fraud_num['ks_complement'].max():.6f})"
    )
    print("\nLARGEST MARGINAL -> FRAUD NUMERICAL DROPS")
    print(num_drop.head(3).to_string(index=False))
    print("\nFRAUD CATEGORICAL")
    fraud_cat_worst = fraud_cat.loc[fraud_cat["jsd"].idxmax()]
    print(
        f"Mean JSD={fraud_cat['jsd'].mean():.6f}; "
        f"Median={fraud_cat['jsd'].median():.6f}; "
        f"Maximum={fraud_cat_worst['feature']} ({fraud_cat_worst['jsd']:.6f}); "
        f"largest category difference={fraud_cat_worst['largest_difference_category']} "
        f"({fraud_cat_worst['max_category_proportion_difference']:.6f})"
    )
    print("\nLARGEST MARGINAL -> FRAUD CATEGORICAL JSD INCREASES")
    print(cat_increase.head(3).to_string(index=False))
    print("\nNORMAL")
    print(
        f"Mean Numerical KS={normal_num['ks_complement'].mean():.6f}; "
        f"Worst Numerical={normal_num.loc[normal_num['ks_complement'].idxmin(), 'feature']} "
        f"({normal_num['ks_complement'].min():.6f}); "
        f"Mean Categorical JSD={normal_cat['jsd'].mean():.6f}; "
        f"Maximum Categorical={normal_cat.loc[normal_cat['jsd'].idxmax(), 'feature']} "
        f"({normal_cat['jsd'].max():.6f})"
    )
    print("\nFRAUD BOOTSTRAP 95% CI")
    print(
        bootstrap_num[["feature", "observed_value", "ci_lower", "ci_upper"]]
        .to_string(index=False)
    )
    print(
        bootstrap_cat[["feature", "observed_value", "ci_lower", "ci_upper"]]
        .to_string(index=False)
    )


def main() -> None:
    started_at = utc_now()
    real, synthetic = read_inputs()
    validate_inputs(real, synthetic)
    print_input_summary(real, synthetic)
    print("\nValidation: schema, counts, missing values, NaN/Inf, and binary target passed")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    save_schema_summary(real, synthetic)

    numerical = numerical_conditional_metrics(real, synthetic)
    categorical, categorical_distributions, distributions_by_group = (
        categorical_conditional_metrics(real, synthetic)
    )
    marginal_numerical, marginal_categorical = load_marginal_results()
    num_drop, cat_increase = marginal_to_fraud_comparisons(
        numerical, categorical, marginal_numerical, marginal_categorical
    )

    print(
        f"\nBootstrap: fraud subgroup only, repetitions={BOOTSTRAP_REPLICATES}, "
        f"seed={RANDOM_SEED}"
    )
    bootstrap_num, bootstrap_cat = bootstrap_fraud_metrics(
        real, synthetic, BOOTSTRAP_REPLICATES, RANDOM_SEED
    )

    write_csv(
        numerical[numerical["group"] == "fraud"],
        "fraud_numerical_conditional.csv",
    )
    write_csv(
        numerical[numerical["group"] == "normal"],
        "normal_numerical_conditional.csv",
    )
    write_csv(
        categorical[categorical["group"] == "fraud"],
        "fraud_categorical_conditional.csv",
    )
    write_csv(
        categorical[categorical["group"] == "normal"],
        "normal_categorical_conditional.csv",
    )
    write_csv(
        categorical_distributions[categorical_distributions["group"] == "fraud"],
        "fraud_categorical_distributions.csv",
    )
    write_csv(
        categorical_distributions[categorical_distributions["group"] == "normal"],
        "normal_categorical_distributions.csv",
    )
    write_csv(num_drop, "marginal_to_fraud_numerical_drop.csv")
    write_csv(cat_increase, "marginal_to_fraud_categorical_increase.csv")
    write_csv(bootstrap_num, "fraud_numerical_bootstrap_ci.csv")
    write_csv(bootstrap_cat, "fraud_categorical_bootstrap_ci.csv")

    summary_frames = [
        group_summary(numerical, categorical, "fraud"),
        group_summary(numerical, categorical, "normal"),
    ]
    summary = pd.concat(summary_frames, ignore_index=True)
    write_csv(summary, "conditional_summary.csv")
    write_csv(summary[summary["group"] == "fraud"], "fraud_summary.csv")
    write_csv(summary[summary["group"] == "normal"], "normal_summary.csv")

    fraud_num = numerical[numerical["group"] == "fraud"]
    normal_num = numerical[numerical["group"] == "normal"]
    fraud_cat = categorical[categorical["group"] == "fraud"]
    normal_cat = categorical[categorical["group"] == "normal"]
    normal_worst_num = [
        normal_num.loc[normal_num["ks_complement"].idxmin(), "feature"]
    ]
    normal_worst_cat = [normal_cat.loc[normal_cat["jsd"].idxmax(), "feature"]]

    # Fraud plots cover every feature; normal plots are limited to worst features.
    save_numeric_plots(
        real,
        synthetic,
        "fraud",
        1,
        NUMERICAL_COLUMNS,
        "fraud",
    )
    save_categorical_plots(
        real,
        synthetic,
        "fraud",
        1,
        CATEGORICAL_COLUMNS,
        "fraud",
    )
    save_numeric_plots(
        real,
        synthetic,
        "normal",
        0,
        normal_worst_num,
        "normal_worst",
    )
    save_categorical_plots(
        real,
        synthetic,
        "normal",
        0,
        normal_worst_cat,
        "normal_worst",
    )

    finished_at = utc_now()
    metadata = {
        "analysis": "fraud_detection conditional fidelity",
        "started_at_utc": started_at,
        "finished_at_utc": finished_at,
        "real_path": str(REAL_PATH),
        "synthetic_path": str(SYNTHETIC_PATH),
        "marginal_reference_dir": str(MARGINAL_DIR),
        "output_dir": str(OUTPUT_DIR),
        "real_rows": int(len(real)),
        "synthetic_rows": int(len(synthetic)),
        "real_fraud_rows": int((real[TARGET] == 1).sum()),
        "synthetic_fraud_rows": int((synthetic[TARGET] == 1).sum()),
        "real_normal_rows": int((real[TARGET] == 0).sum()),
        "synthetic_normal_rows": int((synthetic[TARGET] == 0).sum()),
        "numerical_columns": NUMERICAL_COLUMNS,
        "categorical_columns": CATEGORICAL_COLUMNS,
        "target": TARGET,
        "metrics_use_full_rows": True,
        "plot_sample_size_cap": PLOT_SAMPLE_SIZE,
        "bootstrap_group": "fraud only",
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "random_seed": RANDOM_SEED,
        "categorical_jsd_definition": "scipy jensenshannon squared, base=2",
        "categorical_distribution_support": "union of Real and Synthetic categories",
        "categorical_plot_rule": "Real subgroup top 20 categories only",
        "privacy_holdout_loaded": False,
        "external_real_test_loaded": False,
        "sdmetrics_run": False,
        "c2st_run": False,
        "tstr_run": False,
        "dcr_run": False,
        "anonymeter_run": False,
        "python": sys.version,
        "platform": platform.platform(),
        "package_versions": {
            "pandas": package_version("pandas"),
            "numpy": package_version("numpy"),
            "scipy": package_version("scipy"),
            "matplotlib": package_version("matplotlib"),
        },
    }
    (OUTPUT_DIR / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print_results(
        real,
        synthetic,
        numerical,
        categorical,
        num_drop,
        cat_increase,
        bootstrap_num,
        bootstrap_cat,
    )
    print(f"\nResults written to: {OUTPUT_DIR}")
    print(f"Plots written to: {PLOTS_DIR}")


if __name__ == "__main__":
    main()
