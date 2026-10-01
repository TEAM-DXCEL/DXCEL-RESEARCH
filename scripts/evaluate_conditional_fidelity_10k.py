"""Evaluate conditional distribution fidelity by the is_fraud subgroup.

Primary comparison:
    Real:      TabDiff/data/credit_fraud_10k/train.csv (7,200 rows)
    Synthetic: data/synthetic/credit_fraud_10k/tabdiff_final_8000.csv (8,000 rows)

The analysis is restricted to Real-vs-Synthetic comparisons within
is_fraud=0 and is_fraud=1. It does not load external holdout/test data and
does not run utility, privacy, or class-conditional dependency evaluations.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, wasserstein_distance

from evaluate_marginal_fidelity_10k import (
    categorical_bar_svg,
    distribution_for_column,
    numeric_ecdf_svg,
    numeric_histogram_svg,
)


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
TARGET_COLUMN = "is_fraud"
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
GROUPS = {"normal": 0, "fraud": 1}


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
        default=Path("results/fidelity/credit_fraud_10k/conditional"),
    )
    parser.add_argument(
        "--bootstrap-replicates",
        type=int,
        default=2000,
        help="Number of fraud-subgroup bootstrap replicates for 95%% CIs.",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def validate_inputs(real: pd.DataFrame, synthetic: pd.DataFrame) -> None:
    expected = set(ALL_COLUMNS)
    for name, frame in (("real", real), ("synthetic", synthetic)):
        if set(frame.columns) != expected:
            raise ValueError(
                f"{name} columns do not match expected schema. "
                f"Expected {ALL_COLUMNS}, got {frame.columns.tolist()}"
            )
        missing = frame[ALL_COLUMNS].isna().sum()
        if int(missing.sum()) != 0:
            raise ValueError(f"{name} contains missing values: {missing.to_dict()}")
        for column in NUMERICAL_COLUMNS:
            values = pd.to_numeric(frame[column], errors="coerce").to_numpy()
            if np.isnan(values).any() or not np.isfinite(values).all():
                raise ValueError(
                    f"{name}.{column} contains non-numeric, NaN, or infinite values"
                )
        target_values = set(frame[TARGET_COLUMN].astype(int).unique().tolist())
        if target_values != {0, 1}:
            raise ValueError(f"{name}.{TARGET_COLUMN} is not exactly binary 0/1: {target_values}")


def print_input_summary(real: pd.DataFrame, synthetic: pd.DataFrame) -> None:
    print("PRIMARY COMPARISON")
    print("Real reference: TabDiff/data/credit_fraud_10k/train.csv")
    print("Synthetic: data/synthetic/credit_fraud_10k/tabdiff_final_8000.csv")
    print("External Privacy Holdout / External Real Test: not loaded")
    for name, frame in (("REAL", real), ("SYNTHETIC", synthetic)):
        print(f"\n{name} SHAPE: {frame.shape}")
        print(f"{name} COLUMNS: {frame.columns.tolist()}")
        print(f"{name} DTYPES:\n{frame.dtypes.to_string()}")


def subgroup_frames(
    real: pd.DataFrame, synthetic: pd.DataFrame, group_value: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    real_group = real[real[TARGET_COLUMN] == group_value].copy()
    synthetic_group = synthetic[synthetic[TARGET_COLUMN] == group_value].copy()
    return real_group, synthetic_group


def numerical_conditional_metrics(
    real: pd.DataFrame, synthetic: pd.DataFrame
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for group_name, group_value in GROUPS.items():
        real_group, synthetic_group = subgroup_frames(real, synthetic, group_value)
        for feature in NUMERICAL_COLUMNS:
            real_values = real_group[feature].astype(float).to_numpy()
            synthetic_values = synthetic_group[feature].astype(float).to_numpy()
            ks_statistic = float(ks_2samp(real_values, synthetic_values).statistic)
            rows.append(
                {
                    "group": group_name,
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
                    "real_q25": float(np.quantile(real_values, 0.25)),
                    "synthetic_q25": float(np.quantile(synthetic_values, 0.25)),
                    "real_q75": float(np.quantile(real_values, 0.75)),
                    "synthetic_q75": float(np.quantile(synthetic_values, 0.75)),
                    "real_min": float(np.min(real_values)),
                    "synthetic_min": float(np.min(synthetic_values)),
                    "real_max": float(np.max(real_values)),
                    "synthetic_max": float(np.max(synthetic_values)),
                    "ks_statistic": ks_statistic,
                    "ks_complement": 1.0 - ks_statistic,
                    "wasserstein_distance": float(
                        wasserstein_distance(real_values, synthetic_values)
                    ),
                }
            )
    return pd.DataFrame(rows)


def categorical_conditional_metrics(
    real: pd.DataFrame, synthetic: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    summary_rows: list[dict[str, object]] = []
    distribution_frames: list[pd.DataFrame] = []
    for group_name, group_value in GROUPS.items():
        real_group, synthetic_group = subgroup_frames(real, synthetic, group_value)
        for feature in CATEGORICAL_COLUMNS:
            distribution, summary = distribution_for_column(
                real_group[feature], synthetic_group[feature]
            )
            distribution = distribution.rename(columns={"column": "feature"}).copy()
            distribution.insert(0, "group", group_name)
            distribution.insert(1, "is_fraud", group_value)
            distribution_frames.append(distribution)
            largest_row = distribution.loc[
                distribution["proportion_abs_difference"].idxmax()
            ]
            summary_rows.append(
                {
                    "group": group_name,
                    "is_fraud": group_value,
                    "real_rows": len(real_group),
                    "synthetic_rows": len(synthetic_group),
                    "feature": feature,
                    "real_unique_count": summary["real_unique_count"],
                    "synthetic_unique_count": summary["synthetic_unique_count"],
                    "new_category_count": summary["new_category_count"],
                    "new_categories": summary["new_categories"],
                    "js_divergence": summary["js_divergence"],
                    "max_category_proportion_abs_difference": summary[
                        "max_category_proportion_abs_difference"
                    ],
                    "largest_difference_category": largest_row["category"],
                }
            )
    return pd.DataFrame(summary_rows), pd.concat(
        distribution_frames, ignore_index=True
    )


def bootstrap_numerical_ks_complement(
    real_values: np.ndarray,
    synthetic_values: np.ndarray,
    replicates: int,
    rng: np.random.Generator,
) -> tuple[float, float]:
    values = np.empty(replicates, dtype=float)
    for index in range(replicates):
        real_sample = rng.choice(real_values, size=len(real_values), replace=True)
        synthetic_sample = rng.choice(
            synthetic_values, size=len(synthetic_values), replace=True
        )
        values[index] = 1.0 - float(
            ks_2samp(real_sample, synthetic_sample).statistic
        )
    return float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))


def bootstrap_categorical_difference(
    real_values: np.ndarray,
    synthetic_values: np.ndarray,
    category: str,
    category_key,
    replicates: int,
    rng: np.random.Generator,
) -> tuple[float, float]:
    real_indicator = np.array(
        [category_key(value) == category for value in real_values], dtype=float
    )
    synthetic_indicator = np.array(
        [category_key(value) == category for value in synthetic_values], dtype=float
    )
    real_samples = rng.choice(
        real_indicator, size=(replicates, len(real_indicator)), replace=True
    ).mean(axis=1)
    synthetic_samples = rng.choice(
        synthetic_indicator,
        size=(replicates, len(synthetic_indicator)),
        replace=True,
    ).mean(axis=1)
    differences = np.abs(real_samples - synthetic_samples)
    return float(np.quantile(differences, 0.025)), float(np.quantile(differences, 0.975))


def bootstrap_fraud_metrics(
    real: pd.DataFrame,
    synthetic: pd.DataFrame,
    replicates: int,
    seed: int,
) -> pd.DataFrame:
    real_group, synthetic_group = subgroup_frames(real, synthetic, 1)
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []

    for feature in NUMERICAL_COLUMNS:
        real_values = real_group[feature].astype(float).to_numpy()
        synthetic_values = synthetic_group[feature].astype(float).to_numpy()
        observed = 1.0 - float(ks_2samp(real_values, synthetic_values).statistic)
        lower, upper = bootstrap_numerical_ks_complement(
            real_values, synthetic_values, replicates, rng
        )
        rows.append(
            {
                "group": "fraud",
                "metric_type": "numerical_ks_complement",
                "feature": feature,
                "category": "",
                "observed_value": observed,
                "ci_lower": lower,
                "ci_upper": upper,
                "bootstrap_replicates": replicates,
                "seed": seed,
            }
        )

    for feature in CATEGORICAL_COLUMNS:
        real_values = real_group[feature].to_numpy()
        synthetic_values = synthetic_group[feature].to_numpy()
        distribution, _ = distribution_for_column(
            real_group[feature], synthetic_group[feature]
        )
        for category in distribution["category"].tolist():
            observed_row = distribution[distribution["category"] == category].iloc[0]
            observed = float(observed_row["proportion_abs_difference"])
            lower, upper = bootstrap_categorical_difference(
                real_values,
                synthetic_values,
                category,
                lambda value: str(value),
                replicates,
                rng,
            )
            rows.append(
                {
                    "group": "fraud",
                    "metric_type": "categorical_proportion_difference",
                    "feature": feature,
                    "category": category,
                    "observed_value": observed,
                    "ci_lower": lower,
                    "ci_upper": upper,
                    "bootstrap_replicates": replicates,
                    "seed": seed,
                }
            )
    return pd.DataFrame(rows)


def build_group_summary(
    group_name: str,
    group_value: int,
    numerical: pd.DataFrame,
    categorical: pd.DataFrame,
) -> pd.DataFrame:
    numerical_group = numerical[numerical["group"] == group_name].copy()
    categorical_group = categorical[categorical["group"] == group_name].copy()
    numerical_row = numerical_group.loc[numerical_group["ks_statistic"].idxmax()]
    categorical_row = categorical_group.loc[
        categorical_group["max_category_proportion_abs_difference"].idxmax()
    ]
    return pd.DataFrame(
        [
            {
                "group": group_name,
                "is_fraud": group_value,
                "real_rows": int(numerical_group.iloc[0]["real_rows"]),
                "synthetic_rows": int(numerical_group.iloc[0]["synthetic_rows"]),
                "largest_numerical_feature_by_ks_statistic": numerical_row["feature"],
                "largest_numerical_ks_statistic": numerical_row["ks_statistic"],
                "largest_numerical_ks_complement": numerical_row["ks_complement"],
                "largest_numerical_wasserstein_feature": numerical_group.loc[
                    numerical_group["wasserstein_distance"].idxmax(), "feature"
                ],
                "largest_numerical_wasserstein": numerical_group[
                    "wasserstein_distance"
                ].max(),
                "largest_categorical_feature": categorical_row["feature"],
                "largest_categorical_category": categorical_row[
                    "largest_difference_category"
                ],
                "largest_categorical_proportion_difference": categorical_row[
                    "max_category_proportion_abs_difference"
                ],
                "largest_categorical_js_divergence": categorical_row["js_divergence"],
            }
        ]
    )


def write_group_plots(
    real: pd.DataFrame,
    synthetic: pd.DataFrame,
    categorical_distributions: pd.DataFrame,
    plots_dir: Path,
) -> None:
    for group_name, group_value in GROUPS.items():
        group_dir = plots_dir / group_name
        group_dir.mkdir(parents=True, exist_ok=True)
        real_group, synthetic_group = subgroup_frames(real, synthetic, group_value)
        title_prefix = group_name.capitalize()
        for feature in NUMERICAL_COLUMNS:
            real_values = real_group[feature].astype(float).to_numpy()
            synthetic_values = synthetic_group[feature].astype(float).to_numpy()
            numeric_histogram_svg(
                group_dir / f"numeric_{feature}_histogram.svg",
                f"{title_prefix} | {feature}",
                real_values,
                synthetic_values,
            )
            numeric_ecdf_svg(
                group_dir / f"numeric_{feature}_ecdf.svg",
                f"{title_prefix} | {feature}",
                real_values,
                synthetic_values,
            )
        for feature in CATEGORICAL_COLUMNS:
            distribution = categorical_distributions[
                (categorical_distributions["group"] == group_name)
                & (categorical_distributions["feature"] == feature)
            ].copy()
            categorical_bar_svg(
                group_dir / f"categorical_{feature}_proportion.svg",
                f"{title_prefix} | {feature}",
                distribution.rename(columns={"feature": "column"}),
            )


def print_results(
    real: pd.DataFrame,
    synthetic: pd.DataFrame,
    numerical: pd.DataFrame,
    categorical: pd.DataFrame,
    categorical_distributions: pd.DataFrame,
    bootstrap: pd.DataFrame,
) -> None:
    print("\nSUBGROUP COUNTS")
    for group_name, group_value in GROUPS.items():
        real_count = int((real[TARGET_COLUMN] == group_value).sum())
        synthetic_count = int((synthetic[TARGET_COLUMN] == group_value).sum())
        print(
            f"{group_name}: Real={real_count}, Synthetic={synthetic_count} "
            f"(is_fraud={group_value})"
        )

    fraud_numerical = numerical[numerical["group"] == "fraud"]
    print("\nFRAUD NUMERICAL SUMMARY")
    print(
        fraud_numerical[
            [
                "feature",
                "real_mean",
                "synthetic_mean",
                "real_std",
                "synthetic_std",
                "ks_statistic",
                "ks_complement",
                "wasserstein_distance",
            ]
        ].to_string(index=False, float_format=lambda value: f"{value:.6f}")
    )
    print("\nFRAUD CATEGORICAL SUMMARY")
    print(
        categorical[categorical["group"] == "fraud"]
        [[
            "feature",
            "js_divergence",
            "max_category_proportion_abs_difference",
            "largest_difference_category",
        ]]
        .to_string(index=False, float_format=lambda value: f"{value:.6f}")
    )
    print("\nFRAUD CATEGORICAL DISTRIBUTIONS")
    print(
        categorical_distributions[categorical_distributions["group"] == "fraud"]
        [[
            "feature",
            "category",
            "real_proportion",
            "synthetic_proportion",
            "proportion_abs_difference",
        ]]
        .to_string(index=False, float_format=lambda value: f"{value:.6f}")
    )
    print("\nFRAUD BOOTSTRAP 95% CI")
    print(bootstrap.to_string(index=False, float_format=lambda value: f"{value:.6f}"))


def main() -> None:
    args = parse_args()
    real_path = args.real_path.resolve()
    synthetic_path = args.synthetic_path.resolve()
    output_dir = args.output_dir.resolve()
    if args.bootstrap_replicates < 100:
        raise ValueError("Use at least 100 bootstrap replicates for a 95% CI.")
    if not real_path.is_file():
        raise FileNotFoundError(f"Real reference not found: {real_path}")
    if not synthetic_path.is_file():
        raise FileNotFoundError(f"Synthetic dataset not found: {synthetic_path}")

    real = pd.read_csv(real_path)
    synthetic = pd.read_csv(synthetic_path)
    print_input_summary(real, synthetic)
    validate_inputs(real, synthetic)

    numerical = numerical_conditional_metrics(real, synthetic)
    categorical, categorical_distributions = categorical_conditional_metrics(
        real, synthetic
    )
    bootstrap = bootstrap_fraud_metrics(
        real, synthetic, args.bootstrap_replicates, args.seed
    )
    fraud_summary = build_group_summary(
        "fraud", 1, numerical, categorical
    )
    normal_summary = build_group_summary(
        "normal", 0, numerical, categorical
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    numerical.to_csv(output_dir / "numerical_conditional_metrics.csv", index=False)
    categorical.to_csv(output_dir / "categorical_conditional_metrics.csv", index=False)
    categorical_distributions.to_csv(
        output_dir / "categorical_conditional_distributions.csv", index=False
    )
    fraud_summary.to_csv(output_dir / "fraud_summary.csv", index=False)
    normal_summary.to_csv(output_dir / "normal_summary.csv", index=False)
    bootstrap.to_csv(output_dir / "fraud_bootstrap_ci.csv", index=False)
    metadata = {
        "comparison": "conditional actual TabDiff train vs final synthetic",
        "real_path": str(real_path),
        "synthetic_path": str(synthetic_path),
        "real_rows": len(real),
        "synthetic_rows": len(synthetic),
        "groups": {name: value for name, value in GROUPS.items()},
        "numerical_columns": NUMERICAL_COLUMNS,
        "categorical_columns": CATEGORICAL_COLUMNS,
        "target_column": TARGET_COLUMN,
        "transaction_hour_treated_as": "categorical",
        "bootstrap_group": "fraud",
        "bootstrap_replicates": args.bootstrap_replicates,
        "bootstrap_seed": args.seed,
        "external_privacy_holdout_loaded": False,
        "external_real_test_loaded": False,
        "tstr_evaluated": False,
        "sdmetrics_evaluated": False,
        "c2st_evaluated": False,
        "dcr_evaluated": False,
        "privacy_evaluated": False,
        "plot_format": "svg",
    }
    (output_dir / "run_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_group_plots(
        real,
        synthetic,
        categorical_distributions,
        output_dir / "plots",
    )
    print_results(
        real,
        synthetic,
        numerical,
        categorical,
        categorical_distributions,
        bootstrap,
    )
    print(f"\nOUTPUT_DIR: {output_dir}")
    print("OUTPUT_FILES:")
    for path in sorted(output_dir.rglob("*")):
        if path.is_file():
            print(path)
    print(
        "\nNot evaluated: TSTR, XGBoost retraining, SDMetrics Quality Report, C2ST, "
        "DCR, Anonymeter, Privacy Holdout, External Real Test, privacy evaluation"
    )


if __name__ == "__main__":
    main()
