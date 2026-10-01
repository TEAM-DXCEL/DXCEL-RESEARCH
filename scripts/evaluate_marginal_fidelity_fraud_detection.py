#!/usr/bin/env python3
"""Evaluate column-level marginal fidelity for the fraud_detection experiment.

Only the Actual TabDiff Train subset and the final synthetic CSV are read.
All numerical/categorical metrics use the complete data.  SVG plots use a
fixed seed-42 sample only for rendering.
"""

from __future__ import annotations

import html
import json
import platform
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, wasserstein_distance
from scipy.spatial.distance import jensenshannon


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REAL_PATH = PROJECT_ROOT / "TabDiff/data/fraud_detection/train.csv"
SYNTHETIC_PATH = PROJECT_ROOT / (
    "data/synthetic/fraud_detection/tabdiff_final_1167007.csv"
)
OUTPUT_DIR = PROJECT_ROOT / "results/fidelity/fraud_detection/marginal"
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
CATEGORICAL_FEATURE_COLUMNS = [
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
ALL_COLUMNS = NUMERICAL_COLUMNS + CATEGORICAL_FEATURE_COLUMNS + [TARGET]
PLOT_SAMPLE_SIZE = 100_000
RANDOM_SEED = 42
EXPECTED_SYNTHETIC_FRAUD = 11_633


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def safe_filename(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_")


def write_csv(df: pd.DataFrame, filename: str) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_DIR / filename, index=False)


def require_schema(df: pd.DataFrame, expected: list[str], label: str) -> None:
    if list(df.columns) != expected:
        raise ValueError(
            f"{label} schema mismatch. Expected {expected}, got {list(df.columns)}"
        )


def validate_input_counts(real: pd.DataFrame, synthetic: pd.DataFrame) -> None:
    expected_real_rows = 1_050_306
    expected_real_fraud = 6_099
    expected_synthetic_rows = 1_167_007
    expected_synthetic_fraud = EXPECTED_SYNTHETIC_FRAUD

    checks = [
        (len(real) == expected_real_rows, f"Actual Train rows={len(real)}"),
        (
            int(real[TARGET].sum()) == expected_real_fraud,
            f"Actual Train fraud={int(real[TARGET].sum())}",
        ),
        (
            len(synthetic) == expected_synthetic_rows,
            f"Synthetic rows={len(synthetic)}",
        ),
        (
            int(synthetic[TARGET].sum()) == expected_synthetic_fraud,
            f"Synthetic fraud={int(synthetic[TARGET].sum())}",
        ),
    ]
    failed = [message for ok, message in checks if not ok]
    if failed:
        raise ValueError(
            "Input count validation failed; no substitute reference was used: "
            + "; ".join(failed)
        )


def validate_values(real: pd.DataFrame, synthetic: pd.DataFrame) -> None:
    for label, frame in (("Actual Train", real), ("Synthetic", synthetic)):
        for column in NUMERICAL_COLUMNS:
            values = frame[column].to_numpy(dtype=np.float64)
            if not np.isfinite(values).all():
                raise ValueError(f"{label} contains NaN/Inf in numerical column {column}")
        target_values = set(frame[TARGET].dropna().unique().tolist())
        if target_values - {0, 1}:
            raise ValueError(f"{label} has invalid target values: {target_values}")


def proportion_series(series: pd.Series) -> pd.Series:
    return series.value_counts(normalize=True, dropna=False)


def category_display(value: object) -> str:
    if pd.isna(value):
        return "<NA>"
    return str(value)


def numerical_metrics(real: pd.DataFrame, synthetic: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for column in NUMERICAL_COLUMNS:
        real_values = real[column].to_numpy(dtype=np.float64)
        synthetic_values = synthetic[column].to_numpy(dtype=np.float64)
        ks_stat = float(ks_2samp(real_values, synthetic_values, method="auto").statistic)
        rows.append(
            {
                "column": column,
                "ks_statistic": ks_stat,
                "ks_complement": 1.0 - ks_stat,
                "wasserstein_distance": float(
                    wasserstein_distance(real_values, synthetic_values)
                ),
                "real_mean": float(np.mean(real_values)),
                "synthetic_mean": float(np.mean(synthetic_values)),
                "real_std": float(np.std(real_values, ddof=1)),
                "synthetic_std": float(np.std(synthetic_values, ddof=1)),
                "real_median": float(np.median(real_values)),
                "synthetic_median": float(np.median(synthetic_values)),
                "real_min": float(np.min(real_values)),
                "synthetic_min": float(np.min(synthetic_values)),
                "real_max": float(np.max(real_values)),
                "synthetic_max": float(np.max(synthetic_values)),
            }
        )
    return pd.DataFrame(rows)


def range_diagnostics(real: pd.DataFrame, synthetic: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    denominator = len(synthetic)
    for column in NUMERICAL_COLUMNS:
        real_values = real[column].to_numpy(dtype=np.float64)
        synthetic_values = synthetic[column].to_numpy(dtype=np.float64)
        real_min = float(np.min(real_values))
        real_max = float(np.max(real_values))
        below = int(np.sum(synthetic_values < real_min))
        above = int(np.sum(synthetic_values > real_max))
        outside = below + above
        rows.append(
            {
                "column": column,
                "real_min": real_min,
                "real_max": real_max,
                "synthetic_below_real_min_count": below,
                "synthetic_above_real_max_count": above,
                "out_of_real_range_count": outside,
                "out_of_real_range_proportion": outside / denominator,
            }
        )
    return pd.DataFrame(rows)


def categorical_metrics(
    real: pd.DataFrame, synthetic: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    columns = CATEGORICAL_FEATURE_COLUMNS + [TARGET]
    summary_rows: list[dict[str, object]] = []
    distribution_rows: list[dict[str, object]] = []

    for column in columns:
        real_props = proportion_series(real[column])
        synthetic_props = proportion_series(synthetic[column])
        categories = real_props.index.union(synthetic_props.index)
        aligned_real = real_props.reindex(categories, fill_value=0.0).astype(float)
        aligned_synthetic = (
            synthetic_props.reindex(categories, fill_value=0.0).astype(float)
        )
        jsd = float(
            jensenshannon(
                aligned_real.to_numpy(), aligned_synthetic.to_numpy(), base=2
            )
            ** 2
        )
        abs_diff = (aligned_real - aligned_synthetic).abs()
        max_category = abs_diff.idxmax()

        for category in categories:
            distribution_rows.append(
                {
                    "column": column,
                    "category": category_display(category),
                    "real_count": int(real[column].value_counts(dropna=False).get(category, 0)),
                    "synthetic_count": int(
                        synthetic[column].value_counts(dropna=False).get(category, 0)
                    ),
                    "real_proportion": float(aligned_real.loc[category]),
                    "synthetic_proportion": float(aligned_synthetic.loc[category]),
                    "absolute_proportion_difference": float(abs_diff.loc[category]),
                }
            )

        summary_rows.append(
            {
                "column": column,
                "is_target": column == TARGET,
                "real_unique_count": int(real[column].nunique(dropna=False)),
                "synthetic_unique_count": int(synthetic[column].nunique(dropna=False)),
                "jsd": jsd,
                "max_absolute_category_proportion_difference": float(abs_diff.max()),
                "largest_difference_category": category_display(max_category),
                "real_proportion_at_largest_difference": float(
                    aligned_real.loc[max_category]
                ),
                "synthetic_proportion_at_largest_difference": float(
                    aligned_synthetic.loc[max_category]
                ),
                "new_synthetic_category_count": int(
                    len(set(synthetic_props.index) - set(real_props.index))
                ),
            }
        )

    return pd.DataFrame(summary_rows), pd.DataFrame(distribution_rows)


def target_summary(real: pd.DataFrame, synthetic: pd.DataFrame) -> pd.DataFrame:
    real_fraud = int(real[TARGET].sum())
    real_normal = int((real[TARGET] == 0).sum())
    synthetic_fraud = int(synthetic[TARGET].sum())
    synthetic_normal = int((synthetic[TARGET] == 0).sum())
    real_prop = real_fraud / len(real)
    synthetic_prop = synthetic_fraud / len(synthetic)
    absolute_difference = abs(synthetic_prop - real_prop)
    return pd.DataFrame(
        [
            {
                "real_rows": len(real),
                "real_normal_count": real_normal,
                "real_fraud_count": real_fraud,
                "real_fraud_proportion": real_prop,
                "synthetic_rows": len(synthetic),
                "synthetic_normal_count": synthetic_normal,
                "synthetic_fraud_count": synthetic_fraud,
                "synthetic_fraud_proportion": synthetic_prop,
                "absolute_fraud_proportion_difference": absolute_difference,
                "percentage_point_difference": absolute_difference * 100.0,
                "synthetic_to_real_fraud_prevalence_ratio": synthetic_prop / real_prop,
                "relative_percentage_increase": (synthetic_prop / real_prop - 1.0)
                * 100.0,
            }
        ]
    )


def make_summary(
    numerical: pd.DataFrame,
    categorical: pd.DataFrame,
    target: pd.DataFrame,
    ranges: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []

    def add(section: str, metric: str, value: object, feature: str = "", notes: str = "") -> None:
        rows.append(
            {
                "section": section,
                "metric": metric,
                "value": value,
                "feature": feature,
                "notes": notes,
            }
        )

    ordered = numerical.sort_values("ks_complement")
    add("numerical", "mean_ks_complement", numerical["ks_complement"].mean())
    add("numerical", "median_ks_complement", numerical["ks_complement"].median())
    add("numerical", "minimum_ks_complement", ordered.iloc[0]["ks_complement"], ordered.iloc[0]["column"])
    add("numerical", "maximum_ks_complement", ordered.iloc[-1]["ks_complement"], ordered.iloc[-1]["column"])
    add("numerical", "mean_wasserstein_distance", numerical["wasserstein_distance"].mean(), notes="Not used for cross-feature ranking because units differ.")

    feature_categorical = categorical[~categorical["is_target"]]
    all_categorical = categorical
    for label, frame in (("categorical_feature_only", feature_categorical), ("categorical_including_target", all_categorical)):
        by_jsd = frame.sort_values("jsd")
        add(label, "mean_jsd", frame["jsd"].mean())
        add(label, "median_jsd", frame["jsd"].median())
        add(label, "minimum_jsd", by_jsd.iloc[0]["jsd"], by_jsd.iloc[0]["column"])
        add(label, "maximum_jsd", by_jsd.iloc[-1]["jsd"], by_jsd.iloc[-1]["column"])
        add(label, "maximum_category_proportion_difference", frame["max_absolute_category_proportion_difference"].max(), frame.loc[frame["max_absolute_category_proportion_difference"].idxmax(), "column"])

    target_row = target.iloc[0]
    for key in (
        "real_fraud_proportion",
        "synthetic_fraud_proportion",
        "absolute_fraud_proportion_difference",
        "percentage_point_difference",
        "synthetic_to_real_fraud_prevalence_ratio",
        "relative_percentage_increase",
    ):
        add("target", key, target_row[key])

    add("range", "mean_out_of_real_range_proportion", ranges["out_of_real_range_proportion"].mean())
    add("range", "maximum_out_of_real_range_proportion", ranges["out_of_real_range_proportion"].max(), ranges.loc[ranges["out_of_real_range_proportion"].idxmax(), "column"])
    return pd.DataFrame(rows)


def svg_header(title: str, width: int, height: int) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<style>text{font-family:Arial,sans-serif;font-size:13px}.title{font-size:18px;font-weight:600}.axis{stroke:#444;stroke-width:1}.grid{stroke:#dddddd;stroke-width:1}.real{fill:#4C78A8;stroke:#315f8a}.synthetic{fill:#F58518;stroke:#bd5d00}.line-real{fill:none;stroke:#4C78A8;stroke-width:2}.line-synthetic{fill:none;stroke:#F58518;stroke-width:2}</style>',
        f'<text x="60" y="28" class="title">{html.escape(title)}</text>',
    ]


def svg_footer() -> list[str]:
    return ["</svg>"]


def numeric_histogram_svg(column: str, real: np.ndarray, synthetic: np.ndarray, path: Path) -> None:
    width, height = 1200, 520
    left, right, top, bottom = 70, 30, 55, 65
    plot_w, plot_h = width - left - right, height - top - bottom
    combined = np.concatenate([real, synthetic])
    low, high = float(np.min(combined)), float(np.max(combined))
    if low == high:
        low, high = low - 0.5, high + 0.5
    edges = np.linspace(low, high, 41)
    real_counts, _ = np.histogram(real, bins=edges)
    syn_counts, _ = np.histogram(synthetic, bins=edges)
    real_props = real_counts / len(real)
    syn_props = syn_counts / len(synthetic)
    max_y = max(float(real_props.max()), float(syn_props.max()), 1e-12)

    lines = svg_header(f"{column}: Real vs Synthetic histogram (plot sample)", width, height)
    for i in range(5):
        y = top + plot_h * i / 4
        value = max_y * (1 - i / 4)
        lines.append(f'<line x1="{left}" y1="{y:.2f}" x2="{left + plot_w}" y2="{y:.2f}" class="grid"/>')
        lines.append(f'<text x="8" y="{y + 4:.2f}">{value:.4g}</text>')
    bar_w = plot_w / 40
    for i in range(40):
        x = left + i * bar_w
        rh = plot_h * real_props[i] / max_y
        sh = plot_h * syn_props[i] / max_y
        lines.append(f'<rect x="{x:.2f}" y="{top + plot_h - rh:.2f}" width="{bar_w / 2:.2f}" height="{rh:.2f}" class="real" opacity="0.72"/>')
        lines.append(f'<rect x="{x + bar_w / 2:.2f}" y="{top + plot_h - sh:.2f}" width="{bar_w / 2:.2f}" height="{sh:.2f}" class="synthetic" opacity="0.72"/>')
    lines.append(f'<line x1="{left}" y1="{top + plot_h}" x2="{left + plot_w}" y2="{top + plot_h}" class="axis"/>')
    lines.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_h}" class="axis"/>')
    lines.append(f'<text x="{left}" y="{height - 28}">{low:.5g}</text>')
    lines.append(f'<text x="{left + plot_w - 60}" y="{height - 28}">{high:.5g}</text>')
    lines.append(f'<rect x="{width - 250}" y="{top - 20}" width="13" height="13" class="real"/><text x="{width - 230}" y="{top - 8}">Real</text>')
    lines.append(f'<rect x="{width - 170}" y="{top - 20}" width="13" height="13" class="synthetic"/><text x="{width - 150}" y="{top - 8}">Synthetic</text>')
    lines.extend(svg_footer())
    path.write_text("\n".join(lines), encoding="utf-8")


def ecdf_points(values: np.ndarray, max_points: int = 2000) -> tuple[np.ndarray, np.ndarray]:
    ordered = np.sort(values)
    if len(ordered) > max_points:
        indices = np.linspace(0, len(ordered) - 1, max_points).astype(int)
        ordered = ordered[indices]
    y = np.linspace(1.0 / len(values), 1.0, len(ordered))
    return ordered, y


def numeric_ecdf_svg(column: str, real: np.ndarray, synthetic: np.ndarray, path: Path) -> None:
    width, height = 1200, 520
    left, right, top, bottom = 70, 30, 55, 65
    plot_w, plot_h = width - left - right, height - top - bottom
    combined = np.concatenate([real, synthetic])
    low, high = float(np.min(combined)), float(np.max(combined))
    if low == high:
        low, high = low - 0.5, high + 0.5

    lines = svg_header(f"{column}: Real vs Synthetic ECDF (plot sample)", width, height)
    for i in range(5):
        y = top + plot_h * i / 4
        value = 1 - i / 4
        lines.append(f'<line x1="{left}" y1="{y:.2f}" x2="{left + plot_w}" y2="{y:.2f}" class="grid"/>')
        lines.append(f'<text x="25" y="{y + 4:.2f}">{value:.2f}</text>')

    for values, klass in ((real, "line-real"), (synthetic, "line-synthetic")):
        x_values, y_values = ecdf_points(values)
        points = []
        for x_value, y_value in zip(x_values, y_values):
            x = left + (float(x_value) - low) / (high - low) * plot_w
            y = top + (1.0 - float(y_value)) * plot_h
            points.append(f"{x:.2f},{y:.2f}")
        lines.append(f'<polyline points="{" ".join(points)}" class="{klass}"/>')
    lines.append(f'<line x1="{left}" y1="{top + plot_h}" x2="{left + plot_w}" y2="{top + plot_h}" class="axis"/>')
    lines.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_h}" class="axis"/>')
    lines.append(f'<text x="{left}" y="{height - 28}">{low:.5g}</text>')
    lines.append(f'<text x="{left + plot_w - 60}" y="{height - 28}">{high:.5g}</text>')
    lines.append(f'<line x1="{width - 250}" y1="{top - 14}" x2="{width - 220}" y2="{top - 14}" class="line-real"/><text x="{width - 210}" y="{top - 10}">Real</text>')
    lines.append(f'<line x1="{width - 150}" y1="{top - 14}" x2="{width - 120}" y2="{top - 14}" class="line-synthetic"/><text x="{width - 110}" y="{top - 10}">Synthetic</text>')
    lines.extend(svg_footer())
    path.write_text("\n".join(lines), encoding="utf-8")


def categorical_svg(
    column: str,
    real: pd.Series,
    synthetic: pd.Series,
    path: Path,
    top20_only: bool,
) -> None:
    real_props = proportion_series(real)
    synthetic_props = proportion_series(synthetic)
    if top20_only:
        categories = list(real_props.sort_values(ascending=False).head(20).index)
    else:
        categories = list(real_props.index.union(synthetic_props.index))
    categories = categories[:40]
    labels = [category_display(category) for category in categories]
    real_values = [float(real_props.get(category, 0.0)) for category in categories]
    synthetic_values = [float(synthetic_props.get(category, 0.0)) for category in categories]
    width = 1400
    height = max(560, 300 + len(categories) * 25)
    left, right, top, bottom = 250, 35, 55, 75
    plot_w, plot_h = width - left - right, height - top - bottom
    max_y = max(max(real_values, default=0.0), max(synthetic_values, default=0.0), 1e-12)
    lines = svg_header(f"{column}: Real vs Synthetic category proportions", width, height)
    for i in range(5):
        x = left + plot_w * i / 4
        value = max_y * i / 4
        lines.append(f'<line x1="{x:.2f}" y1="{top}" x2="{x:.2f}" y2="{top + plot_h}" class="grid"/>')
        lines.append(f'<text x="{x - 12:.2f}" y="{height - 45}">{value:.3g}</text>')
    row_h = plot_h / max(len(categories), 1)
    for i, label in enumerate(labels):
        y = top + i * row_h + row_h / 2
        bar_h = max(4, row_h * 0.28)
        rh = plot_w * real_values[i] / max_y
        sh = plot_w * synthetic_values[i] / max_y
        lines.append(f'<text x="{left - 8}" y="{y + 4:.2f}" text-anchor="end">{html.escape(label[:42])}</text>')
        lines.append(f'<rect x="{left}" y="{y - bar_h - 1:.2f}" width="{rh:.2f}" height="{bar_h:.2f}" class="real" opacity="0.78"/>')
        lines.append(f'<rect x="{left}" y="{y + 1:.2f}" width="{sh:.2f}" height="{bar_h:.2f}" class="synthetic" opacity="0.78"/>')
    lines.append(f'<rect x="{width - 250}" y="{top - 20}" width="13" height="13" class="real"/><text x="{width - 230}" y="{top - 8}">Real</text>')
    lines.append(f'<rect x="{width - 170}" y="{top - 20}" width="13" height="13" class="synthetic"/><text x="{width - 150}" y="{top - 8}">Synthetic</text>')
    subtitle = "Real top 20 categories" if top20_only else "All observed categories"
    lines.append(f'<text x="{left}" y="{height - 18}">{html.escape(subtitle)}; proportions use full data</text>')
    lines.extend(svg_footer())
    path.write_text("\n".join(lines), encoding="utf-8")


def make_plots(real: pd.DataFrame, synthetic: pd.DataFrame) -> dict[str, object]:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    real_sample = real.sample(
        n=min(PLOT_SAMPLE_SIZE, len(real)), random_state=RANDOM_SEED
    )
    synthetic_sample = synthetic.sample(
        n=min(PLOT_SAMPLE_SIZE, len(synthetic)), random_state=RANDOM_SEED
    )
    for column in NUMERICAL_COLUMNS:
        numeric_histogram_svg(
            column,
            real_sample[column].to_numpy(dtype=np.float64),
            synthetic_sample[column].to_numpy(dtype=np.float64),
            PLOTS_DIR / f"{safe_filename(column)}_histogram.svg",
        )
        numeric_ecdf_svg(
            column,
            real_sample[column].to_numpy(dtype=np.float64),
            synthetic_sample[column].to_numpy(dtype=np.float64),
            PLOTS_DIR / f"{safe_filename(column)}_ecdf.svg",
        )
    for column in CATEGORICAL_FEATURE_COLUMNS + [TARGET]:
        categorical_svg(
            column,
            real[column],
            synthetic[column],
            PLOTS_DIR / f"{safe_filename(column)}_proportions.svg",
            top20_only=column in {"merchant", "city", "job"},
        )
    return {
        "plot_sample_size_per_dataset": min(PLOT_SAMPLE_SIZE, len(real)),
        "plot_random_seed": RANDOM_SEED,
        "numerical_plot_count": len(NUMERICAL_COLUMNS) * 2,
        "categorical_plot_count": len(CATEGORICAL_FEATURE_COLUMNS) + 1,
        "plot_format": "SVG generated without matplotlib; metrics use full data",
    }


def package_versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "scipy": __import__("scipy").__version__,
    }


def main() -> None:
    if not REAL_PATH.exists():
        raise FileNotFoundError(f"Actual TabDiff Train reference not found: {REAL_PATH}")
    if not SYNTHETIC_PATH.exists():
        raise FileNotFoundError(f"Synthetic file not found: {SYNTHETIC_PATH}")

    print(f"Real reference: {REAL_PATH}")
    print(f"Synthetic: {SYNTHETIC_PATH}")
    print("Privacy Holdout / External Real Test: not loaded")
    print("Pairwise / Conditional / SDMetrics / C2ST / TSTR / DCR / Anonymeter: not run")

    real = pd.read_csv(REAL_PATH)
    synthetic = pd.read_csv(SYNTHETIC_PATH)
    require_schema(real, ALL_COLUMNS, "Actual TabDiff Train")
    require_schema(synthetic, ALL_COLUMNS, "Synthetic")
    validate_input_counts(real, synthetic)
    validate_values(real, synthetic)

    print(f"Actual TabDiff Train shape: {real.shape}")
    print(f"Synthetic shape: {synthetic.shape}")
    print(f"Actual TabDiff Train fraud: {int(real[TARGET].sum())}")
    print(f"Synthetic fraud: {int(synthetic[TARGET].sum())}")

    numerical = numerical_metrics(real, synthetic)
    ranges = range_diagnostics(real, synthetic)
    categorical, category_distributions = categorical_metrics(real, synthetic)
    target = target_summary(real, synthetic)
    summary = make_summary(numerical, categorical, target, ranges)

    numerical_ranking = numerical.sort_values("ks_complement").reset_index(drop=True)
    numerical_ranking.insert(0, "rank_by_ks_complement_ascending", np.arange(1, len(numerical_ranking) + 1))
    categorical_ranking = categorical.sort_values("jsd", ascending=False).reset_index(drop=True)
    categorical_ranking.insert(0, "rank_by_jsd_descending", np.arange(1, len(categorical_ranking) + 1))

    write_csv(numerical, "numerical_marginal.csv")
    write_csv(categorical, "categorical_marginal.csv")
    write_csv(category_distributions, "categorical_distributions.csv")
    write_csv(target, "target_distribution.csv")
    write_csv(summary, "marginal_summary.csv")
    write_csv(numerical_ranking, "numerical_ranking.csv")
    write_csv(categorical_ranking, "categorical_ranking.csv")
    write_csv(ranges, "range_diagnostics.csv")

    plot_info = make_plots(real, synthetic)
    metadata = {
        "created_at_utc": utc_now(),
        "project_root": str(PROJECT_ROOT),
        "real_reference": str(REAL_PATH),
        "synthetic": str(SYNTHETIC_PATH),
        "real_reference_role": "Actual TabDiff Train subset only",
        "real_rows": len(real),
        "synthetic_rows": len(synthetic),
        "columns": ALL_COLUMNS,
        "numerical_columns": NUMERICAL_COLUMNS,
        "categorical_feature_columns": CATEGORICAL_FEATURE_COLUMNS,
        "target": TARGET,
        "random_seed": RANDOM_SEED,
        "metrics_use_full_data": True,
        "plots_use_sample": True,
        "privacy_holdout_loaded": False,
        "external_real_test_loaded": False,
        "restricted_followup_evaluations_run": False,
        "evaluation_scope": "marginal fidelity only",
        "packages": package_versions(),
        "plot_info": plot_info,
        "output_files": [
            "numerical_marginal.csv",
            "categorical_marginal.csv",
            "categorical_distributions.csv",
            "target_distribution.csv",
            "marginal_summary.csv",
            "numerical_ranking.csv",
            "categorical_ranking.csv",
            "range_diagnostics.csv",
            "run_metadata.json",
            "plots/",
        ],
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "run_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )

    print("\nNumerical marginal metrics")
    print(numerical.to_string(index=False))
    print("\nCategorical marginal metrics")
    print(categorical.to_string(index=False))
    print("\nTarget distribution")
    print(target.to_string(index=False))
    print("\nRange diagnostics")
    print(ranges.to_string(index=False))
    print(f"\nResults written to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
