"""Evaluate marginal fidelity for the credit_fraud_10k TabDiff experiment.

The primary comparison is deliberately restricted to:

* Real reference: TabDiff/data/credit_fraud_10k/train.csv (7,200 rows)
* Synthetic: data/synthetic/credit_fraud_10k/tabdiff_final_8000.csv (8,000 rows)

This script does not load the external Privacy Holdout or External Real Test,
and it does not calculate pairwise, utility, or privacy metrics.

The plotting code writes dependency-free SVG files so the analysis can run in
the existing tabdiff environment without installing a plotting package.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import math
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.stats import ks_2samp, wasserstein_distance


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
        default=Path("results/fidelity/credit_fraud_10k/marginal"),
    )
    return parser.parse_args()


def format_value(value: object) -> str:
    if pd.isna(value):
        return "<NA>"
    if isinstance(value, (np.integer, int)):
        return str(int(value))
    if isinstance(value, (np.floating, float)):
        if float(value).is_integer():
            return str(int(value))
        return str(float(value))
    return str(value)


def category_key(value: object) -> str:
    return format_value(value)


def category_sort_key(value: str) -> tuple[int, object]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return (1, value)
    return (0, number)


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


def print_input_summary(real: pd.DataFrame, synthetic: pd.DataFrame) -> None:
    print("PRIMARY COMPARISON")
    print("Real reference: TabDiff/data/credit_fraud_10k/train.csv")
    print("Synthetic: data/synthetic/credit_fraud_10k/tabdiff_final_8000.csv")
    print("External Privacy Holdout / External Real Test: not loaded")
    for name, frame in (("REAL", real), ("SYNTHETIC", synthetic)):
        print(f"\n{name} SHAPE: {frame.shape}")
        print(f"{name} COLUMNS: {frame.columns.tolist()}")
        print(f"{name} DTYPES:\n{frame.dtypes.to_string()}")


def numerical_metrics(real: pd.DataFrame, synthetic: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for column in NUMERICAL_COLUMNS:
        real_values = real[column].astype(float).to_numpy()
        synthetic_values = synthetic[column].astype(float).to_numpy()
        ks_statistic = float(ks_2samp(real_values, synthetic_values).statistic)
        real_min = float(np.min(real_values))
        real_max = float(np.max(real_values))
        below = int(np.sum(synthetic_values < real_min))
        above = int(np.sum(synthetic_values > real_max))
        out_of_range = below + above
        rows.append(
            {
                "column": column,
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
                "real_min": real_min,
                "synthetic_min": float(np.min(synthetic_values)),
                "real_max": real_max,
                "synthetic_max": float(np.max(synthetic_values)),
                "ks_statistic": ks_statistic,
                "ks_complement": 1.0 - ks_statistic,
                "wasserstein_distance": float(
                    wasserstein_distance(real_values, synthetic_values)
                ),
                "out_of_range_count": out_of_range,
                "out_of_range_proportion": out_of_range / len(synthetic_values),
                "out_of_range_below_real_min": below,
                "out_of_range_above_real_max": above,
            }
        )
    return pd.DataFrame(rows)


def distribution_for_column(
    real: pd.Series, synthetic: pd.Series
) -> tuple[pd.DataFrame, dict[str, object]]:
    real_counts = {category_key(value): int(count) for value, count in real.value_counts().items()}
    synthetic_counts = {
        category_key(value): int(count)
        for value, count in synthetic.value_counts().items()
    }
    categories = sorted(set(real_counts) | set(synthetic_counts), key=category_sort_key)
    real_total = len(real)
    synthetic_total = len(synthetic)
    real_probabilities = np.array(
        [real_counts.get(category, 0) / real_total for category in categories],
        dtype=float,
    )
    synthetic_probabilities = np.array(
        [synthetic_counts.get(category, 0) / synthetic_total for category in categories],
        dtype=float,
    )
    js_divergence = float(
        jensenshannon(real_probabilities, synthetic_probabilities, base=2) ** 2
    )
    new_categories = sorted(set(synthetic_counts) - set(real_counts), key=category_sort_key)
    distribution_rows: list[dict[str, object]] = []
    for category, real_probability, synthetic_probability in zip(
        categories, real_probabilities, synthetic_probabilities
    ):
        distribution_rows.append(
            {
                "column": real.name,
                "category": category,
                "real_count": real_counts.get(category, 0),
                "real_proportion": real_probability,
                "synthetic_count": synthetic_counts.get(category, 0),
                "synthetic_proportion": synthetic_probability,
                "proportion_abs_difference": abs(real_probability - synthetic_probability),
                "is_new_synthetic_category": category in new_categories,
            }
        )
    summary = {
        "column": real.name,
        "real_unique_count": len(real_counts),
        "synthetic_unique_count": len(synthetic_counts),
        "new_category_count": len(new_categories),
        "new_categories": "|".join(new_categories),
        "js_divergence": js_divergence,
        "max_category_proportion_abs_difference": float(
            np.max(np.abs(real_probabilities - synthetic_probabilities))
        ),
    }
    return pd.DataFrame(distribution_rows), summary


def categorical_metrics(
    real: pd.DataFrame, synthetic: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    distribution_frames: list[pd.DataFrame] = []
    summary_rows: list[dict[str, object]] = []
    for column in [*CATEGORICAL_COLUMNS, TARGET_COLUMN]:
        distribution, summary = distribution_for_column(real[column], synthetic[column])
        distribution_frames.append(distribution)
        summary_rows.append(summary)
    return pd.DataFrame(summary_rows), pd.concat(distribution_frames, ignore_index=True)


def target_summary(real: pd.DataFrame, synthetic: pd.DataFrame) -> pd.DataFrame:
    real_counts = real[TARGET_COLUMN].value_counts().to_dict()
    synthetic_counts = synthetic[TARGET_COLUMN].value_counts().to_dict()
    real_fraud_count = int(real_counts.get(1, 0))
    synthetic_fraud_count = int(synthetic_counts.get(1, 0))
    real_fraud_proportion = real_fraud_count / len(real)
    synthetic_fraud_proportion = synthetic_fraud_count / len(synthetic)
    target_distribution = distribution_for_column(
        real[TARGET_COLUMN], synthetic[TARGET_COLUMN]
    )[1]
    return pd.DataFrame(
        [
            {
                "real_row_count": len(real),
                "synthetic_row_count": len(synthetic),
                "real_normal_count": int(real_counts.get(0, 0)),
                "real_fraud_count": real_fraud_count,
                "synthetic_normal_count": int(synthetic_counts.get(0, 0)),
                "synthetic_fraud_count": synthetic_fraud_count,
                "real_fraud_proportion": real_fraud_proportion,
                "synthetic_fraud_proportion": synthetic_fraud_proportion,
                "proportion_absolute_difference": abs(
                    real_fraud_proportion - synthetic_fraud_proportion
                ),
                "js_divergence": target_distribution["js_divergence"],
            }
        ]
    )


def svg_text(x: float, y: float, text: object, **attributes: object) -> str:
    attrs = " ".join(f'{key.replace("_", "-")}="{html.escape(str(value))}"' for key, value in attributes.items())
    return f'<text x="{x:.2f}" y="{y:.2f}" {attrs}>{html.escape(str(text))}</text>'


def svg_header(title: str, width: int = 820, height: int = 500) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        svg_text(width / 2, 28, title, text_anchor="middle", font_size=18, font_family="sans-serif", font_weight="bold"),
    ]


def svg_axes(body: list[str], x0: float, y0: float, plot_width: float, plot_height: float) -> None:
    body.append(f'<line x1="{x0}" y1="{y0 + plot_height}" x2="{x0 + plot_width}" y2="{y0 + plot_height}" stroke="#333"/>')
    body.append(f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y0 + plot_height}" stroke="#333"/>')


def write_svg(path: Path, body: Sequence[str]) -> None:
    path.write_text("\n".join([*body, "</svg>"]), encoding="utf-8")


def nice_ticks(maximum: float, count: int = 5) -> np.ndarray:
    if maximum <= 0:
        return np.linspace(0.0, 1.0, count + 1)
    return np.linspace(0.0, maximum, count + 1)


def numeric_histogram_svg(
    path: Path, column: str, real: np.ndarray, synthetic: np.ndarray
) -> None:
    width, height = 820, 500
    x0, y0, plot_width, plot_height = 75, 60, 680, 350
    body = svg_header(f"{column}: Real vs Synthetic histogram", width, height)
    combined = np.concatenate([real, synthetic])
    minimum, maximum = float(np.min(combined)), float(np.max(combined))
    if math.isclose(minimum, maximum):
        minimum -= 0.5
        maximum += 0.5
    edges = np.linspace(minimum, maximum, 31)
    real_counts, _ = np.histogram(real, bins=edges, density=True)
    synthetic_counts, _ = np.histogram(synthetic, bins=edges, density=True)
    ymax = max(float(np.max(real_counts)), float(np.max(synthetic_counts)), 1e-12) * 1.15
    svg_axes(body, x0, y0, plot_width, plot_height)
    for tick in nice_ticks(ymax):
        y = y0 + plot_height - (tick / ymax) * plot_height
        body.append(f'<line x1="{x0}" y1="{y:.2f}" x2="{x0 + plot_width}" y2="{y:.2f}" stroke="#e5e7eb"/>')
        body.append(svg_text(x0 - 8, y + 4, f"{tick:.3g}", text_anchor="end", font_size=11, font_family="sans-serif"))
    bin_width = edges[1] - edges[0]
    bar_width = plot_width / (len(edges) - 1)
    for index in range(len(edges) - 1):
        x = x0 + index * bar_width
        for values, color, offset in ((real_counts, "#2563eb", 0.0), (synthetic_counts, "#dc2626", 0.25)):
            bar_x = x + offset * bar_width
            bar_w = bar_width * 0.5
            bar_h = (values[index] / ymax) * plot_height
            y = y0 + plot_height - bar_h
            body.append(f'<rect x="{bar_x:.2f}" y="{y:.2f}" width="{bar_w:.2f}" height="{bar_h:.2f}" fill="{color}" fill-opacity="0.48"/>')
    for value in np.linspace(minimum, maximum, 5):
        x = x0 + ((value - minimum) / (maximum - minimum)) * plot_width
        body.append(svg_text(x, y0 + plot_height + 22, f"{value:.3g}", text_anchor="middle", font_size=11, font_family="sans-serif"))
    body.append(svg_text(x0 + plot_width / 2, y0 + plot_height + 48, column, text_anchor="middle", font_size=12, font_family="sans-serif"))
    body.append(svg_text(x0 + plot_width - 6, y0 + 18, "Real", text_anchor="end", font_size=12, font_family="sans-serif", fill="#2563eb"))
    body.append(svg_text(x0 + plot_width - 6, y0 + 36, "Synthetic", text_anchor="end", font_size=12, font_family="sans-serif", fill="#dc2626"))
    write_svg(path, body)


def ecdf_points(values: np.ndarray, max_points: int = 1200) -> tuple[np.ndarray, np.ndarray]:
    sorted_values = np.sort(values)
    y = np.arange(1, len(sorted_values) + 1, dtype=float) / len(sorted_values)
    if len(sorted_values) <= max_points:
        return sorted_values, y
    indices = np.linspace(0, len(sorted_values) - 1, max_points).astype(int)
    return sorted_values[indices], y[indices]


def numeric_ecdf_svg(
    path: Path, column: str, real: np.ndarray, synthetic: np.ndarray
) -> None:
    width, height = 820, 500
    x0, y0, plot_width, plot_height = 75, 60, 680, 350
    body = svg_header(f"{column}: Real vs Synthetic ECDF", width, height)
    combined = np.concatenate([real, synthetic])
    minimum, maximum = float(np.min(combined)), float(np.max(combined))
    if math.isclose(minimum, maximum):
        minimum -= 0.5
        maximum += 0.5
    svg_axes(body, x0, y0, plot_width, plot_height)
    for tick in np.linspace(0.0, 1.0, 6):
        y = y0 + plot_height - tick * plot_height
        body.append(f'<line x1="{x0}" y1="{y:.2f}" x2="{x0 + plot_width}" y2="{y:.2f}" stroke="#e5e7eb"/>')
        body.append(svg_text(x0 - 8, y + 4, f"{tick:.1f}", text_anchor="end", font_size=11, font_family="sans-serif"))
    for values, color in ((real, "#2563eb"), (synthetic, "#dc2626")):
        xs, ys = ecdf_points(values)
        points = " ".join(
            f"{x0 + ((value - minimum) / (maximum - minimum)) * plot_width:.2f},{y0 + plot_height - probability * plot_height:.2f}"
            for value, probability in zip(xs, ys)
        )
        body.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2"/>')
    for value in np.linspace(minimum, maximum, 5):
        x = x0 + ((value - minimum) / (maximum - minimum)) * plot_width
        body.append(svg_text(x, y0 + plot_height + 22, f"{value:.3g}", text_anchor="middle", font_size=11, font_family="sans-serif"))
    body.append(svg_text(x0 + plot_width / 2, y0 + plot_height + 48, column, text_anchor="middle", font_size=12, font_family="sans-serif"))
    body.append(svg_text(x0 + plot_width - 6, y0 + 18, "Real", text_anchor="end", font_size=12, font_family="sans-serif", fill="#2563eb"))
    body.append(svg_text(x0 + plot_width - 6, y0 + 36, "Synthetic", text_anchor="end", font_size=12, font_family="sans-serif", fill="#dc2626"))
    write_svg(path, body)


def categorical_bar_svg(
    path: Path,
    column: str,
    distribution: pd.DataFrame,
    target: bool = False,
) -> None:
    width, height = 900, 540
    x0, y0, plot_width, plot_height = 85, 70, 730, 350
    body = svg_header(f"{column}: Real vs Synthetic category proportions", width, height)
    categories = distribution["category"].tolist()
    maximum = float(
        max(
            distribution["real_proportion"].max(),
            distribution["synthetic_proportion"].max(),
            1e-12,
        )
    ) * 1.2
    svg_axes(body, x0, y0, plot_width, plot_height)
    for tick in nice_ticks(maximum):
        y = y0 + plot_height - (tick / maximum) * plot_height
        body.append(f'<line x1="{x0}" y1="{y:.2f}" x2="{x0 + plot_width}" y2="{y:.2f}" stroke="#e5e7eb"/>')
        body.append(svg_text(x0 - 8, y + 4, f"{tick:.3g}", text_anchor="end", font_size=11, font_family="sans-serif"))
    group_width = plot_width / max(len(categories), 1)
    for index, category in enumerate(categories):
        center = x0 + (index + 0.5) * group_width
        for value, color, offset in (
            (float(distribution.iloc[index]["real_proportion"]), "#2563eb", -0.24),
            (float(distribution.iloc[index]["synthetic_proportion"]), "#dc2626", 0.02),
        ):
            bar_width = max(group_width * 0.22, 2.0)
            bar_x = center + offset * group_width
            bar_h = (value / maximum) * plot_height
            bar_y = y0 + plot_height - bar_h
            body.append(f'<rect x="{bar_x:.2f}" y="{bar_y:.2f}" width="{bar_width:.2f}" height="{bar_h:.2f}" fill="{color}" fill-opacity="0.75"/>')
        label_y = y0 + plot_height + 22
        body.append(svg_text(center, label_y, category, text_anchor="end", font_size=10, font_family="sans-serif", transform=f"rotate(-45 {center:.2f} {label_y:.2f})"))
    body.append(svg_text(x0 + plot_width - 6, y0 + 18, "Real", text_anchor="end", font_size=12, font_family="sans-serif", fill="#2563eb"))
    body.append(svg_text(x0 + plot_width - 6, y0 + 36, "Synthetic", text_anchor="end", font_size=12, font_family="sans-serif", fill="#dc2626"))
    body.append(svg_text(x0 + plot_width / 2, y0 + plot_height + 85, "category", text_anchor="middle", font_size=12, font_family="sans-serif"))
    write_svg(path, body)


def write_plots(
    real: pd.DataFrame,
    synthetic: pd.DataFrame,
    categorical_distributions: pd.DataFrame,
    plots_dir: Path,
) -> None:
    plots_dir.mkdir(parents=True, exist_ok=True)
    for column in NUMERICAL_COLUMNS:
        real_values = real[column].astype(float).to_numpy()
        synthetic_values = synthetic[column].astype(float).to_numpy()
        numeric_histogram_svg(
            plots_dir / f"numeric_{column}_histogram.svg",
            column,
            real_values,
            synthetic_values,
        )
        numeric_ecdf_svg(
            plots_dir / f"numeric_{column}_ecdf.svg",
            column,
            real_values,
            synthetic_values,
        )
    for column in [*CATEGORICAL_COLUMNS, TARGET_COLUMN]:
        distribution = categorical_distributions[
            categorical_distributions["column"] == column
        ].copy()
        categorical_bar_svg(
            plots_dir / f"categorical_{column}_proportion.svg",
            column,
            distribution,
            target=column == TARGET_COLUMN,
        )
    target_distribution = categorical_distributions[
        categorical_distributions["column"] == TARGET_COLUMN
    ].copy()
    categorical_bar_svg(
        plots_dir / "is_fraud_proportion.svg",
        TARGET_COLUMN,
        target_distribution,
        target=True,
    )


def print_summary_tables(
    numerical: pd.DataFrame, categorical: pd.DataFrame, target: pd.DataFrame
) -> None:
    numerical_summary = numerical[
        [
            "column",
            "ks_complement",
            "wasserstein_distance",
            "real_mean",
            "synthetic_mean",
            "out_of_range_proportion",
        ]
    ].copy()
    numerical_summary["out_of_range_proportion"] *= 100.0
    numerical_summary = numerical_summary.rename(
        columns={
            "ks_complement": "KS Complement",
            "wasserstein_distance": "Wasserstein",
            "real_mean": "Real Mean",
            "synthetic_mean": "Synthetic Mean",
            "out_of_range_proportion": "Out-of-range %",
        }
    )
    print("\nNUMERICAL SUMMARY")
    print(numerical_summary.to_string(index=False, float_format=lambda value: f"{value:.6f}"))

    categorical_summary = categorical[
        ["column", "js_divergence", "max_category_proportion_abs_difference"]
    ].rename(
        columns={
            "js_divergence": "JSD",
            "max_category_proportion_abs_difference": "Largest category proportion difference",
        }
    )
    print("\nCATEGORICAL SUMMARY")
    print(categorical_summary.to_string(index=False, float_format=lambda value: f"{value:.6f}"))

    print("\nTARGET SUMMARY")
    print(
        target[
            [
                "real_fraud_proportion",
                "synthetic_fraud_proportion",
                "proportion_absolute_difference",
                "js_divergence",
            ]
        ].to_string(index=False, float_format=lambda value: f"{value:.6f}")
    )


def main() -> None:
    args = parse_args()
    real_path = args.real_path.resolve()
    synthetic_path = args.synthetic_path.resolve()
    output_dir = args.output_dir.resolve()
    if not real_path.is_file():
        raise FileNotFoundError(f"Real reference not found: {real_path}")
    if not synthetic_path.is_file():
        raise FileNotFoundError(f"Synthetic dataset not found: {synthetic_path}")

    real = pd.read_csv(real_path)
    synthetic = pd.read_csv(synthetic_path)
    print_input_summary(real, synthetic)
    validate_inputs(real, synthetic)

    numerical = numerical_metrics(real, synthetic)
    categorical, categorical_distributions = categorical_metrics(real, synthetic)
    target = target_summary(real, synthetic)

    output_dir.mkdir(parents=True, exist_ok=True)
    numerical.to_csv(output_dir / "numerical_metrics.csv", index=False)
    categorical.to_csv(output_dir / "categorical_metrics.csv", index=False)
    categorical_distributions.to_csv(
        output_dir / "categorical_distributions.csv", index=False
    )
    target.to_csv(output_dir / "target_distribution.csv", index=False)
    metadata = {
        "comparison": "actual TabDiff train vs final synthetic",
        "real_path": str(real_path),
        "synthetic_path": str(synthetic_path),
        "real_rows": len(real),
        "synthetic_rows": len(synthetic),
        "numerical_columns": NUMERICAL_COLUMNS,
        "categorical_columns": CATEGORICAL_COLUMNS,
        "target_column": TARGET_COLUMN,
        "external_privacy_holdout_loaded": False,
        "external_real_test_loaded": False,
        "pairwise_correlation_evaluated": False,
        "tstr_evaluated": False,
        "sdmetrics_evaluated": False,
        "dcr_evaluated": False,
        "privacy_evaluated": False,
        "plot_format": "svg",
    }
    (output_dir / "run_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_plots(real, synthetic, categorical_distributions, output_dir / "plots")
    print_summary_tables(numerical, categorical, target)
    print(f"\nOUTPUT_DIR: {output_dir}")
    print("OUTPUT_FILES:")
    for path in sorted(output_dir.rglob("*")):
        if path.is_file():
            print(path)
    print("\nNot evaluated: pairwise correlation, Column Pair Trends, class-conditional distribution, SDMetrics Quality Report, XGBoost/TSTR, DCR, Anonymeter, Privacy Holdout, External Real Test")


if __name__ == "__main__":
    main()
