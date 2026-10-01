"""Evaluate pairwise/dependency fidelity for the credit_fraud_10k experiment.

Primary comparison:
    Real:      TabDiff/data/credit_fraud_10k/train.csv (7,200 rows)
    Synthetic: data/synthetic/credit_fraud_10k/tabdiff_final_8000.csv (8,000 rows)

This script evaluates only pairwise structure:
* Pearson and Spearman correlations for numerical features.
* Cramer's V for categorical features and the categorical target.
* Point-biserial correlations between numerical features and is_fraud.

It intentionally does not load the Privacy Holdout or External Real Test and
does not run class-conditional, utility, or privacy evaluations.

Plots are dependency-free SVG heatmaps so the existing tabdiff environment is
enough to reproduce the analysis.
"""

from __future__ import annotations

import argparse
import html
import json
import math
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, pointbiserialr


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
        default=Path("results/fidelity/credit_fraud_10k/pairwise"),
    )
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
        if not target_values.issubset({0, 1}):
            raise ValueError(f"{name}.{TARGET_COLUMN} is not binary 0/1: {target_values}")


def print_input_summary(real: pd.DataFrame, synthetic: pd.DataFrame) -> None:
    print("PRIMARY COMPARISON")
    print("Real reference: TabDiff/data/credit_fraud_10k/train.csv")
    print("Synthetic: data/synthetic/credit_fraud_10k/tabdiff_final_8000.csv")
    print("External Privacy Holdout / External Real Test: not loaded")
    for name, frame in (("REAL", real), ("SYNTHETIC", synthetic)):
        print(f"\n{name} SHAPE: {frame.shape}")
        print(f"{name} COLUMNS: {frame.columns.tolist()}")
        print(f"{name} DTYPES:\n{frame.dtypes.to_string()}")


def correlation_pairs(
    real: pd.DataFrame,
    synthetic: pd.DataFrame,
    method: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    real_matrix = real[NUMERICAL_COLUMNS].astype(float).corr(method=method)
    synthetic_matrix = synthetic[NUMERICAL_COLUMNS].astype(float).corr(method=method)
    difference_matrix = (real_matrix - synthetic_matrix).abs()
    rows: list[dict[str, object]] = []
    for left_index, left in enumerate(NUMERICAL_COLUMNS):
        for right in NUMERICAL_COLUMNS[left_index + 1 :]:
            real_value = float(real_matrix.loc[left, right])
            synthetic_value = float(synthetic_matrix.loc[left, right])
            rows.append(
                {
                    "feature_1": left,
                    "feature_2": right,
                    "real_correlation": real_value,
                    "synthetic_correlation": synthetic_value,
                    "absolute_difference": abs(real_value - synthetic_value),
                }
            )
    return real_matrix, synthetic_matrix, pd.DataFrame(rows)


def cramers_v(left: pd.Series, right: pd.Series) -> float:
    """Calculate the standard, uncorrected Cramer's V in [0, 1]."""
    table = pd.crosstab(left, right, dropna=False)
    if table.empty or min(table.shape) < 2:
        return 0.0
    chi2, _, _, _ = chi2_contingency(table.to_numpy(), correction=False)
    n = int(table.to_numpy().sum())
    denominator = min(table.shape[0] - 1, table.shape[1] - 1)
    if n == 0 or denominator <= 0:
        return 0.0
    return float(math.sqrt((chi2 / n) / denominator))


def cramers_v_matrices(
    real: pd.DataFrame, synthetic: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    columns = [*CATEGORICAL_COLUMNS, TARGET_COLUMN]
    real_matrix = pd.DataFrame(index=columns, columns=columns, dtype=float)
    synthetic_matrix = pd.DataFrame(index=columns, columns=columns, dtype=float)
    for left in columns:
        for right in columns:
            if left == right:
                real_matrix.loc[left, right] = 1.0
                synthetic_matrix.loc[left, right] = 1.0
            else:
                real_matrix.loc[left, right] = cramers_v(real[left], real[right])
                synthetic_matrix.loc[left, right] = cramers_v(
                    synthetic[left], synthetic[right]
                )
    difference_matrix = (real_matrix - synthetic_matrix).abs()
    rows: list[dict[str, object]] = []
    for left_index, left in enumerate(columns):
        for right in columns[left_index + 1 :]:
            real_value = float(real_matrix.loc[left, right])
            synthetic_value = float(synthetic_matrix.loc[left, right])
            rows.append(
                {
                    "feature_1": left,
                    "feature_2": right,
                    "real_cramers_v": real_value,
                    "synthetic_cramers_v": synthetic_value,
                    "absolute_difference": abs(real_value - synthetic_value),
                }
            )
    return real_matrix, synthetic_matrix, difference_matrix, pd.DataFrame(rows)


def target_numeric_association(
    real: pd.DataFrame, synthetic: pd.DataFrame
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for feature in NUMERICAL_COLUMNS:
        real_result = pointbiserialr(
            real[TARGET_COLUMN].astype(int).to_numpy(),
            real[feature].astype(float).to_numpy(),
        )
        synthetic_result = pointbiserialr(
            synthetic[TARGET_COLUMN].astype(int).to_numpy(),
            synthetic[feature].astype(float).to_numpy(),
        )
        real_value = float(real_result.statistic)
        synthetic_value = float(synthetic_result.statistic)
        rows.append(
            {
                "feature": feature,
                "real_point_biserial_correlation": real_value,
                "synthetic_point_biserial_correlation": synthetic_value,
                "absolute_difference": abs(real_value - synthetic_value),
            }
        )
    return pd.DataFrame(rows)


def target_categorical_association(cramers_pairs: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for _, row in cramers_pairs.iterrows():
        if row["feature_1"] == TARGET_COLUMN:
            feature = row["feature_2"]
        elif row["feature_2"] == TARGET_COLUMN:
            feature = row["feature_1"]
        else:
            continue
        rows.append(
            {
                "feature": feature,
                "real_cramers_v_with_is_fraud": row["real_cramers_v"],
                "synthetic_cramers_v_with_is_fraud": row["synthetic_cramers_v"],
                "absolute_difference": row["absolute_difference"],
            }
        )
    return pd.DataFrame(rows).sort_values("feature").reset_index(drop=True)


def max_pair_row(frame: pd.DataFrame, left: str, right: str) -> pd.Series:
    return frame.loc[frame["absolute_difference"].idxmax()]


def build_summary(
    pearson_pairs: pd.DataFrame,
    spearman_pairs: pd.DataFrame,
    cramers_pairs: pd.DataFrame,
    target_numeric: pd.DataFrame,
    target_categorical: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []

    def add_pair_summary(section: str, frame: pd.DataFrame, metric: str) -> None:
        row = max_pair_row(frame, "feature_1", "feature_2")
        rows.extend(
            [
                {
                    "section": section,
                    "metric": "mean_absolute_difference",
                    "value": float(frame["absolute_difference"].mean()),
                    "real_value": "",
                    "synthetic_value": "",
                    "absolute_difference": "",
                    "pair_or_feature": "",
                },
                {
                    "section": section,
                    "metric": "maximum_absolute_difference",
                    "value": float(row["absolute_difference"]),
                    "real_value": float(row[f"real_{metric}"]),
                    "synthetic_value": float(row[f"synthetic_{metric}"]),
                    "absolute_difference": float(row["absolute_difference"]),
                    "pair_or_feature": f"{row['feature_1']} <-> {row['feature_2']}",
                },
            ]
        )

    add_pair_summary("numerical_pearson", pearson_pairs, "correlation")
    add_pair_summary("numerical_spearman", spearman_pairs, "correlation")
    add_pair_summary("categorical_cramers_v", cramers_pairs, "cramers_v")

    def add_target_summary(section: str, frame: pd.DataFrame, real_col: str, synthetic_col: str) -> None:
        real_row = frame.loc[frame[real_col].abs().idxmax()]
        synthetic_row = frame.loc[frame[synthetic_col].abs().idxmax()]
        difference_row = frame.loc[frame["absolute_difference"].idxmax()]
        rows.extend(
            [
                {
                    "section": section,
                    "metric": "strongest_real_association",
                    "value": float(abs(real_row[real_col])),
                    "real_value": float(real_row[real_col]),
                    "synthetic_value": float(real_row[synthetic_col]),
                    "absolute_difference": float(real_row["absolute_difference"]),
                    "pair_or_feature": real_row["feature"],
                },
                {
                    "section": section,
                    "metric": "strongest_synthetic_association",
                    "value": float(abs(synthetic_row[synthetic_col])),
                    "real_value": float(synthetic_row[real_col]),
                    "synthetic_value": float(synthetic_row[synthetic_col]),
                    "absolute_difference": float(synthetic_row["absolute_difference"]),
                    "pair_or_feature": synthetic_row["feature"],
                },
                {
                    "section": section,
                    "metric": "largest_association_difference",
                    "value": float(difference_row["absolute_difference"]),
                    "real_value": float(difference_row[real_col]),
                    "synthetic_value": float(difference_row[synthetic_col]),
                    "absolute_difference": float(difference_row["absolute_difference"]),
                    "pair_or_feature": difference_row["feature"],
                },
            ]
        )

    add_target_summary(
        "target_numeric_point_biserial",
        target_numeric,
        "real_point_biserial_correlation",
        "synthetic_point_biserial_correlation",
    )
    add_target_summary(
        "target_categorical_cramers_v",
        target_categorical,
        "real_cramers_v_with_is_fraud",
        "synthetic_cramers_v_with_is_fraud",
    )
    return pd.DataFrame(rows)


def svg_text(x: float, y: float, value: object, **attributes: object) -> str:
    attrs = " ".join(
        f'{key.replace("_", "-")}="{html.escape(str(attribute))}"'
        for key, attribute in attributes.items()
    )
    return f'<text x="{x:.2f}" y="{y:.2f}" {attrs}>{html.escape(str(value))}</text>'


def svg_header(title: str, width: int, height: int) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        svg_text(
            width / 2,
            28,
            title,
            text_anchor="middle",
            font_size=18,
            font_family="sans-serif",
            font_weight="bold",
        ),
    ]


def write_svg(path: Path, body: Sequence[str]) -> None:
    path.write_text(chr(10).join([*body, "</svg>"]), encoding="utf-8")

def rgb_hex(red: float, green: float, blue: float) -> str:
    return "#%02x%02x%02x" % (
        int(max(0, min(255, round(red)))),
        int(max(0, min(255, round(green)))),
        int(max(0, min(255, round(blue)))),
    )


def interpolate_color(start: tuple[int, int, int], end: tuple[int, int, int], amount: float) -> str:
    amount = max(0.0, min(1.0, amount))
    return rgb_hex(
        start[0] + amount * (end[0] - start[0]),
        start[1] + amount * (end[1] - start[1]),
        start[2] + amount * (end[2] - start[2]),
    )


def diverging_color(value: float, vmin: float, vmax: float) -> str:
    midpoint = 0.0
    blue = (49, 130, 189)
    white = (247, 247, 247)
    red = (214, 39, 40)
    if value <= midpoint:
        amount = 0.0 if vmin == midpoint else (value - vmin) / (midpoint - vmin)
        return interpolate_color(blue, white, amount)
    amount = 0.0 if vmax == midpoint else (value - midpoint) / (vmax - midpoint)
    return interpolate_color(white, red, amount)


def sequential_color(value: float, vmin: float, vmax: float, end: tuple[int, int, int]) -> str:
    amount = 0.0 if vmax == vmin else (value - vmin) / (vmax - vmin)
    return interpolate_color((247, 247, 247), end, amount)


def heatmap_svg(
    path: Path,
    title: str,
    matrix: pd.DataFrame,
    vmin: float,
    vmax: float,
    mode: str,
    decimals: int = 3,
) -> None:
    labels = matrix.columns.tolist()
    cell_size = 92 if len(labels) <= 5 else 78
    left = 165
    top = 78
    right = 145
    bottom = 110
    width = left + len(labels) * cell_size + right
    height = top + len(labels) * cell_size + bottom
    body = svg_header(title, width, height)
    for row_index, row_label in enumerate(labels):
        y = top + row_index * cell_size
        body.append(
            svg_text(
                left - 10,
                y + cell_size / 2 + 4,
                row_label,
                text_anchor="end",
                font_size=11,
                font_family="sans-serif",
            )
        )
        for column_index, column_label in enumerate(labels):
            x = left + column_index * cell_size
            value = float(matrix.loc[row_label, column_label])
            if mode == "diverging":
                fill = diverging_color(value, vmin, vmax)
            else:
                fill = sequential_color(value, vmin, vmax, (117, 107, 177))
            body.append(
                f'<rect x="{x}" y="{y}" width="{cell_size}" height="{cell_size}" fill="{fill}" stroke="white" stroke-width="1"/>'
            )
            body.append(
                svg_text(
                    x + cell_size / 2,
                    y + cell_size / 2 + 4,
                    f"{value:.{decimals}f}",
                    text_anchor="middle",
                    font_size=11,
                    font_family="sans-serif",
                )
            )
    for column_index, label in enumerate(labels):
        x = left + column_index * cell_size + cell_size / 2
        label_y = top - 10
        body.append(
            svg_text(
                x,
                label_y,
                label,
                text_anchor="end",
                font_size=11,
                font_family="sans-serif",
                transform=f"rotate(-45 {x:.2f} {label_y:.2f})",
            )
        )
    legend_x = left + len(labels) * cell_size + 28
    legend_y = top
    legend_height = len(labels) * cell_size
    for index in range(20):
        amount = index / 19
        value = vmax - amount * (vmax - vmin)
        if mode == "diverging":
            fill = diverging_color(value, vmin, vmax)
        else:
            fill = sequential_color(value, vmin, vmax, (117, 107, 177))
        y = legend_y + amount * legend_height
        body.append(
            f'<rect x="{legend_x}" y="{y:.2f}" width="16" height="{legend_height / 20 + 1:.2f}" fill="{fill}"/>'
        )
    for amount in (0.0, 0.5, 1.0):
        value = vmax - amount * (vmax - vmin)
        y = legend_y + amount * legend_height + 4
        body.append(
            svg_text(
                legend_x + 23,
                y,
                f"{value:.{decimals}f}",
                text_anchor="start",
                font_size=10,
                font_family="sans-serif",
            )
        )
    write_svg(path, body)


def save_matrix(matrix: pd.DataFrame, path: Path) -> None:
    matrix.to_csv(path, index_label="feature")


def write_plots(
    pearson_real: pd.DataFrame,
    pearson_synthetic: pd.DataFrame,
    pearson_difference: pd.DataFrame,
    spearman_real: pd.DataFrame,
    spearman_synthetic: pd.DataFrame,
    spearman_difference: pd.DataFrame,
    cramers_real: pd.DataFrame,
    cramers_synthetic: pd.DataFrame,
    cramers_difference: pd.DataFrame,
    plots_dir: Path,
) -> None:
    plots_dir.mkdir(parents=True, exist_ok=True)
    numerical_difference_max = max(
        float(pearson_difference.to_numpy().max()),
        float(spearman_difference.to_numpy().max()),
    )
    if numerical_difference_max <= 0:
        numerical_difference_max = 1.0
    cramers_difference_max = float(cramers_difference.to_numpy().max())
    if cramers_difference_max <= 0:
        cramers_difference_max = 1.0

    heatmap_svg(
        plots_dir / "real_pearson_heatmap.svg",
        "Real Pearson correlation",
        pearson_real,
        -1.0,
        1.0,
        "diverging",
    )
    heatmap_svg(
        plots_dir / "synthetic_pearson_heatmap.svg",
        "Synthetic Pearson correlation",
        pearson_synthetic,
        -1.0,
        1.0,
        "diverging",
    )
    heatmap_svg(
        plots_dir / "pearson_absolute_difference_heatmap.svg",
        "Pearson absolute difference",
        pearson_difference,
        0.0,
        numerical_difference_max,
        "sequential",
    )
    heatmap_svg(
        plots_dir / "real_spearman_heatmap.svg",
        "Real Spearman correlation",
        spearman_real,
        -1.0,
        1.0,
        "diverging",
    )
    heatmap_svg(
        plots_dir / "synthetic_spearman_heatmap.svg",
        "Synthetic Spearman correlation",
        spearman_synthetic,
        -1.0,
        1.0,
        "diverging",
    )
    heatmap_svg(
        plots_dir / "spearman_absolute_difference_heatmap.svg",
        "Spearman absolute difference",
        spearman_difference,
        0.0,
        numerical_difference_max,
        "sequential",
    )
    heatmap_svg(
        plots_dir / "real_cramers_v_heatmap.svg",
        "Real Cramer's V",
        cramers_real,
        0.0,
        1.0,
        "sequential",
    )
    heatmap_svg(
        plots_dir / "synthetic_cramers_v_heatmap.svg",
        "Synthetic Cramer's V",
        cramers_synthetic,
        0.0,
        1.0,
        "sequential",
    )
    heatmap_svg(
        plots_dir / "cramers_v_absolute_difference_heatmap.svg",
        "Cramer's V absolute difference",
        cramers_difference,
        0.0,
        cramers_difference_max,
        "sequential",
    )


def print_results(
    pearson_pairs: pd.DataFrame,
    spearman_pairs: pd.DataFrame,
    cramers_pairs: pd.DataFrame,
    target_numeric: pd.DataFrame,
    target_categorical: pd.DataFrame,
) -> None:
    print("\nPEARSON PAIRS")
    print(pearson_pairs.to_string(index=False, float_format=lambda value: f"{value:.6f}"))
    print("\nSPEARMAN PAIRS")
    print(spearman_pairs.to_string(index=False, float_format=lambda value: f"{value:.6f}"))
    print("\nCRAMER'S V PAIRS")
    print(cramers_pairs.to_string(index=False, float_format=lambda value: f"{value:.6f}"))
    print("\nTARGET-NUMERIC POINT-BISERIAL")
    print(target_numeric.to_string(index=False, float_format=lambda value: f"{value:.6f}"))
    print("\nTARGET-CATEGORICAL CRAMER'S V")
    print(target_categorical.to_string(index=False, float_format=lambda value: f"{value:.6f}"))

    for label, frame in (
        ("Pearson", pearson_pairs),
        ("Spearman", spearman_pairs),
        ("Cramer's V", cramers_pairs),
    ):
        row = frame.loc[frame["absolute_difference"].idxmax()]
        print(
            f"{label} mean absolute difference={frame['absolute_difference'].mean():.6f}; "
            f"max={row['absolute_difference']:.6f} "
            f"({row['feature_1']} <-> {row['feature_2']})"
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

    pearson_real, pearson_synthetic, pearson_pairs = correlation_pairs(
        real, synthetic, "pearson"
    )
    spearman_real, spearman_synthetic, spearman_pairs = correlation_pairs(
        real, synthetic, "spearman"
    )
    pearson_difference = (pearson_real - pearson_synthetic).abs()
    spearman_difference = (spearman_real - spearman_synthetic).abs()
    (
        cramers_real,
        cramers_synthetic,
        cramers_difference,
        cramers_pairs,
    ) = cramers_v_matrices(real, synthetic)
    target_numeric = target_numeric_association(real, synthetic)
    target_categorical = target_categorical_association(cramers_pairs)
    summary = build_summary(
        pearson_pairs,
        spearman_pairs,
        cramers_pairs,
        target_numeric,
        target_categorical,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    pearson_pairs.to_csv(output_dir / "pearson_pairs.csv", index=False)
    spearman_pairs.to_csv(output_dir / "spearman_pairs.csv", index=False)
    cramers_pairs.to_csv(output_dir / "categorical_cramers_v_pairs.csv", index=False)
    target_numeric.to_csv(output_dir / "target_numeric_association.csv", index=False)
    target_categorical.to_csv(
        output_dir / "target_categorical_association.csv", index=False
    )
    summary.to_csv(output_dir / "summary.csv", index=False)
    save_matrix(pearson_real, output_dir / "pearson_real_matrix.csv")
    save_matrix(pearson_synthetic, output_dir / "pearson_synthetic_matrix.csv")
    save_matrix(pearson_difference, output_dir / "pearson_absolute_difference_matrix.csv")
    save_matrix(spearman_real, output_dir / "spearman_real_matrix.csv")
    save_matrix(spearman_synthetic, output_dir / "spearman_synthetic_matrix.csv")
    save_matrix(spearman_difference, output_dir / "spearman_absolute_difference_matrix.csv")
    save_matrix(cramers_real, output_dir / "cramers_v_real_matrix.csv")
    save_matrix(cramers_synthetic, output_dir / "cramers_v_synthetic_matrix.csv")
    save_matrix(cramers_difference, output_dir / "cramers_v_absolute_difference_matrix.csv")

    metadata = {
        "comparison": "actual TabDiff train vs final synthetic",
        "real_path": str(real_path),
        "synthetic_path": str(synthetic_path),
        "real_rows": len(real),
        "synthetic_rows": len(synthetic),
        "numerical_columns": NUMERICAL_COLUMNS,
        "categorical_columns": CATEGORICAL_COLUMNS,
        "target_column": TARGET_COLUMN,
        "transaction_hour_treated_as": "categorical",
        "cramers_v_definition": "standard uncorrected Cramer's V, chi-square correction=False",
        "external_privacy_holdout_loaded": False,
        "external_real_test_loaded": False,
        "class_conditional_evaluated": False,
        "tstr_evaluated": False,
        "dcr_evaluated": False,
        "privacy_evaluated": False,
        "plot_format": "svg",
    }
    (output_dir / "run_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    write_plots(
        pearson_real,
        pearson_synthetic,
        pearson_difference,
        spearman_real,
        spearman_synthetic,
        spearman_difference,
        cramers_real,
        cramers_synthetic,
        cramers_difference,
        output_dir / "plots",
    )
    print_results(
        pearson_pairs,
        spearman_pairs,
        cramers_pairs,
        target_numeric,
        target_categorical,
    )
    print(f"\nOUTPUT_DIR: {output_dir}")
    print("OUTPUT_FILES:")
    for path in sorted(output_dir.rglob("*")):
        if path.is_file():
            print(path)
    print(
        "\nNot evaluated: class-conditional distribution, XGBoost/TSTR, DCR, "
        "Anonymeter, Privacy Holdout, External Real Test, privacy evaluation"
    )


if __name__ == "__main__":
    main()
