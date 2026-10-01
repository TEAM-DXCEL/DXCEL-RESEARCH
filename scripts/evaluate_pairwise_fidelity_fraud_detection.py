#!/usr/bin/env python3
"""Evaluate pairwise/dependency fidelity for fraud_detection.

The Actual TabDiff Train and final Synthetic Train are the only inputs. All
metrics use the complete data; no row sampling is used. Categorical
association uses compact contingency tables, not one-hot matrices.
"""

from __future__ import annotations

import html
import json
import platform
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REAL_PATH = PROJECT_ROOT / "TabDiff/data/fraud_detection/train.csv"
SYNTHETIC_PATH = PROJECT_ROOT / (
    "data/synthetic/fraud_detection/tabdiff_final_1167007.csv"
)
OUTPUT_DIR = PROJECT_ROOT / "results/fidelity/fraud_detection/pairwise"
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
RANDOM_SEED = 42
EXPECTED_SYNTHETIC_FRAUD = 11_633


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def safe_filename(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_")


def require_schema(frame: pd.DataFrame, expected: list[str], label: str) -> None:
    if list(frame.columns) != expected:
        raise ValueError(
            f"{label} schema mismatch. Expected {expected}, got {list(frame.columns)}"
        )


def validate_inputs(real: pd.DataFrame, synthetic: pd.DataFrame) -> None:
    expected = [
        (len(real) == 1_050_306, f"Actual Train rows={len(real)}"),
        (int(real[TARGET].sum()) == 6_099, f"Actual Train fraud={int(real[TARGET].sum())}"),
        (len(synthetic) == 1_167_007, f"Synthetic rows={len(synthetic)}"),
        (int(synthetic[TARGET].sum()) == EXPECTED_SYNTHETIC_FRAUD, f"Synthetic fraud={int(synthetic[TARGET].sum())}"),
    ]
    failures = [message for ok, message in expected if not ok]
    if failures:
        raise ValueError("Input count validation failed: " + "; ".join(failures))
    for label, frame in (("Actual Train", real), ("Synthetic", synthetic)):
        for column in NUMERICAL_COLUMNS:
            values = frame[column].to_numpy(dtype=np.float64)
            if not np.isfinite(values).all():
                raise ValueError(f"{label} contains NaN/Inf in {column}")
        if set(frame[TARGET].dropna().unique()) - {0, 1}:
            raise ValueError(f"{label} contains invalid {TARGET} values")


def upper_triangle_pairs(columns: list[str]) -> list[tuple[str, str]]:
    return [(columns[i], columns[j]) for i in range(len(columns)) for j in range(i + 1, len(columns))]


def correlation_pair_metrics(
    real: pd.DataFrame, synthetic: pd.DataFrame, method: str
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    real_corr = real[NUMERICAL_COLUMNS].corr(method=method)
    synthetic_corr = synthetic[NUMERICAL_COLUMNS].corr(method=method)
    rows: list[dict[str, object]] = []
    for column_1, column_2 in upper_triangle_pairs(NUMERICAL_COLUMNS):
        real_value = float(real_corr.loc[column_1, column_2])
        synthetic_value = float(synthetic_corr.loc[column_1, column_2])
        rows.append(
            {
                "column_1": column_1,
                "column_2": column_2,
                "real_correlation": real_value,
                "synthetic_correlation": synthetic_value,
                "absolute_difference": abs(real_value - synthetic_value),
            }
        )
    return pd.DataFrame(rows), real_corr, synthetic_corr


def correlation_summary(pairs: pd.DataFrame, method: str) -> dict[str, object]:
    largest = pairs.loc[pairs["absolute_difference"].idxmax()]
    return {
        "dependency_type": method,
        "mean_absolute_difference": float(pairs["absolute_difference"].mean()),
        "median_absolute_difference": float(pairs["absolute_difference"].median()),
        "maximum_absolute_difference": float(largest["absolute_difference"]),
        "maximum_difference_pair": f"{largest['column_1']} <-> {largest['column_2']}",
    }


def union_levels(real: pd.Series, synthetic: pd.Series) -> pd.Index:
    real_values = pd.Index(pd.unique(real.dropna()))
    synthetic_values = pd.Index(pd.unique(synthetic.dropna()))
    return real_values.union(synthetic_values)


def contingency_counts(
    frame: pd.DataFrame,
    column_1: str,
    column_2: str,
    levels_1: pd.Index,
    levels_2: pd.Index,
) -> np.ndarray:
    codes_1 = pd.Categorical(frame[column_1], categories=levels_1).codes
    codes_2 = pd.Categorical(frame[column_2], categories=levels_2).codes
    mask = (codes_1 >= 0) & (codes_2 >= 0)
    width = len(levels_2)
    flat = codes_1[mask].astype(np.int64) * width + codes_2[mask].astype(np.int64)
    return np.bincount(flat, minlength=len(levels_1) * width).reshape(
        len(levels_1), width
    )


def cramers_v_from_counts(counts: np.ndarray) -> float:
    if counts.size == 0:
        return 0.0
    counts = counts[counts.sum(axis=1) > 0]
    counts = counts[:, counts.sum(axis=0) > 0]
    if min(counts.shape) <= 1:
        return 0.0
    chi2 = float(chi2_contingency(counts, correction=False)[0])
    n = float(counts.sum())
    denominator = min(counts.shape[0] - 1, counts.shape[1] - 1)
    if n == 0 or denominator <= 0:
        return 0.0
    return float(np.sqrt((chi2 / n) / denominator))


def cramers_v_pair(
    real: pd.DataFrame,
    synthetic: pd.DataFrame,
    column_1: str,
    column_2: str,
) -> tuple[float, float]:
    levels_1 = union_levels(real[column_1], synthetic[column_1])
    levels_2 = union_levels(real[column_2], synthetic[column_2])
    real_counts = contingency_counts(real, column_1, column_2, levels_1, levels_2)
    synthetic_counts = contingency_counts(
        synthetic, column_1, column_2, levels_1, levels_2
    )
    return cramers_v_from_counts(real_counts), cramers_v_from_counts(synthetic_counts)


def categorical_pair_metrics(
    real: pd.DataFrame, synthetic: pd.DataFrame
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for column_1, column_2 in upper_triangle_pairs(CATEGORICAL_FEATURE_COLUMNS):
        real_value, synthetic_value = cramers_v_pair(
            real, synthetic, column_1, column_2
        )
        rows.append(
            {
                "column_1": column_1,
                "column_2": column_2,
                "real_cramers_v": real_value,
                "synthetic_cramers_v": synthetic_value,
                "absolute_difference": abs(real_value - synthetic_value),
            }
        )
    return pd.DataFrame(rows)


def categorical_pair_summary(pairs: pd.DataFrame) -> dict[str, object]:
    largest = pairs.loc[pairs["absolute_difference"].idxmax()]
    return {
        "dependency_type": "cramers_v_feature_only",
        "mean_absolute_difference": float(pairs["absolute_difference"].mean()),
        "median_absolute_difference": float(pairs["absolute_difference"].median()),
        "maximum_absolute_difference": float(largest["absolute_difference"]),
        "maximum_difference_pair": f"{largest['column_1']} <-> {largest['column_2']}",
    }


def target_numerical_metrics(real: pd.DataFrame, synthetic: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for column in NUMERICAL_COLUMNS:
        real_value = float(np.corrcoef(real[TARGET].to_numpy(dtype=float), real[column].to_numpy(dtype=float))[0, 1])
        synthetic_value = float(np.corrcoef(synthetic[TARGET].to_numpy(dtype=float), synthetic[column].to_numpy(dtype=float))[0, 1])
        rows.append(
            {
                "target": TARGET,
                "feature": column,
                "association_definition": "Pearson correlation with binary target (point-biserial equivalent)",
                "real_association": real_value,
                "synthetic_association": synthetic_value,
                "absolute_difference": abs(real_value - synthetic_value),
            }
        )
    return pd.DataFrame(rows)


def target_categorical_metrics(real: pd.DataFrame, synthetic: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for feature in CATEGORICAL_FEATURE_COLUMNS:
        real_value, synthetic_value = cramers_v_pair(
            real, synthetic, TARGET, feature
        )
        rows.append(
            {
                "target": TARGET,
                "feature": feature,
                "association_definition": "Cramer's V",
                "real_association": real_value,
                "synthetic_association": synthetic_value,
                "absolute_difference": abs(real_value - synthetic_value),
            }
        )
    return pd.DataFrame(rows)


def matrix_from_pairs(
    columns: list[str], pairs: pd.DataFrame, value_column: str
) -> pd.DataFrame:
    matrix = pd.DataFrame(np.eye(len(columns)), index=columns, columns=columns)
    for row in pairs.itertuples(index=False):
        matrix.loc[row.column_1, row.column_2] = getattr(row, value_column)
        matrix.loc[row.column_2, row.column_1] = getattr(row, value_column)
    return matrix


def matrix_from_difference(
    columns: list[str], pairs: pd.DataFrame
) -> pd.DataFrame:
    matrix = pd.DataFrame(np.zeros((len(columns), len(columns))), index=columns, columns=columns)
    for row in pairs.itertuples(index=False):
        value = row.absolute_difference
        matrix.loc[row.column_1, row.column_2] = value
        matrix.loc[row.column_2, row.column_1] = value
    return matrix


def color_for_value(value: float, vmin: float, vmax: float, diverging: bool) -> str:
    if vmax <= vmin:
        ratio = 0.0
    else:
        ratio = min(1.0, max(0.0, (value - vmin) / (vmax - vmin)))
    if diverging:
        if value < 0:
            strength = min(1.0, abs(value) / max(abs(vmin), 1e-12))
            red, green, blue = int(255 * (1 - strength)), int(255 * (1 - strength)), 255
        else:
            strength = min(1.0, value / max(abs(vmax), 1e-12))
            red, green, blue = 255, int(255 * (1 - strength)), int(255 * (1 - strength))
    else:
        red, green, blue = 255, int(255 * (1 - ratio)), int(255 * (1 - ratio))
    return f"#{red:02x}{green:02x}{blue:02x}"


def heatmap_svg(matrix: pd.DataFrame, title: str, path: Path, vmin: float, vmax: float, diverging: bool) -> None:
    labels = list(matrix.columns)
    n = len(labels)
    cell = 78 if n <= 7 else 70
    left, top = 170, 120
    width = left + cell * n + 30
    height = top + cell * n + 45
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<style>text{font-family:Arial,sans-serif;font-size:11px}.title{font-size:16px;font-weight:600}.cell{stroke:#ffffff;stroke-width:1}</style>',
        f'<text x="20" y="28" class="title">{html.escape(title)}</text>',
    ]
    for j, label in enumerate(labels):
        x = left + j * cell + cell / 2
        lines.append(f'<text x="{x:.2f}" y="{top - 10}" text-anchor="middle" transform="rotate(-45 {x:.2f},{top - 10})">{html.escape(label[:14])}</text>')
    for i, row_label in enumerate(labels):
        y = top + i * cell + cell / 2 + 4
        lines.append(f'<text x="{left - 8}" y="{y:.2f}" text-anchor="end">{html.escape(row_label[:22])}</text>')
        for j, col_label in enumerate(labels):
            value = float(matrix.loc[row_label, col_label])
            x = left + j * cell
            y0 = top + i * cell
            fill = color_for_value(value, vmin, vmax, diverging)
            text_color = "#ffffff" if (value > (vmin + vmax) / 2 and not diverging) or abs(value) > 0.55 * max(abs(vmin), abs(vmax), 1e-12) else "#222222"
            lines.append(f'<rect x="{x}" y="{y0}" width="{cell}" height="{cell}" fill="{fill}" class="cell"/>')
            lines.append(f'<text x="{x + cell / 2}" y="{y0 + cell / 2 + 4}" text-anchor="middle" fill="{text_color}">{value:.3f}</text>')
    lines.append(f'<text x="{left}" y="{height - 12}">Scale: {vmin:.3g} to {vmax:.3g}</text>')
    lines.append("</svg>")
    path.write_text("\n".join(lines), encoding="utf-8")


def target_bar_svg(frame: pd.DataFrame, title: str, path: Path) -> None:
    labels = frame["feature"].tolist()
    real_values = frame["real_association"].to_numpy(dtype=float)
    synthetic_values = frame["synthetic_association"].to_numpy(dtype=float)
    n = len(labels)
    width, height = 1200, max(500, 230 + 35 * n)
    left, right, top, bottom = 250, 40, 60, 70
    plot_w, plot_h = width - left - right, height - top - bottom
    max_abs = max(float(np.max(np.abs(real_values))), float(np.max(np.abs(synthetic_values))), 1e-9)
    zero_x = left + plot_w / 2
    scale = plot_w / 2 / max_abs
    row_h = plot_h / max(n, 1)
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<style>text{font-family:Arial,sans-serif;font-size:12px}.title{font-size:17px;font-weight:600}.real{fill:#4C78A8}.synthetic{fill:#F58518}.grid{stroke:#dddddd;stroke-width:1}.axis{stroke:#444;stroke-width:1}</style>',
        f'<text x="20" y="28" class="title">{html.escape(title)}</text>',
        f'<line x1="{zero_x}" y1="{top}" x2="{zero_x}" y2="{top + plot_h}" class="axis"/>',
    ]
    for i in range(5):
        value = -max_abs + 2 * max_abs * i / 4
        x = zero_x + value * scale
        lines.append(f'<line x1="{x:.2f}" y1="{top}" x2="{x:.2f}" y2="{top + plot_h}" class="grid"/>')
        lines.append(f'<text x="{x - 18:.2f}" y="{height - 45}">{value:.3g}</text>')
    for i, label in enumerate(labels):
        center = top + i * row_h + row_h / 2
        bar_h = max(6, row_h * 0.25)
        rv = real_values[i] * scale
        sv = synthetic_values[i] * scale
        lines.append(f'<text x="{left - 8}" y="{center + 4:.2f}" text-anchor="end">{html.escape(str(label)[:38])}</text>')
        lines.append(f'<rect x="{min(zero_x, zero_x + rv):.2f}" y="{center - bar_h - 2:.2f}" width="{abs(rv):.2f}" height="{bar_h:.2f}" class="real"/>')
        lines.append(f'<rect x="{min(zero_x, zero_x + sv):.2f}" y="{center + 2:.2f}" width="{abs(sv):.2f}" height="{bar_h:.2f}" class="synthetic"/>')
    lines.append(f'<rect x="{width - 220}" y="{top - 20}" width="13" height="13" class="real"/><text x="{width - 200}" y="{top - 8}">Real</text>')
    lines.append(f'<rect x="{width - 140}" y="{top - 20}" width="13" height="13" class="synthetic"/><text x="{width - 120}" y="{top - 8}">Synthetic</text>')
    lines.append("</svg>")
    path.write_text("\n".join(lines), encoding="utf-8")


def write_csv(frame: pd.DataFrame, filename: str) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUTPUT_DIR / filename, index=False)


def make_plots(
    pearson_real: pd.DataFrame,
    pearson_synthetic: pd.DataFrame,
    pearson_pairs: pd.DataFrame,
    spearman_real: pd.DataFrame,
    spearman_synthetic: pd.DataFrame,
    spearman_pairs: pd.DataFrame,
    categorical_pairs: pd.DataFrame,
    target_numeric: pd.DataFrame,
    target_categorical: pd.DataFrame,
) -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    numerical = NUMERICAL_COLUMNS
    categorical = CATEGORICAL_FEATURE_COLUMNS
    heatmap_svg(
        pearson_real, "Real Pearson correlation", PLOTS_DIR / "real_pearson.svg", -1.0, 1.0, True
    )
    heatmap_svg(
        pearson_synthetic, "Synthetic Pearson correlation", PLOTS_DIR / "synthetic_pearson.svg", -1.0, 1.0, True
    )
    heatmap_svg(
        matrix_from_difference(numerical, pearson_pairs), "Pearson absolute difference", PLOTS_DIR / "pearson_absolute_difference.svg", 0.0, max(float(pearson_pairs["absolute_difference"].max()), 1e-12), False
    )
    heatmap_svg(
        spearman_real, "Real Spearman correlation", PLOTS_DIR / "real_spearman.svg", -1.0, 1.0, True
    )
    heatmap_svg(
        spearman_synthetic, "Synthetic Spearman correlation", PLOTS_DIR / "synthetic_spearman.svg", -1.0, 1.0, True
    )
    heatmap_svg(
        matrix_from_difference(numerical, spearman_pairs), "Spearman absolute difference", PLOTS_DIR / "spearman_absolute_difference.svg", 0.0, max(float(spearman_pairs["absolute_difference"].max()), 1e-12), False
    )

    cat_real = matrix_from_pairs(categorical, categorical_pairs, "real_cramers_v")
    cat_synthetic = matrix_from_pairs(categorical, categorical_pairs, "synthetic_cramers_v")
    heatmap_svg(cat_real, "Real Cramer's V", PLOTS_DIR / "real_cramers_v.svg", 0.0, 1.0, False)
    heatmap_svg(cat_synthetic, "Synthetic Cramer's V", PLOTS_DIR / "synthetic_cramers_v.svg", 0.0, 1.0, False)
    heatmap_svg(
        matrix_from_difference(categorical, categorical_pairs), "Cramer's V absolute difference", PLOTS_DIR / "cramers_v_absolute_difference.svg", 0.0, max(float(categorical_pairs["absolute_difference"].max()), 1e-12), False
    )
    target_bar_svg(target_numeric, "Numerical feature association with is_fraud", PLOTS_DIR / "fraud_numerical_association.svg")
    target_bar_svg(target_categorical, "Categorical feature association with is_fraud", PLOTS_DIR / "fraud_categorical_association.svg")


def make_summary(
    pearson_summary: dict[str, object],
    spearman_summary: dict[str, object],
    categorical_summary: dict[str, object],
    target_numeric: pd.DataFrame,
    target_categorical: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for summary in (pearson_summary, spearman_summary, categorical_summary):
        for metric, value in summary.items():
            if metric == "dependency_type":
                continue
            rows.append({"section": summary["dependency_type"], "metric": metric, "value": value})

    numeric_largest = target_numeric.loc[target_numeric["absolute_difference"].idxmax()]
    categorical_largest = target_categorical.loc[target_categorical["absolute_difference"].idxmax()]
    rows.extend(
        [
            {"section": "target_numerical", "metric": "largest_absolute_difference", "value": numeric_largest["absolute_difference"]},
            {"section": "target_numerical", "metric": "largest_difference_feature", "value": numeric_largest["feature"]},
            {"section": "target_categorical", "metric": "largest_absolute_difference", "value": categorical_largest["absolute_difference"]},
            {"section": "target_categorical", "metric": "largest_difference_feature", "value": categorical_largest["feature"]},
        ]
    )

    all_target = pd.concat(
        [
            target_numeric.assign(association_type="numerical"),
            target_categorical.assign(association_type="categorical"),
        ],
        ignore_index=True,
    ).sort_values("absolute_difference", ascending=False).reset_index(drop=True)
    all_target.insert(0, "rank_by_absolute_difference", np.arange(1, len(all_target) + 1))
    return pd.DataFrame(rows), all_target


def versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "scipy": __import__("scipy").__version__,
    }


def main() -> None:
    if not REAL_PATH.exists():
        raise FileNotFoundError(f"Actual Train reference not found: {REAL_PATH}")
    if not SYNTHETIC_PATH.exists():
        raise FileNotFoundError(f"Synthetic file not found: {SYNTHETIC_PATH}")

    print(f"Real reference: {REAL_PATH}")
    print(f"Synthetic: {SYNTHETIC_PATH}")
    print("Privacy Holdout / External Real Test: not loaded")
    print("Conditional / SDMetrics / C2ST / TSTR / DCR / Anonymeter: not run")

    real = pd.read_csv(REAL_PATH)
    synthetic = pd.read_csv(SYNTHETIC_PATH)
    require_schema(real, ALL_COLUMNS, "Actual TabDiff Train")
    require_schema(synthetic, ALL_COLUMNS, "Synthetic")
    validate_inputs(real, synthetic)
    print(f"Actual TabDiff Train shape: {real.shape}")
    print(f"Synthetic shape: {synthetic.shape}")

    pearson_pairs, pearson_real, pearson_synthetic = correlation_pair_metrics(real, synthetic, "pearson")
    spearman_pairs, spearman_real, spearman_synthetic = correlation_pair_metrics(real, synthetic, "spearman")
    categorical_pairs = categorical_pair_metrics(real, synthetic)
    target_numeric = target_numerical_metrics(real, synthetic)
    target_categorical = target_categorical_metrics(real, synthetic)

    pearson_summary = correlation_summary(pearson_pairs, "pearson")
    spearman_summary = correlation_summary(spearman_pairs, "spearman")
    categorical_summary = categorical_pair_summary(categorical_pairs)
    summary, target_ranking = make_summary(
        pearson_summary, spearman_summary, categorical_summary, target_numeric, target_categorical
    )

    write_csv(pearson_pairs, "pearson_pairwise.csv")
    write_csv(spearman_pairs, "spearman_pairwise.csv")
    write_csv(categorical_pairs, "cramers_v_pairwise.csv")
    write_csv(target_numeric, "fraud_numerical_association.csv")
    write_csv(target_categorical, "fraud_categorical_association.csv")
    write_csv(summary, "pairwise_summary.csv")
    write_csv(target_ranking, "fraud_association_ranking.csv")

    make_plots(
        pearson_real,
        pearson_synthetic,
        pearson_pairs,
        spearman_real,
        spearman_synthetic,
        spearman_pairs,
        categorical_pairs,
        target_numeric,
        target_categorical,
    )

    metadata = {
        "created_at_utc": utc_now(),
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
        "categorical_method": "factorized contingency table + scipy.stats.chi2_contingency(correction=False)",
        "target_numerical_method": "Pearson correlation with binary target (point-biserial equivalent)",
        "privacy_holdout_loaded": False,
        "external_real_test_loaded": False,
        "conditional_or_followup_evaluations_run": False,
        "evaluation_scope": "pairwise/dependency fidelity only",
        "packages": versions(),
        "output_files": [
            "pearson_pairwise.csv",
            "spearman_pairwise.csv",
            "cramers_v_pairwise.csv",
            "fraud_numerical_association.csv",
            "fraud_categorical_association.csv",
            "fraud_association_ranking.csv",
            "pairwise_summary.csv",
            "run_metadata.json",
            "plots/",
        ],
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "run_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )

    print("\nPearson summary:", pearson_summary)
    print("Spearman summary:", spearman_summary)
    print("Categorical summary:", categorical_summary)
    print("\nFraud numerical association")
    print(target_numeric.to_string(index=False))
    print("\nFraud categorical association")
    print(target_categorical.to_string(index=False))
    print(f"\nResults written to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
