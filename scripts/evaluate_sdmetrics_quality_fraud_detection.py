"""Run the official SDMetrics Single Table Quality Report.

Primary comparison:
    Real:      TabDiff/data/credit_fraud_10k/train.csv (7,200 rows)
    Synthetic: data/synthetic/credit_fraud_10k/tabdiff_final_8000.csv (8,000 rows)

SDMetrics 0.31.1 exposes the recommended unified API through
``from sdmetrics.reports import QualityReport``.  That API requires a metadata
object with a ``tables`` key and dictionaries mapping the table name to each
DataFrame.

The default report is preserved exactly.  In this dataset, the default
SDMetrics thresholds can make every Column Pair Trends score NaN when all real
pair associations are below the thresholds.  A second official QualityReport
with both thresholds set to zero is generated only as a clearly labeled
diagnostic so that pair rankings can still be inspected without replacing the
default NaN values.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import inspect
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sdmetrics.reports import QualityReport


TABLE_NAME = "fraud_detection"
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
ALL_COLUMNS = NUMERICAL_COLUMNS + CATEGORICAL_COLUMNS
EXPECTED_COUNTS = {
    "real_rows": 1_050_306,
    "real_fraud": 6_099,
    "synthetic_rows": 1_167_007,
    "synthetic_fraud": 11_633,
}
SELECTED_COLUMNS = ["is_fraud", "amt", "age", "city_pop", "city", "job"]
SELECTED_PAIRS = [
    ("gender", "city"),
    ("city", "job"),
    ("city", "is_fraud"),
    ("job", "is_fraud"),
    ("amt", "is_fraud"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--real-path",
        type=Path,
        default=Path("TabDiff/data/fraud_detection/train.csv"),
    )
    parser.add_argument(
        "--synthetic-path",
        type=Path,
        default=Path("data/synthetic/fraud_detection/tabdiff_final_1167007.csv"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/fidelity/fraud_detection/sdmetrics"),
    )
    parser.add_argument("--expected-synthetic-fraud", type=int, default=11_633)
    return parser.parse_args()


def build_metadata() -> dict:
    columns = {}
    for column in NUMERICAL_COLUMNS:
        columns[column] = {"sdtype": "numerical"}
    for column in CATEGORICAL_COLUMNS:
        columns[column] = {"sdtype": "categorical"}
    return {"tables": {TABLE_NAME: {"columns": columns}}}


def validate_inputs(real: pd.DataFrame, synthetic: pd.DataFrame) -> None:
    expected = set(ALL_COLUMNS)
    count_checks = [
        (len(real) == EXPECTED_COUNTS["real_rows"], f"real rows={len(real)}"),
        (int(real["is_fraud"].sum()) == EXPECTED_COUNTS["real_fraud"], f"real fraud={int(real['is_fraud'].sum())}"),
        (len(synthetic) == EXPECTED_COUNTS["synthetic_rows"], f"synthetic rows={len(synthetic)}"),
        (int(synthetic["is_fraud"].sum()) == EXPECTED_COUNTS["synthetic_fraud"], f"synthetic fraud={int(synthetic['is_fraud'].sum())}"),
    ]
    failed_counts = [message for ok, message in count_checks if not ok]
    if failed_counts:
        raise ValueError("Input count validation failed: " + "; ".join(failed_counts))
    for name, frame in (("real", real), ("synthetic", synthetic)):
        if set(frame.columns) != expected:
            raise ValueError(
                f"{name} columns do not match expected {ALL_COLUMNS}; "
                f"got {frame.columns.tolist()}"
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
        if set(frame["is_fraud"].astype(int).unique()) != {0, 1}:
            raise ValueError(f"{name}.is_fraud is not exactly binary 0/1")


def run_report(
    real: pd.DataFrame,
    synthetic: pd.DataFrame,
    metadata: dict,
    correlation_threshold: float | None = None,
    association_threshold: float | None = None,
) -> QualityReport:
    report = QualityReport()
    if correlation_threshold is not None:
        report.real_correlation_threshold = correlation_threshold
    if association_threshold is not None:
        report.real_association_threshold = association_threshold
    report.generate(
        {TABLE_NAME: real},
        {TABLE_NAME: synthetic},
        metadata,
        verbose=False,
    )
    return report


def score_as_percentage(score: object) -> float:
    if pd.isna(score):
        return np.nan
    return float(score) * 100.0


def get_quality_summary(report: QualityReport, mode: str, note: str) -> dict[str, object]:
    properties = report.get_properties().set_index("Property")["Score"]
    overall = report.get_score()
    shapes = properties.get("Column Shapes", np.nan)
    pairs = properties.get("Column Pair Trends", np.nan)
    return {
        "report_mode": mode,
        "overall_quality_score": overall,
        "overall_quality_percentage": score_as_percentage(overall),
        "column_shapes_score": shapes,
        "column_shapes_percentage": score_as_percentage(shapes),
        "column_pair_trends_score": pairs,
        "column_pair_trends_percentage": score_as_percentage(pairs),
        "note": note,
    }


def save_visualization(
    report: QualityReport,
    property_name: str,
    path: Path,
    mode: str,
    statuses: list[dict[str, object]],
) -> None:
    try:
        figure = report.get_visualization(property_name, table_name=TABLE_NAME)
        figure.write_html(path, include_plotlyjs="cdn")
        statuses.append(
            {
                "report_mode": mode,
                "property": property_name,
                "status": "saved",
                "path": str(path),
                "error": "",
            }
        )
    except Exception as error:  # pragma: no cover - version-specific visualization errors
        statuses.append(
            {
                "report_mode": mode,
                "property": property_name,
                "status": "not_saved",
                "path": str(path),
                "error": f"{type(error).__name__}: {error}",
            }
        )


def select_column_details(details: pd.DataFrame) -> pd.DataFrame:
    result = details[["Table", "Column", "Metric", "Score"]].copy()
    result = result.rename(
        columns={"Table": "table", "Column": "column_name", "Metric": "metric", "Score": "score"}
    )
    result["percentage"] = result["score"] * 100.0
    return result


def save_column_rankings(column_details: pd.DataFrame, output_dir: Path) -> None:
    valid = column_details.dropna(subset=["score"]).copy()
    highest = valid.sort_values("score", ascending=False).head(5).copy()
    lowest = valid.sort_values("score", ascending=True).head(5).copy()
    highest.insert(0, "rank", range(1, len(highest) + 1))
    lowest.insert(0, "rank", range(1, len(lowest) + 1))
    highest.to_csv(output_dir / "highest_quality_columns.csv", index=False)
    lowest.to_csv(output_dir / "lowest_quality_columns.csv", index=False)


def rename_pair_details(details: pd.DataFrame, prefix: str) -> pd.DataFrame:
    base_columns = ["Table", "Column 1", "Column 2", "Metric"]
    columns = [column for column in details.columns if column not in base_columns]
    renamed = details[base_columns + columns].copy()
    rename = {column: f"{prefix}_{column}" for column in columns}
    return renamed.rename(columns=rename)


def save_pair_details_and_rankings(
    default_details: pd.DataFrame,
    diagnostic_details: pd.DataFrame,
    output_dir: Path,
) -> None:
    default_part = rename_pair_details(default_details, "default")
    diagnostic_part = rename_pair_details(diagnostic_details, "threshold0")
    keys = ["Table", "Column 1", "Column 2", "Metric"]
    combined = default_part.merge(diagnostic_part, on=keys, how="outer")
    combined.to_csv(output_dir / "column_pair_trends_details.csv", index=False)
    default_details.to_csv(
        output_dir / "column_pair_trends_default_details.csv", index=False
    )
    diagnostic_details.to_csv(
        output_dir / "column_pair_trends_threshold0_details.csv", index=False
    )

    valid = diagnostic_details.dropna(subset=["Score"]).copy()
    rank_columns = ["Table", "Column 1", "Column 2", "Metric", "Score"]
    highest = valid.sort_values("Score", ascending=False).head(10)[rank_columns].copy()
    lowest = valid.sort_values("Score", ascending=True).head(10)[rank_columns].copy()
    for frame in (highest, lowest):
        frame["Percentage"] = frame["Score"] * 100.0
        frame["Ranking Report"] = (
            "threshold=0 diagnostic; default report preserved separately"
        )
    highest.insert(0, "Rank", range(1, len(highest) + 1))
    lowest.insert(0, "Rank", range(1, len(lowest) + 1))
    highest.to_csv(output_dir / "highest_quality_pairs.csv", index=False)
    lowest.to_csv(output_dir / "lowest_quality_pairs.csv", index=False)


def nan_diagnostic(
    default_pair_details: pd.DataFrame, report: QualityReport
) -> dict[str, object]:
    if "Meets Threshold?" in default_pair_details.columns:
        threshold_false = int(
            (default_pair_details["Meets Threshold?"] == False).sum()
        )
    else:
        threshold_false = np.nan
    error_count = 0
    if "Error" in default_pair_details.columns:
        errors = default_pair_details["Error"].fillna("").astype(str).str.strip()
        error_count = int(errors.ne("").sum())
    score_nan_count = int(default_pair_details["Score"].isna().sum())
    correlation_values = (
        default_pair_details["Real Correlation"].dropna().abs()
        if "Real Correlation" in default_pair_details
        else pd.Series(dtype=float)
    )
    association_values = (
        default_pair_details["Real Association"].dropna()
        if "Real Association" in default_pair_details
        else pd.Series(dtype=float)
    )
    return {
        "default_real_correlation_threshold": report.real_correlation_threshold,
        "default_real_association_threshold": report.real_association_threshold,
        "total_pairs": len(default_pair_details),
        "evaluated_pairs": int(default_pair_details["Score"].notna().sum()),
        "score_nan_count": score_nan_count,
        "threshold_excluded_pairs": int(max(score_nan_count - error_count, 0)),
        "meets_threshold_false_count": threshold_false,
        "calculation_error_pairs": error_count,
        "max_abs_real_correlation": (
            float(correlation_values.max()) if len(correlation_values) else np.nan
        ),
        "max_real_association": (
            float(association_values.max()) if len(association_values) else np.nan
        ),
        "cause": (
            "SDMetrics 0.31.1 applies correlation_threshold=0.5 and "
            "association_threshold=0.3 by default. Pairs below the relevant "
            "Real-data threshold are excluded from scoring and retain official "
            "NaN scores; they are not replaced by zero."
        ),
    }


def save_selected_columns(column_details: pd.DataFrame, output_dir: Path) -> None:
    selected = column_details[
        column_details["column_name"].isin(SELECTED_COLUMNS)
    ].copy()
    selected.to_csv(output_dir / "selected_column_shapes.csv", index=False)


def save_selected_pairs(
    default_details: pd.DataFrame,
    diagnostic_details: pd.DataFrame,
    output_dir: Path,
) -> None:
    default_part = rename_pair_details(default_details, "default")
    diagnostic_part = rename_pair_details(diagnostic_details, "threshold0")
    combined = default_part.merge(
        diagnostic_part,
        on=["Table", "Column 1", "Column 2", "Metric"],
        how="outer",
    )
    wanted = {frozenset(pair) for pair in SELECTED_PAIRS}
    mask = combined.apply(
        lambda row: frozenset((row["Column 1"], row["Column 2"])) in wanted,
        axis=1,
    )
    combined[mask].to_csv(output_dir / "selected_pair_trends.csv", index=False)


def print_report_results(
    default_report: QualityReport,
    diagnostic_report: QualityReport,
    column_details: pd.DataFrame,
    default_pair_details: pd.DataFrame,
    diagnostic_pair_details: pd.DataFrame,
    diagnostic: dict[str, object],
) -> None:
    print("SDMETRICS VERSION:", importlib.metadata.version("sdmetrics"))
    print("QUALITYREPORT API: from sdmetrics.reports import QualityReport")
    print("METADATA FORMAT: {'tables': {table_name: {'columns': ...}}}")
    print("\nDEFAULT QUALITY REPORT")
    print(default_report.get_properties().to_string(index=False))
    print(
        "Overall Quality:",
        default_report.get_score(),
        "=",
        default_report.get_score() * 100,
        "%",
    )
    print("\nDEFAULT COLUMN SHAPES DETAILS")
    print(
        column_details.to_string(
            index=False, float_format=lambda value: f"{value:.6f}"
        )
    )
    print("\nSELECTED COLUMN SHAPES")
    print(
        column_details[column_details["column_name"].isin(SELECTED_COLUMNS)]
        .to_string(index=False, float_format=lambda value: f"{value:.6f}")
    )
    print("\nDEFAULT COLUMN PAIR TRENDS STATUS")
    print(json.dumps(diagnostic, ensure_ascii=False, indent=2, default=str))
    print("\nTHRESHOLD=0 DIAGNOSTIC QUALITY REPORT")
    print(diagnostic_report.get_properties().to_string(index=False))
    print(
        "Threshold=0 valid pair scores:",
        int(diagnostic_pair_details["Score"].notna().sum()),
        "/",
        len(diagnostic_pair_details),
    )
    print("Lowest threshold=0 pairs:")
    print(
        diagnostic_pair_details.dropna(subset=["Score"])
        .sort_values("Score")
        .head(10)
        .to_string(index=False)
    )
    print("Highest threshold=0 pairs:")
    print(
        diagnostic_pair_details.dropna(subset=["Score"])
        .sort_values("Score", ascending=False)
        .head(10)
        .to_string(index=False)
    )


def main() -> None:
    args = parse_args()
    EXPECTED_COUNTS["synthetic_fraud"] = args.expected_synthetic_fraud
    real_path = args.real_path.resolve()
    synthetic_path = args.synthetic_path.resolve()
    output_dir = args.output_dir.resolve()
    if not real_path.is_file():
        raise FileNotFoundError(f"Real reference not found: {real_path}")
    if not synthetic_path.is_file():
        raise FileNotFoundError(f"Synthetic dataset not found: {synthetic_path}")

    real = pd.read_csv(real_path, low_memory=False)
    synthetic = pd.read_csv(synthetic_path, low_memory=False)
    print("REAL SHAPE:", real.shape)
    print("SYNTHETIC SHAPE:", synthetic.shape)
    print("REAL DTYPES:\n", real.dtypes.to_string())
    print("SYNTHETIC DTYPES:\n", synthetic.dtypes.to_string())
    print("Privacy Holdout / External Real Test: not loaded")
    validate_inputs(real, synthetic)
    print("Input schema/count/missing/numerical/target validation: PASSED")

    metadata = build_metadata()
    default_report = run_report(real, synthetic, metadata)
    diagnostic_report = run_report(
        real,
        synthetic,
        metadata,
        correlation_threshold=0.0,
        association_threshold=0.0,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    column_details = select_column_details(
        default_report.get_details("Column Shapes")
    )
    default_pair_details = default_report.get_details("Column Pair Trends")
    diagnostic_pair_details = diagnostic_report.get_details("Column Pair Trends")
    diagnostic = nan_diagnostic(default_pair_details, default_report)

    summary_rows = [
        get_quality_summary(
            default_report,
            "default",
            "Primary official report. Default thresholds are preserved; NaN pair scores are not replaced.",
        ),
        get_quality_summary(
            diagnostic_report,
            "threshold=0 diagnostic",
            "Supplementary official report used for pair ranking only; it does not replace the default report.",
        ),
    ]
    pd.DataFrame(summary_rows).to_csv(output_dir / "quality_summary.csv", index=False)
    column_details.to_csv(output_dir / "column_shapes_details.csv", index=False)
    save_column_rankings(column_details, output_dir)
    save_selected_columns(column_details, output_dir)
    save_pair_details_and_rankings(
        default_pair_details, diagnostic_pair_details, output_dir
    )
    save_selected_pairs(default_pair_details, diagnostic_pair_details, output_dir)
    pd.DataFrame([diagnostic]).to_csv(
        output_dir / "column_pair_trends_nan_diagnostic.csv", index=False
    )
    pd.DataFrame([diagnostic]).to_csv(
        output_dir / "threshold_zero_diagnostic.csv", index=False
    )

    visualization_status: list[dict[str, object]] = []
    for mode, report in (("default", default_report), ("threshold0", diagnostic_report)):
        save_visualization(
            report,
            "Column Shapes",
            plots_dir / f"{mode}_column_shapes.html",
            mode,
            visualization_status,
        )
        save_visualization(
            report,
            "Column Pair Trends",
            plots_dir / f"{mode}_column_pair_trends.html",
            mode,
            visualization_status,
        )
    pd.DataFrame(visualization_status).to_csv(
        output_dir / "visualization_status.csv", index=False
    )

    default_report.save(output_dir / "quality_report_default.pkl")
    diagnostic_report.save(output_dir / "quality_report_threshold0_diagnostic.pkl")
    metadata_for_log = {
        "experiment": "fraud_detection second experiment",
        "sdmetrics_version": importlib.metadata.version("sdmetrics"),
        "quality_report_class": f"{QualityReport.__module__}.{QualityReport.__name__}",
        "generate_signature": str(inspect.signature(QualityReport.generate)),
        "real_path": str(real_path),
        "synthetic_path": str(synthetic_path),
        "real_rows": len(real),
        "synthetic_rows": len(synthetic),
        "real_fraud_rows": int(real["is_fraud"].sum()),
        "synthetic_fraud_rows": int(synthetic["is_fraud"].sum()),
        "metadata": metadata,
        "default_thresholds": {
            "real_correlation_threshold": default_report.real_correlation_threshold,
            "real_association_threshold": default_report.real_association_threshold,
        },
        "threshold0_diagnostic": {
            "real_correlation_threshold": diagnostic_report.real_correlation_threshold,
            "real_association_threshold": diagnostic_report.real_association_threshold,
        },
        "pair_nan_diagnostic": diagnostic,
        "external_privacy_holdout_loaded": False,
        "external_real_test_loaded": False,
        "c2st_evaluated": False,
        "tstr_evaluated": False,
        "xgboost_evaluated": False,
        "dcr_evaluated": False,
        "anonymeter_evaluated": False,
        "privacy_evaluated": False,
        "additional_tabdiff_training": False,
        "hyperparameter_tuning": False,
        "conditional_recomputed": False,
        "visualizations": visualization_status,
    }
    (output_dir / "run_metadata.json").write_text(
        json.dumps(metadata_for_log, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    print_report_results(
        default_report,
        diagnostic_report,
        column_details,
        default_pair_details,
        diagnostic_pair_details,
        diagnostic,
    )
    print("\nOUTPUT_DIR:", output_dir)
    print(
        "Not evaluated: C2ST, TSTR, XGBoost, DCR, Anonymeter, privacy, "
        "Privacy Holdout, External Real Test"
    )


if __name__ == "__main__":
    main()
