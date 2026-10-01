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


TABLE_NAME = "credit_fraud_10k"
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
        default=Path("results/fidelity/credit_fraud_10k/sdmetrics"),
    )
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
    highest = valid.sort_values("score", ascending=False).head(3).copy()
    lowest = valid.sort_values("score", ascending=True).head(3).copy()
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
    highest = valid.sort_values("Score", ascending=False).head(5)[rank_columns].copy()
    lowest = valid.sort_values("Score", ascending=True).head(5)[rank_columns].copy()
    for frame in (highest, lowest):
        frame["Percentage"] = frame["Score"] * 100.0
        frame["Ranking Report"] = "threshold=0 diagnostic; default report preserved separately"
    highest.insert(0, "Rank", range(1, len(highest) + 1))
    lowest.insert(0, "Rank", range(1, len(lowest) + 1))
    highest.to_csv(output_dir / "highest_quality_pairs.csv", index=False)
    lowest.to_csv(output_dir / "lowest_quality_pairs.csv", index=False)


def nan_diagnostic(default_pair_details: pd.DataFrame, report: QualityReport) -> dict[str, object]:
    threshold_false = int((default_pair_details["Meets Threshold?"] == False).sum())
    error_count = 0
    if "Error" in default_pair_details.columns:
        error_count = int(default_pair_details["Error"].notna().sum())
    correlation_values = default_pair_details["Real Correlation"].dropna().abs()
    association_values = default_pair_details["Real Association"].dropna()
    return {
        "default_real_correlation_threshold": report.real_correlation_threshold,
        "default_real_association_threshold": report.real_association_threshold,
        "pair_count": len(default_pair_details),
        "score_nan_count": int(default_pair_details["Score"].isna().sum()),
        "meets_threshold_false_count": threshold_false,
        "error_count": error_count,
        "max_abs_real_correlation": float(correlation_values.max()) if len(correlation_values) else np.nan,
        "max_real_association": float(association_values.max()) if len(association_values) else np.nan,
        "cause": (
            "Default thresholds exclude all pairs because every real numerical correlation "
            "is below 0.5 and every real categorical association is below 0.3; "
            "the official report preserves those pair scores as NaN."
        ),
    }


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
    print("REAL DATA FORMAT: {table_name: pandas.DataFrame}")
    print("SYNTHETIC DATA FORMAT: {table_name: pandas.DataFrame}")
    print("\nDEFAULT QUALITY REPORT")
    print(default_report.get_properties().to_string(index=False))
    print("Overall Quality:", default_report.get_score(), "=", default_report.get_score() * 100, "%")
    print("\nDEFAULT COLUMN SHAPES DETAILS")
    print(column_details.to_string(index=False, float_format=lambda value: f"{value:.6f}"))
    print("\nDEFAULT COLUMN PAIR TRENDS NaN DIAGNOSTIC")
    print(json.dumps(diagnostic, ensure_ascii=False, indent=2, default=str))
    print(default_pair_details.to_string(index=False))
    print("\nTHRESHOLD=0 DIAGNOSTIC QUALITY REPORT (for pair ranking only)")
    print(diagnostic_report.get_properties().to_string(index=False))
    print(
        "Threshold=0 Column Pair Trends details valid scores:",
        int(diagnostic_pair_details["Score"].notna().sum()),
        "/",
        len(diagnostic_pair_details),
    )
    print("Lowest threshold=0 pairs:")
    print(
        diagnostic_pair_details.dropna(subset=["Score"])
        .sort_values("Score")
        .head(5)
        .to_string(index=False)
    )
    print("Highest threshold=0 pairs:")
    print(
        diagnostic_pair_details.dropna(subset=["Score"])
        .sort_values("Score", ascending=False)
        .head(5)
        .to_string(index=False)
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
    print("REAL SHAPE:", real.shape)
    print("SYNTHETIC SHAPE:", synthetic.shape)
    print("REAL DTYPES:\n", real.dtypes.to_string())
    print("SYNTHETIC DTYPES:\n", synthetic.dtypes.to_string())
    validate_inputs(real, synthetic)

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
            "Primary official report. Default thresholds are preserved; Column Pair Trends NaN is not replaced.",
        ),
        get_quality_summary(
            diagnostic_report,
            "threshold=0 diagnostic",
            "Supplementary official report used only to rank all pairs after default threshold exclusion; not the primary report.",
        ),
    ]
    pd.DataFrame(summary_rows).to_csv(output_dir / "quality_summary.csv", index=False)
    column_details.to_csv(output_dir / "column_shapes_details.csv", index=False)
    save_column_rankings(column_details, output_dir)
    save_pair_details_and_rankings(
        default_pair_details, diagnostic_pair_details, output_dir
    )
    pd.DataFrame([diagnostic]).to_csv(output_dir / "column_pair_trends_nan_diagnostic.csv", index=False)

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
        "sdmetrics_version": importlib.metadata.version("sdmetrics"),
        "quality_report_class": f"{QualityReport.__module__}.{QualityReport.__name__}",
        "generate_signature": str(inspect.signature(QualityReport.generate)),
        "real_path": str(real_path),
        "synthetic_path": str(synthetic_path),
        "real_rows": len(real),
        "synthetic_rows": len(synthetic),
        "metadata": metadata,
        "default_thresholds": {
            "real_correlation_threshold": default_report.real_correlation_threshold,
            "real_association_threshold": default_report.real_association_threshold,
        },
        "threshold0_diagnostic": {
            "real_correlation_threshold": diagnostic_report.real_correlation_threshold,
            "real_association_threshold": diagnostic_report.real_association_threshold,
        },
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
    print("Not evaluated: C2ST, TSTR, XGBoost, DCR, Anonymeter, privacy, Privacy Holdout, External Real Test")


if __name__ == "__main__":
    main()
