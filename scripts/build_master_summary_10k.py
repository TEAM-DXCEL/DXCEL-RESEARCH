#!/usr/bin/env python3
"""Build a read-only master summary from completed credit_fraud_10k results.

This script does not load raw datasets and does not run a model, attack, or
new evaluation.  It reads the previously saved CSV/JSON result artifacts,
computes only the requested descriptive aggregations, and writes a combined
Fidelity--Utility--Privacy summary.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import mean
from typing import Any


ROOT = Path("results")
DEFAULT_OUTPUT_DIR = ROOT / "summary" / "credit_fraud_10k"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Required result file not found: {path}")
    with path.open("r", encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Required result file not found: {path}")
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def as_float(value: str | None) -> float:
    if value is None or value == "" or value.lower() == "nan":
        raise ValueError(f"Expected numeric value, got {value!r}")
    return float(value)


def fmt(value: float, digits: int = 6) -> str:
    return f"{value:.{digits}f}"


def pct(value: float, digits: int = 2) -> str:
    return f"{value * 100:.{digits}f}%"


def add_row(
    rows: list[dict[str, str]],
    dimension: str,
    analysis: str,
    metric: str,
    result: str,
    interpretation: str,
) -> None:
    rows.append(
        {
            "Dimension": dimension,
            "Analysis": analysis,
            "Metric": metric,
            "Result": result,
            "Interpretation": interpretation,
        }
    )


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["Dimension", "Analysis", "Metric", "Result", "Interpretation"]
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def collect_fidelity() -> tuple[list[dict[str, str]], dict[str, Any]]:
    base = ROOT / "fidelity" / "credit_fraud_10k"
    numerical = read_csv(base / "marginal" / "numerical_metrics.csv")
    categorical = read_csv(base / "marginal" / "categorical_metrics.csv")
    target = read_csv(base / "marginal" / "target_distribution.csv")[0]
    pairwise = read_csv(base / "pairwise" / "summary.csv")
    target_numeric = read_csv(base / "pairwise" / "target_numeric_association.csv")
    target_categorical = read_csv(base / "pairwise" / "target_categorical_association.csv")
    conditional_num = read_csv(base / "conditional" / "numerical_conditional_metrics.csv")
    conditional_cat = read_csv(base / "conditional" / "categorical_conditional_metrics.csv")
    sdmetrics = read_csv(base / "sdmetrics" / "quality_summary.csv")
    c2st = read_csv(base / "c2st" / "c2st_summary.csv")

    rows: list[dict[str, str]] = []

    marginal_ks = [as_float(row["ks_complement"]) for row in numerical]
    worst_marginal_ks = min(numerical, key=lambda row: as_float(row["ks_complement"]))
    categorical_jsd = [as_float(row["js_divergence"]) for row in categorical]
    worst_categorical_jsd = max(categorical, key=lambda row: as_float(row["js_divergence"]))
    mean_ks = mean(marginal_ks)
    mean_jsd = mean(categorical_jsd)
    fraud_difference = as_float(target["proportion_absolute_difference"])

    add_row(rows, "Fidelity", "Marginal", "Mean Numerical KS Complement", fmt(mean_ks),
            "Four numerical columns averaged from the saved marginal metrics.")
    add_row(rows, "Fidelity", "Marginal", "Minimum Numerical KS Complement",
            f"{fmt(as_float(worst_marginal_ks['ks_complement']))} ({worst_marginal_ks['column']})",
            "Lowest numerical marginal similarity in the saved results.")
    add_row(rows, "Fidelity", "Marginal", "Mean Categorical JSD (5 columns including is_fraud)",
            fmt(mean_jsd), "Categorical marginal divergence averaged over the saved categorical metrics.")
    add_row(rows, "Fidelity", "Marginal", "Maximum Categorical JSD",
            f"{fmt(as_float(worst_categorical_jsd['js_divergence']))} ({worst_categorical_jsd['column']})",
            "Largest categorical marginal divergence in the saved results.")
    add_row(rows, "Fidelity", "Marginal", "Fraud Proportion Real → Synthetic",
            f"{pct(as_float(target['real_fraud_proportion']), 4)} → {pct(as_float(target['synthetic_fraud_proportion']), 4)}; absolute difference {pct(fraud_difference, 4)}",
            "Population-level target prevalence comparison; not a conditional result.")

    def pair_value(section: str, metric: str) -> dict[str, str]:
        for row in pairwise:
            if row["section"] == section and row["metric"] == metric:
                return row
        raise KeyError(f"Pairwise row not found: {section}/{metric}")

    pearson_mean = as_float(pair_value("numerical_pearson", "mean_absolute_difference")["value"])
    spearman_mean = as_float(pair_value("numerical_spearman", "mean_absolute_difference")["value"])
    cramers_mean = as_float(pair_value("categorical_cramers_v", "mean_absolute_difference")["value"])
    pearson_max = pair_value("numerical_pearson", "maximum_absolute_difference")
    spearman_max = pair_value("numerical_spearman", "maximum_absolute_difference")
    cramers_max = pair_value("categorical_cramers_v", "maximum_absolute_difference")
    fraud_assoc_max = pair_value("target_categorical_cramers_v", "largest_association_difference")

    add_row(rows, "Fidelity", "Pairwise", "Pearson Mean Absolute Difference", fmt(pearson_mean),
            "Average absolute difference across numerical Pearson pairs.")
    add_row(rows, "Fidelity", "Pairwise", "Spearman Mean Absolute Difference", fmt(spearman_mean),
            "Average absolute difference across numerical Spearman pairs.")
    add_row(rows, "Fidelity", "Pairwise", "Cramér's V Mean Absolute Difference", fmt(cramers_mean),
            "Average absolute difference across categorical association pairs.")
    add_row(rows, "Fidelity", "Pairwise", "Largest Pearson Pair Difference",
            f"{fmt(as_float(pearson_max['absolute_difference']))} ({pearson_max['pair_or_feature']})",
            "Largest saved numerical Pearson difference.")
    add_row(rows, "Fidelity", "Pairwise", "Largest Spearman Pair Difference",
            f"{fmt(as_float(spearman_max['absolute_difference']))} ({spearman_max['pair_or_feature']})",
            "Largest saved numerical Spearman difference.")
    add_row(rows, "Fidelity", "Pairwise", "Largest Fraud-Feature Association Difference",
            f"{fmt(as_float(fraud_assoc_max['absolute_difference']))} ({fraud_assoc_max['pair_or_feature']} ↔ is_fraud)",
            "Largest saved categorical association difference involving is_fraud.")

    fraud_num = [row for row in conditional_num if row["group"] == "fraud"]
    normal_num = [row for row in conditional_num if row["group"] == "normal"]
    fraud_cat = [row for row in conditional_cat if row["group"] == "fraud"]
    normal_cat = [row for row in conditional_cat if row["group"] == "normal"]
    fraud_num_mean = mean(as_float(row["ks_complement"]) for row in fraud_num)
    normal_num_mean = mean(as_float(row["ks_complement"]) for row in normal_num)
    fraud_num_worst = min(fraud_num, key=lambda row: as_float(row["ks_complement"]))
    normal_cat_worst = max(normal_cat, key=lambda row: as_float(row["js_divergence"]))
    fraud_cat_worst = max(fraud_cat, key=lambda row: as_float(row["js_divergence"]))
    fraud_location = next(row for row in fraud_cat if row["feature"] == "location_mismatch")
    fraud_foreign = next(row for row in fraud_cat if row["feature"] == "foreign_transaction")

    add_row(rows, "Fidelity", "Conditional / Fraud", "Mean Numerical KS Complement", fmt(fraud_num_mean),
            "Average within is_fraud=1; the fraud subgroup contains 108 real and 113 synthetic rows.")
    add_row(rows, "Fidelity", "Conditional / Fraud", "Worst Numerical Feature",
            f"{fraud_num_worst['feature']}: {fmt(as_float(fraud_num_worst['ks_complement']))}",
            "Lowest fraud-subgroup numerical KS Complement.")
    add_row(rows, "Fidelity", "Conditional / Fraud", "Maximum Categorical JSD",
            f"{fraud_cat_worst['feature']}: {fmt(as_float(fraud_cat_worst['js_divergence']))}",
            "Largest fraud-subgroup categorical divergence.")
    add_row(rows, "Fidelity", "Conditional / Fraud", "location_mismatch Proportion Difference",
            fmt(as_float(fraud_location['max_category_proportion_abs_difference'])),
            "Saved fraud-subgroup maximum category proportion difference.")
    add_row(rows, "Fidelity", "Conditional / Fraud", "foreign_transaction Proportion Difference",
            fmt(as_float(fraud_foreign['max_category_proportion_abs_difference'])),
            "Saved fraud-subgroup maximum category proportion difference.")
    add_row(rows, "Fidelity", "Conditional / Normal", "Mean Numerical KS Complement", fmt(normal_num_mean),
            "Average within is_fraud=0; the normal subgroup contains 7,092 real and 7,887 synthetic rows.")
    add_row(rows, "Fidelity", "Conditional / Normal", "Maximum Categorical JSD",
            f"{normal_cat_worst['feature']}: {fmt(as_float(normal_cat_worst['js_divergence']))}",
            "Largest normal-subgroup categorical divergence.")

    default_report = next(row for row in sdmetrics if row["report_mode"] == "default")
    diagnostic_report = next(row for row in sdmetrics if row["report_mode"] == "threshold=0 diagnostic")
    c2st_observed = next(row for row in c2st if row["run_type"] == "observed" and row["metric"] == "roc_auc")
    c2st_permutation = next(row for row in c2st if row["run_type"] == "permutation" and row["metric"] == "roc_auc")

    add_row(rows, "Fidelity", "Global / SDMetrics", "Overall Quality",
            fmt(as_float(default_report["overall_quality_score"])),
            "Primary global report; its default pair-trend component is NaN.")
    add_row(rows, "Fidelity", "Global / SDMetrics", "Column Shapes",
            fmt(as_float(default_report["column_shapes_score"])),
            "Population-level column-shape score.")
    add_row(rows, "Fidelity", "Global / SDMetrics", "Default Column Pair Trends",
            "NaN",
            "No pair met the default threshold, so no pair-trend score was available; it was not replaced with zero.")
    add_row(rows, "Fidelity", "Global / SDMetrics", "Threshold=0 Diagnostic Column Pair Trends",
            fmt(as_float(diagnostic_report["column_pair_trends_score"])),
            "Supplementary diagnostic including all pairs; not the primary report score.")
    add_row(rows, "Fidelity", "Global / C2ST", "ROC-AUC Mean (95% CI)",
            f"{fmt(as_float(c2st_observed['mean']))} [{fmt(as_float(c2st_observed['ci_lower']))}, {fmt(as_float(c2st_observed['ci_upper']))}]",
            "Classifier-based Real/Synthetic distinguishability; permutation ROC-AUC was "
            f"{fmt(as_float(c2st_permutation['mean']))}.")

    fidelity_sources = [
        "results/fidelity/credit_fraud_10k/marginal/",
        "results/fidelity/credit_fraud_10k/pairwise/",
        "results/fidelity/credit_fraud_10k/conditional/",
        "results/fidelity/credit_fraud_10k/sdmetrics/",
        "results/fidelity/credit_fraud_10k/c2st/",
    ]
    return rows, {"sources": fidelity_sources}


def collect_utility() -> tuple[list[dict[str, str]], dict[str, Any]]:
    base = ROOT / "utility" / "credit_fraud_10k" / "tstr"
    comparison = read_csv(base / "trtr_vs_tstr.csv")
    retention = read_csv(base / "utility_retention.csv")
    confusion = read_csv(base / "confusion_matrix.csv")
    rows: list[dict[str, str]] = []

    for metric in ["pr_auc", "roc_auc", "f1", "precision", "recall", "balanced_accuracy", "accuracy"]:
        row = next(item for item in comparison if item["metric"] == metric)
        label = "PR-AUC (main)" if metric == "pr_auc" else metric
        add_row(rows, "Utility", "TRTR → TSTR", label,
                f"{fmt(as_float(row['trtr']))} → {fmt(as_float(row['tstr']))}",
                f"Absolute difference (TSTR - TRTR): {fmt(as_float(row['difference_tstr_minus_trtr']))}.")

    for metric in ["pr_auc", "f1"]:
        row = next(item for item in retention if item["metric"] == metric)
        label = "PR-AUC Retention" if metric == "pr_auc" else "F1 Retention"
        add_row(rows, "Utility", "TRTR → TSTR", label,
                f"{fmt(as_float(row['retention_ratio']))} ({pct(as_float(row['retention_ratio']))})",
                f"TSTR / TRTR; absolute difference magnitude {fmt(as_float(row['absolute_difference_magnitude']))}.")

    trtr_cm = next(row for row in confusion if row["evaluation"] == "TRTR")
    tstr_cm = next(row for row in confusion if row["evaluation"] == "TSTR")
    fn_change = int(tstr_cm["FN"]) - int(trtr_cm["FN"])
    add_row(rows, "Utility", "TRTR → TSTR", "Recall Absolute Drop",
            fmt(as_float(next(item for item in comparison if item["metric"] == "recall")["absolute_difference"])),
            "The saved TSTR recall is lower by this absolute amount; External Real Test has 15 fraud rows.")
    add_row(rows, "Utility", "TRTR → TSTR", "False Negative Change",
            f"{trtr_cm['FN']} → {tstr_cm['FN']} (+{fn_change})",
            "Confusion matrices from the completed threshold=0.5 evaluations.")

    return rows, {"sources": ["results/utility/credit_fraud_10k/tstr/"]}


def collect_privacy() -> tuple[list[dict[str, str]], dict[str, Any]]:
    base = ROOT / "privacy" / "credit_fraud_10k"
    dcr_over = read_csv(base / "dcr_overfitting" / "dcr_overfitting_summary.csv")
    dcr_base = read_csv(base / "dcr_baseline" / "dcr_baseline_summary.csv")
    singling = read_csv(base / "anonymeter_singling_out" / "singling_out_summary.csv")
    linkability = read_csv(base / "anonymeter_linkability" / "linkability_summary.csv")[0]
    inference = read_csv(base / "anonymeter_inference" / "inference_is_fraud_summary.csv")[0]
    rows: list[dict[str, str]] = []

    def metric_value(data: list[dict[str, str]], metric: str, result_type: str) -> float:
        row = next(item for item in data if item["result_type"] == result_type and item["metric"] == metric)
        return as_float(row["value"])

    over_score = metric_value(dcr_over, "score", "official_compute_breakdown_average")
    over_train = metric_value(dcr_over, "closer_to_training", "official_compute_breakdown_average")
    over_holdout = metric_value(dcr_over, "closer_to_holdout", "official_compute_breakdown_average")
    add_row(rows, "Privacy", "DCR Overfitting", "Protection Score", fmt(over_score),
            "Training-vs-holdout proximity indicator; not a formal differential privacy guarantee.")
    add_row(rows, "Privacy", "DCR Overfitting", "Closer to Training / Holdout",
            f"{pct(over_train, 4)} / {pct(over_holdout, 4)}",
            "Synthetic rows classified by the official DCR breakdown.")

    base_score = metric_value(dcr_base, "score", "official_compute_breakdown_average")
    synthetic_median = metric_value(dcr_base, "synthetic_data_median", "official_compute_breakdown_average")
    random_median = metric_value(dcr_base, "random_data_median", "official_compute_breakdown_average")
    add_row(rows, "Privacy", "DCR Baseline", "Protection Score", fmt(base_score),
            "Synthetic-vs-random record-level closeness indicator; not a formal privacy guarantee.")
    add_row(rows, "Privacy", "DCR Baseline", "Synthetic / Random Median DCR",
            f"{fmt(synthetic_median)} / {fmt(random_median)}",
            "Lower synthetic median DCR indicates greater closeness to Real Training than the random baseline in this metric.")

    uni = next(row for row in singling if row["mode"] == "univariate")
    multi = next(row for row in singling if row["mode"] == "multivariate")
    add_row(rows, "Privacy", "Singling-Out", "Univariate Risk",
            f"{fmt(as_float(uni['privacy_risk']))} [{fmt(as_float(uni['risk_ci_lower']))}, {fmt(as_float(uni['risk_ci_upper']))}]",
            "No raw successful main attack was observed; Anonymeter warning limits interpretation.")
    add_row(rows, "Privacy", "Singling-Out", "Multivariate Risk (3 columns)",
            f"{fmt(as_float(multi['privacy_risk']))} [{fmt(as_float(multi['risk_ci_lower']))}, {fmt(as_float(multi['risk_ci_upper']))}]",
            "Feature-combination record distinguishability proxy.")
    add_row(rows, "Privacy", "Singling-Out", "Multivariate Main / Control / Baseline",
            f"{fmt(as_float(multi['main_attack_success_rate']))} / {fmt(as_float(multi['control_attack_success_rate']))} / {fmt(as_float(multi['baseline_attack_success_rate']))}",
            "Main exceeded control and baseline in the completed 3-column attack.")

    add_row(rows, "Privacy", "Linkability", "Risk",
            f"{fmt(as_float(linkability['privacy_risk']))} [{fmt(as_float(linkability['risk_ci_lower']))}, {fmt(as_float(linkability['risk_ci_upper']))}]",
            "Two disjoint feature-subset record-linkage proxy; main/control raw success were both 0/500.")
    add_row(rows, "Privacy", "Linkability", "Main / Control / Baseline",
            f"{fmt(as_float(linkability['main_attack_success_rate']))} / {fmt(as_float(linkability['control_attack_success_rate']))} / {fmt(as_float(linkability['baseline_attack_success_rate']))}",
            "Main and control corrected rates were equal; baseline was slightly higher.")

    add_row(rows, "Privacy", "Inference", "Secret",
            inference["secret"],
            "The secret is the fraud classification target, not a direct personal identifier.")
    add_row(rows, "Privacy", "Inference", "Main / Control / Baseline",
            f"{fmt(as_float(inference['main_attack_success_rate']))} / {fmt(as_float(inference['control_attack_success_rate']))} / {fmt(as_float(inference['baseline_attack_success_rate']))}",
            "Success rates are strongly affected by the approximately 1.5% fraud prevalence; official baseline is not majority-class accuracy.")
    add_row(rows, "Privacy", "Inference", "Risk (95% CI)",
            f"{fmt(as_float(inference['privacy_risk']))} [{fmt(as_float(inference['risk_ci_lower']))}, {fmt(as_float(inference['risk_ci_upper']))}]",
            "Main-control difference was small and the risk interval was very wide; not clear evidence of training-specific leakage.")

    return rows, {"sources": [
        "results/privacy/credit_fraud_10k/dcr_overfitting/",
        "results/privacy/credit_fraud_10k/dcr_baseline/",
        "results/privacy/credit_fraud_10k/anonymeter_singling_out/",
        "results/privacy/credit_fraud_10k/anonymeter_linkability/",
        "results/privacy/credit_fraud_10k/anonymeter_inference/",
    ]}


def write_markdown(path: Path, text: str) -> None:
    path.write_text(text.rstrip() + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    fidelity_rows, fidelity_meta = collect_fidelity()
    utility_rows, utility_meta = collect_utility()
    privacy_rows, privacy_meta = collect_privacy()
    master_rows = fidelity_rows + utility_rows + privacy_rows

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "master_summary.csv", master_rows)
    write_csv(args.output_dir / "fidelity_summary.csv", fidelity_rows)
    write_csv(args.output_dir / "utility_summary.csv", utility_rows)
    write_csv(args.output_dir / "privacy_summary.csv", privacy_rows)

    key_findings = """# credit_fraud_10k 핵심 연구 관찰

이번 문서는 이미 완료된 결과 파일만 집계한 통합 요약이다. 새로운 모델 학습, synthetic generation, attack, 또는 fidelity/utility/privacy 평가를 실행하지 않았다.

1. 전체 population 수준의 marginal 결과는 유사하게 관찰됐다. 평균 numerical KS Complement는 0.989372였고, categorical 5개(`is_fraud` 포함)의 평균 JSD는 0.000190이었다. SDMetrics Column Shapes는 0.991440이었다.

2. 대부분의 pairwise dependency 차이는 작게 관찰됐다. Pearson 평균 absolute difference는 0.011256, Spearman은 0.009347, Cramér's V는 0.009714였다. 가장 큰 fraud-feature association 차이는 `location_mismatch ↔ is_fraud`의 0.031820이었다.

3. Fraud subgroup에서는 conditional 차이가 normal subgroup보다 크게 관찰됐다. Fraud subgroup의 평균 numerical KS Complement는 0.891921, normal subgroup은 0.989753이었다. Fraud subgroup에서 `amount` KS Complement가 0.852507로 가장 낮았고, `transaction_hour` JSD가 0.059987로 가장 컸다. `merchant_category=Food` proportion difference는 0.082678, `location_mismatch`는 0.067191이었다.

4. TSTR utility는 TRTR보다 낮게 관찰됐다. PR-AUC는 0.995833에서 0.781041로 감소했고 retention은 78.431%였다. Recall은 0.733333에서 0.533333으로 감소했으며 FN은 4건에서 7건으로 증가했다. Conditional fidelity 차이와 utility 감소는 함께 관찰됐지만, 전자가 후자의 원인이라고 단정하지 않는다.

5. Privacy 지표는 서로 다른 위험을 보여준다. DCR Overfitting Protection은 0.906200이었지만 DCR Baseline Protection은 0.279296이었다. 3-column Singling-Out risk는 0.225071로 관찰됐고, Linkability risk는 0.000000이었다. Inference에서 main/control 성공률은 각각 0.990234/0.984279로 비슷했으며 risk CI는 [0, 1]로 매우 넓었다.

SDMetrics 기본 Column Pair Trends는 모든 pair가 default threshold를 충족하지 않아 NaN이었다. 따라서 default Overall Quality 0.991440은 사실상 Column Shapes 0.991440만 반영하며, threshold=0의 0.973790은 별도 diagnostic으로만 해석했다.

Fidelity, Utility, Privacy 결과는 하나의 종합 score로 합치지 않았다.
"""
    write_markdown(args.output_dir / "key_findings.md", key_findings)

    limitations = """# credit_fraud_10k 연구 limitation

- `credit_fraud_10k`는 10,000 rows 규모의 개발용 dataset이다. 이번 결과는 한 dataset과 한 TabDiff checkpoint/synthetic release에 대한 결과다.
- External Real Test의 fraud record는 15건뿐이다. 따라서 TSTR의 threshold-dependent F1, Precision, Recall은 소수 positive sample에 민감하다.
- Conditional Fidelity의 fraud subgroup은 Real 108건, Synthetic 113건으로 작다. Fraud subgroup의 차이는 sample-size limitation과 함께 해석해야 한다.
- 현재 데이터에 name, address, card number, person ID 같은 direct identifier가 없다. Singling-Out과 Linkability은 실제 개인 재식별이 아니라 현재 feature space의 record-level proxy다.
- `is_fraud` Inference는 정상 class 약 98.5% / fraud class 약 1.5%의 심한 imbalance 영향을 받는다. Main과 Control 차이는 작았고, privacy risk 95% CI는 [0, 1]로 매우 넓어 명확한 training-specific inference leakage 증거로 해석하지 않는다.
- `is_fraud`는 의료·소득·신원 속성과 같은 직접적인 민감 개인정보가 아니라 fraud classification target이다. Inference 결과는 target-attribute leakage proxy로 제한된다.
- SDMetrics default Column Pair Trends가 NaN이므로 Overall Quality 0.991440은 전체 multivariate fidelity를 완전하게 대표하지 않는다. threshold=0 diagnostic은 보조 결과다.
- DCR, Singling-Out, Linkability, Inference는 서로 다른 privacy risk proxy이며 formal differential privacy guarantee가 아니다. 서로를 하나의 score로 결합하지 않았다.
- 더 큰 dataset, 더 많은 fraud positive sample, 여러 dataset과 여러 synthetic model/checkpoint에서 재현 검증이 필요하다.
"""
    write_markdown(args.output_dir / "limitations.md", limitations)

    metadata = {
        "experiment": "credit_fraud_10k_master_summary",
        "purpose": "Aggregate completed Fidelity, Utility, and Privacy result artifacts only",
        "new_experiment_run": False,
        "raw_datasets_read": False,
        "new_model_training": False,
        "new_synthetic_generation": False,
        "new_attack_or_metric_evaluation": False,
        "derived_operations": [
            "read existing CSV/JSON result files",
            "compute requested descriptive means and differences from saved metrics",
            "write summary tables and markdown interpretation",
        ],
        "source_groups": {
            "fidelity": fidelity_meta["sources"],
            "utility": utility_meta["sources"],
            "privacy": privacy_meta["sources"],
        },
        "output_files": [
            str(args.output_dir / "master_summary.csv"),
            str(args.output_dir / "fidelity_summary.csv"),
            str(args.output_dir / "utility_summary.csv"),
            str(args.output_dir / "privacy_summary.csv"),
            str(args.output_dir / "key_findings.md"),
            str(args.output_dir / "limitations.md"),
            str(args.output_dir / "run_metadata.json"),
        ],
        "score_combination": False,
        "notes": [
            "Default SDMetrics Column Pair Trends NaN is preserved and explained; it is not replaced with zero.",
            "Threshold=0 SDMetrics Column Pair Trends is supplementary diagnostic only.",
            "C2ST permutation result is retained as a sanity-check context, not combined into a score.",
        ],
    }
    (args.output_dir / "run_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print(f"[Saved] {args.output_dir / 'master_summary.csv'}")
    print(f"[Saved] {args.output_dir / 'fidelity_summary.csv'}")
    print(f"[Saved] {args.output_dir / 'utility_summary.csv'}")
    print(f"[Saved] {args.output_dir / 'privacy_summary.csv'}")
    print(f"[Saved] {args.output_dir / 'key_findings.md'}")
    print(f"[Saved] {args.output_dir / 'limitations.md'}")
    print(f"[Saved] {args.output_dir / 'run_metadata.json'}")


if __name__ == "__main__":
    main()
