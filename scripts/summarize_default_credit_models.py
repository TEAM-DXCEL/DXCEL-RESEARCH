"""Compare completed Default generators under the shared evaluation protocol."""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = RESULTS / "summary/default_credit"
PROJECT_REPORT = ROOT / "김영석/DEFAULT_CREDIT_MODEL_COMPARISON.md"
MODELS = ("tabpc_main", "tabsyn_main", "tabdiff_main")


def read(model: str, section: str) -> dict:
    return json.loads((RESULTS / section / "default_credit" / model / "summary.json").read_text())


def save_new_or_identical(path: Path, content: str) -> None:
    if path.exists():
        if path.read_text() != content:
            raise FileExistsError(f"Refusing to overwrite non-identical report: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)


def main() -> None:
    bundles = {name: {section: read(name, section) for section in ("fidelity", "utility", "privacy")}
               for name in MODELS}
    reference = bundles[MODELS[0]]
    for name, bundle in bundles.items():
        fidelity, utility, privacy = (bundle[k] for k in ("fidelity", "utility", "privacy"))
        if fidelity["real_sha256"] != reference["fidelity"]["real_sha256"]:
            raise ValueError(f"Real Train differs for {name}")
        if utility["sha256"]["real_test"] != reference["utility"]["sha256"]["real_test"]:
            raise ValueError(f"External Test differs for {name}")
        if utility["settings"] != reference["utility"]["settings"] or utility["threshold"] != 0.5:
            raise ValueError(f"Downstream classifier setting differs for {name}")
        if utility["preprocessing"] != reference["utility"]["preprocessing"]:
            raise ValueError(f"Downstream preprocessing differs for {name}")
        if fidelity["synthetic_rows"] != 24300 or utility["tstr"]["train_rows"] != 24300:
            raise ValueError(f"Synthetic train size differs for {name}")
        if privacy["control_rows_after_exclusion"] != reference["privacy"]["control_rows_after_exclusion"]:
            raise ValueError(f"Privacy control differs for {name}")
        if privacy["control_reuse_disclosure"] != reference["privacy"]["control_reuse_disclosure"]:
            raise ValueError(f"Privacy-control disclosure differs for {name}")
    rows = []
    for name, bundle in bundles.items():
        f, u, p = (bundle[k] for k in ("fidelity", "utility", "privacy"))
        rows.append({
            "model": name,
            "real_rows": f["real_rows"],
            "synthetic_rows": f["synthetic_rows"],
            "synthetic_target_positive_rate": f["marginal"]["target_synthetic_proportion"],
            "numerical_ks_complement_mean": f["marginal"]["ks_complement_mean"],
            "categorical_jsd_mean": f["marginal"]["categorical_jsd_mean"],
            "wnmis": f["wnmis"]["wnmis"],
            "pearson_mean_absolute_difference": f["dependency"]["pearson_mean_absolute_difference"],
            "spearman_mean_absolute_difference": f["dependency"]["spearman_mean_absolute_difference"],
            "cramers_v_mean_absolute_difference": f["dependency"]["cramers_v_mean_absolute_difference"],
            "sdmetrics_overall": f["sdmetrics"]["overall"],
            "c2st_auc_with_target": f["c2st_with_target"]["mean_auc"],
            "c2st_auc_without_target": f["c2st_without_target"]["mean_auc"],
            "trtr_pr_auc": u["trtr"]["pr_auc"],
            "tstr_pr_auc": u["tstr"]["pr_auc"],
            "pr_auc_retention_percent": 100 * u["tstr"]["pr_auc"] / u["trtr"]["pr_auc"],
            "tstr_roc_auc": u["tstr"]["roc_auc"],
            "tstr_f1": u["tstr"]["f1"],
            "tstr_precision": u["tstr"]["precision"],
            "tstr_recall": u["tstr"]["recall"],
            "exact_real_train_match_rows": p["exact_match"]["synthetic_rows_exactly_matching_real_train"],
            "synthetic_duplicate_excess_rows": p["exact_match"]["synthetic_duplicate_excess_rows"],
            "dcr_overfitting_score": p["dcr"]["score"],
            "dcr_closer_to_training_percent": 100 * p["dcr"]["closer_to_training"],
            "mia_roc_auc": p["mia"]["roc_auc"],
            "mia_ci_low": p["mia"]["bootstrap_95pct_ci"][0],
            "mia_ci_high": p["mia"]["bootstrap_95pct_ci"][1],
        })
    OUT.mkdir(parents=True, exist_ok=True)
    csv_path = OUT / "model_comparison.csv"
    if csv_path.exists():
        raise FileExistsError(f"Refusing to overwrite: {csv_path}")
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    by_name = {row["model"]: row for row in rows}
    labels = {"tabpc_main": "TabPC", "tabsyn_main": "TabSyn", "tabdiff_main": "TabDiff"}
    metrics = [
        ("Numerical KS Complement ↑", "numerical_ks_complement_mean", ".4f"),
        ("Categorical JSD ↓", "categorical_jsd_mean", ".6f"),
        ("wNMIS ↑", "wnmis", ".4f"),
        ("Pearson mean absolute difference ↓", "pearson_mean_absolute_difference", ".4f"),
        ("SDMetrics Overall ↑", "sdmetrics_overall", ".4f"),
        ("C2ST AUC (target 포함) → 0.5", "c2st_auc_with_target", ".4f"),
        ("C2ST AUC (target 제외) → 0.5", "c2st_auc_without_target", ".4f"),
        ("TRTR PR-AUC", "trtr_pr_auc", ".4f"),
        ("TSTR PR-AUC ↑", "tstr_pr_auc", ".4f"),
        ("PR-AUC retention ↑", "pr_auc_retention_percent", ".2f"),
        ("TSTR recall ↑", "tstr_recall", ".4f"),
        ("Exact Real Train match ↓", "exact_real_train_match_rows", "d"),
        ("Synthetic duplicate excess ↓", "synthetic_duplicate_excess_rows", "d"),
        ("DCR Overfitting Protection ↑", "dcr_overfitting_score", ".4f"),
        ("DCR closer to Train % ↓", "dcr_closer_to_training_percent", ".2f"),
        ("MIA ROC-AUC → 0.5", "mia_roc_auc", ".4f"),
    ]
    lines = [
        "# Default of Credit Card Clients — 모델 비교",
        "",
        "고정 Real Train 24,300 / Validation 2,700 / External Real Test 3,000; 각 synthetic 24,300행.",
        "TabTreeFormer는 재현성 감사 C 판정으로 보류되어 결과를 추정하지 않는다.",
        "",
        "| 지표 | TabPC | TabSyn | TabDiff |",
        "|---|---:|---:|---:|",
    ]
    for title, key, fmt in metrics:
        values = []
        for model in MODELS:
            value = by_name[model][key]
            values.append(format(value, fmt) + ("%" if key in {"pr_auc_retention_percent", "dcr_closer_to_training_percent"} else ""))
        lines.append("| " + title + " | " + " | ".join(values) + " |")
    lines.extend(["", "MIA 95% CI: " + "; ".join(
        f"{labels[m]} {by_name[m]['mia_ci_low']:.4f}–{by_name[m]['mia_ci_high']:.4f}" for m in MODELS),
        "",
        "- Utility는 동일한 XGBoost 설정·전처리·threshold=0.5로 비교한다. Test는 최종 평가에만 사용했다.",
        "- C2ST가 0.5에 가까워도 모든 조건부분포가 같다는 뜻은 아니다.",
        "- Privacy의 비회원 대조군은 전용 Holdout이 아니라 이미 Utility에 사용한 External Test 3,000행에서 노출 값과 정확히 같은 6행을 제외한 2,994행이다. DCR/MIA는 formal privacy guarantee가 아니다.",
        "- TabSyn VAE는 고정 Validation을 checkpoint 선택에 사용했다. TabDiff optimizer는 Train만 사용했으며 고정 Validation은 공식 내부 진단용이었다.",
        "- TabDiff 공식 `mode=test`는 best EMA의 24,300행을 저장한 뒤 별도 MLE 진단에서 XGBoost `gpu_hist` 호환성 오류로 종료했다. 저장 CSV를 SHA-256 대조·무결성 검증 후 공통 평가에 사용했고 source·checkpoint·sample은 수정/재생성하지 않았다.",
        "",
        "Source summaries: `results/{fidelity,utility,privacy}/default_credit/{tabpc_main,tabsyn_main,tabdiff_main}/summary.json`.",
        "",
    ])
    report = "\n".join(lines)
    save_new_or_identical(OUT / "model_comparison.md", report)
    save_new_or_identical(PROJECT_REPORT, report)
    (OUT / "run_metadata.json").write_text(json.dumps({
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "models": list(MODELS),
        "tabtreeformer": "withheld; no synthetic result",
        "real_train_sha256": reference["fidelity"]["real_sha256"],
        "external_test_sha256": reference["utility"]["sha256"]["real_test"],
        "control_rows": reference["privacy"]["control_rows_after_exclusion"],
        "source_modified": False,
    }, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"csv": str(csv_path), "report": str(PROJECT_REPORT),
                      "models": list(MODELS)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
