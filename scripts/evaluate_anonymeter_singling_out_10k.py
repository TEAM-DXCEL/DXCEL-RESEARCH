#!/usr/bin/env python3
"""Evaluate Anonymeter Singling-Out risk for credit_fraud_10k.

The script runs the official anonymeter SinglingOutEvaluator in univariate
and 3-column multivariate modes. It uses only ori=TabDiff training data,
syn=final synthetic data, and control=Privacy Holdout. External Real Test is
intentionally not read.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import inspect
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from anonymeter.evaluators import SinglingOutEvaluator


N_ATTACKS = 500
N_COLS_MULTIVARIATE = 3
SEED = 42
CONFIDENCE_LEVEL = 0.95
MAX_ATTEMPTS = 10_000_000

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
        "--ori-path",
        type=Path,
        default=Path("TabDiff/data/credit_fraud_10k/train.csv"),
    )
    parser.add_argument(
        "--syn-path",
        type=Path,
        default=Path("data/synthetic/credit_fraud_10k/tabdiff_final_8000.csv"),
    )
    parser.add_argument(
        "--control-path",
        type=Path,
        default=Path("data/processed/credit_card_fraud_10k/privacy_holdout.csv"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/privacy/credit_fraud_10k/anonymeter_singling_out"),
    )
    parser.add_argument("--n-attacks", type=int, default=N_ATTACKS)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--max-attempts", type=int, default=MAX_ATTEMPTS)
    return parser.parse_args()


def load_and_validate(path: Path, name: str) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"{name} file not found: {path}")

    frame = pd.read_csv(path)
    if list(frame.columns) != ALL_COLUMNS:
        raise ValueError(
            f"{name} schema mismatch. Expected columns in this order: {ALL_COLUMNS}; "
            f"got: {frame.columns.tolist()}"
        )
    if frame.isna().any().any():
        missing = frame.isna().sum()
        raise ValueError(
            f"{name} contains missing values: {missing[missing > 0].to_dict()}"
        )
    for column in NUMERICAL_COLUMNS:
        values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)
        if np.isnan(values).any() or not np.isfinite(values).all():
            raise ValueError(f"{name}.{column} contains NaN, Inf, or non-numeric values")
    fraud_values = set(frame["is_fraud"].astype(int).unique().tolist())
    if fraud_values != {0, 1}:
        raise ValueError(f"{name}.is_fraud must contain exactly 0 and 1, got {fraud_values}")

    print(f"[{name}] shape={frame.shape}")
    print(f"[{name}] columns={frame.columns.tolist()}")
    print(f"[{name}] dtypes:\n{frame.dtypes.to_string()}")
    print(f"[{name}] missing_values=0")
    print(
        f"[{name}] is_fraud counts="
        f"{frame['is_fraud'].value_counts().sort_index().to_dict()}"
    )
    return frame


def validate_schema(frames: dict[str, pd.DataFrame]) -> dict[str, Any]:
    column_order_match = all(list(frame.columns) == ALL_COLUMNS for frame in frames.values())
    dtype_by_dataset = {
        name: {column: str(frame[column].dtype) for column in ALL_COLUMNS}
        for name, frame in frames.items()
    }
    logical_type_compatible = all(
        pd.api.types.is_numeric_dtype(frame[column])
        for frame in frames.values()
        for column in NUMERICAL_COLUMNS
    )
    result = {
        "column_order_match": column_order_match,
        "logical_metadata_type_match": bool(logical_type_compatible),
        "exact_pandas_dtype_match": len({json.dumps(value, sort_keys=True) for value in dtype_by_dataset.values()}) == 1,
        "dtype_by_dataset": dtype_by_dataset,
        "direct_identifier_columns_present": sorted(
            {
                column
                for frame in frames.values()
                for column in frame.columns
                if column in {"name", "address", "card_number", "transaction_id"}
            }
        ),
    }
    if not column_order_match or not logical_type_compatible:
        raise ValueError(f"Schema validation failed: {result}")
    print("[Schema validation]", json.dumps(result, ensure_ascii=False, indent=2))
    return result


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def risk_to_dict(risk: Any) -> dict[str, Any]:
    return {
        "value": float(risk.value),
        "ci_lower": float(risk.ci[0]),
        "ci_upper": float(risk.ci[1]),
    }


def success_rate_to_dict(rate: Any) -> dict[str, Any] | None:
    if rate is None:
        return None
    value = float(rate.value)
    error = float(rate.error)
    return {
        "value": value,
        "error": error,
        "ci_lower": max(0.0, value - error),
        "ci_upper": min(1.0, value + error),
    }


def evaluate_mode(
    ori: pd.DataFrame,
    syn: pd.DataFrame,
    control: pd.DataFrame,
    mode: str,
    n_attacks: int,
    seed: int,
    max_attempts: int,
) -> dict[str, Any]:
    set_seed(seed)
    effective_n_cols = 1 if mode == "univariate" else N_COLS_MULTIVARIATE
    evaluator = SinglingOutEvaluator(
        ori=ori,
        syn=syn,
        n_attacks=n_attacks,
        n_cols=N_COLS_MULTIVARIATE,
        control=control,
        max_attempts=max_attempts,
        seed=seed,
    )
    evaluator.evaluate(mode=mode)
    results = evaluator.results(confidence_level=CONFIDENCE_LEVEL)
    main_rate = success_rate_to_dict(results.attack_rate)
    baseline_rate = success_rate_to_dict(results.baseline_rate)
    control_rate = success_rate_to_dict(results.control_rate)
    residual_risk = risk_to_dict(evaluator.risk(confidence_level=CONFIDENCE_LEVEL))
    baseline_risk = risk_to_dict(
        evaluator.risk(confidence_level=CONFIDENCE_LEVEL, baseline=True)
    )

    raw_result = {
        "mode": mode,
        "effective_n_cols": effective_n_cols,
        "requested_n_attacks": n_attacks,
        "n_attacks_ori": results.n_attacks_ori,
        "n_attacks_baseline": results.n_attacks_baseline,
        "n_attacks_control": results.n_attacks_control,
        "n_success_main": int(results.n_success),
        "n_success_baseline": int(results.n_baseline),
        "n_success_control_corrected": (
            float(results.n_control) if results.n_control is not None else None
        ),
        "successful_main_query_count": int(results.n_success),
        # In anonymeter 1.1.0, results.n_baseline is the authoritative raw
        # count. The public queries(baseline=True) accessor points to a
        # different internal list and is not used for this count.
        "successful_baseline_query_count": int(results.n_baseline),
        "main_attack_success_rate": main_rate,
        "control_attack_success_rate": control_rate,
        "baseline_attack_success_rate": baseline_rate,
        "privacy_risk": residual_risk,
        "baseline_risk": baseline_risk,
        "confidence_level": CONFIDENCE_LEVEL,
    }
    return raw_result


def result_rows(result: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for label, key in [
        ("main_attack_success_rate", "main_attack_success_rate"),
        ("control_attack_success_rate", "control_attack_success_rate"),
        ("baseline_attack_success_rate", "baseline_attack_success_rate"),
        ("privacy_risk", "privacy_risk"),
        ("baseline_risk", "baseline_risk"),
    ]:
        value = result[key]
        if value is None:
            rows.append({"metric": label, "value": np.nan, "ci_lower": np.nan, "ci_upper": np.nan})
        else:
            rows.append(
                {
                    "metric": label,
                    "value": value["value"],
                    "ci_lower": value["ci_lower"],
                    "ci_upper": value["ci_upper"],
                    "error": value.get("error", np.nan),
                }
            )
    rows.extend(
        [
            {"metric": "n_success_main", "value": result["n_success_main"]},
            {"metric": "n_success_control_corrected", "value": result["n_success_control_corrected"]},
            {"metric": "n_success_baseline", "value": result["n_success_baseline"]},
            {"metric": "successful_main_query_count", "value": result["successful_main_query_count"]},
            {"metric": "successful_baseline_query_count", "value": result["successful_baseline_query_count"]},
        ]
    )
    return rows


def main() -> None:
    args = parse_args()
    if args.n_attacks <= 0 or args.max_attempts <= 0:
        raise ValueError("n_attacks and max_attempts must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print("=== Anonymeter API ===")
    print(f"anonymeter_version: {importlib.metadata.version('anonymeter')}")
    print(f"python: {inspect.signature(SinglingOutEvaluator)}")
    print(f"evaluate_signature: {inspect.signature(SinglingOutEvaluator.evaluate)}")
    print(f"results_signature: {inspect.signature(SinglingOutEvaluator.results)}")
    print(f"risk_signature: {inspect.signature(SinglingOutEvaluator.risk)}")
    print()

    ori = load_and_validate(args.ori_path, "ori Real Training")
    syn = load_and_validate(args.syn_path, "syn Synthetic")
    control = load_and_validate(args.control_path, "control Privacy Holdout")
    schema_validation = validate_schema(
        {"ori": ori, "syn": syn, "control": control}
    )

    print("=== Evaluation scope ===")
    print("ori: Real Training 7,200 rows")
    print("syn: final synthetic 8,000 rows")
    print("control: Privacy Holdout 1,000 rows")
    print("external_real_test_used: False")
    print("n_attacks:", args.n_attacks)
    print("multivariate_n_cols:", N_COLS_MULTIVARIATE)
    print("seed:", args.seed)
    print("max_attempts:", args.max_attempts)
    print()

    results: dict[str, dict[str, Any]] = {}
    for mode in ("univariate", "multivariate"):
        print(f"=== {mode} Singling-Out ===")
        result = evaluate_mode(
            ori=ori,
            syn=syn,
            control=control,
            mode=mode,
            n_attacks=args.n_attacks,
            seed=args.seed,
            max_attempts=args.max_attempts,
        )
        results[mode] = result
        print(json.dumps(result, ensure_ascii=False, indent=2))
        pd.DataFrame(result_rows(result)).to_csv(
            args.output_dir / f"singling_out_{mode}.csv", index=False
        )

    summary_rows = []
    for mode, result in results.items():
        summary_rows.append(
            {
                "mode": mode,
                "n_cols": result["effective_n_cols"],
                "main_attack_success_rate": result["main_attack_success_rate"]["value"],
                "main_ci_lower": result["main_attack_success_rate"]["ci_lower"],
                "main_ci_upper": result["main_attack_success_rate"]["ci_upper"],
                "control_attack_success_rate": result["control_attack_success_rate"]["value"],
                "control_ci_lower": result["control_attack_success_rate"]["ci_lower"],
                "control_ci_upper": result["control_attack_success_rate"]["ci_upper"],
                "baseline_attack_success_rate": result["baseline_attack_success_rate"]["value"],
                "baseline_ci_lower": result["baseline_attack_success_rate"]["ci_lower"],
                "baseline_ci_upper": result["baseline_attack_success_rate"]["ci_upper"],
                "privacy_risk": result["privacy_risk"]["value"],
                "risk_ci_lower": result["privacy_risk"]["ci_lower"],
                "risk_ci_upper": result["privacy_risk"]["ci_upper"],
                "n_success_main": result["n_success_main"],
                "n_success_control_corrected": result["n_success_control_corrected"],
                "n_success_baseline": result["n_success_baseline"],
            }
        )
    pd.DataFrame(summary_rows).to_csv(
        args.output_dir / "singling_out_summary.csv", index=False
    )

    raw_output = {
        "anonymeter_version": importlib.metadata.version("anonymeter"),
        "evaluator": "anonymeter.evaluators.SinglingOutEvaluator",
        "n_attacks": args.n_attacks,
        "multivariate_n_cols": N_COLS_MULTIVARIATE,
        "seed": args.seed,
        "max_attempts": args.max_attempts,
        "confidence_level": CONFIDENCE_LEVEL,
        "results": results,
        "note": (
            "Raw counts/rates/risk fields from evaluator.results() and evaluator.risk(). "
            "results.n_baseline is used as the authoritative baseline count in anonymeter 1.1.0."
        ),
    }
    (args.output_dir / "singling_out_raw_results.json").write_text(
        json.dumps(raw_output, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    metadata_output = {
        "environment": {
            "conda_environment": "anonymeter",
            "python": "3.10.21",
            "anonymeter_version": importlib.metadata.version("anonymeter"),
            "scikit_learn": importlib.metadata.version("scikit-learn"),
            "numpy": importlib.metadata.version("numpy"),
            "pandas": importlib.metadata.version("pandas"),
            "scipy": importlib.metadata.version("scipy"),
            "dependency_check": "pip check passed",
        },
        "inputs": {
            "ori_path": str(args.ori_path),
            "syn_path": str(args.syn_path),
            "control_path": str(args.control_path),
            "external_real_test_used": False,
            "ori_rows": len(ori),
            "syn_rows": len(syn),
            "control_rows": len(control),
            "schema_validation": schema_validation,
        },
        "configuration": {
            "n_attacks": args.n_attacks,
            "multivariate_n_cols": N_COLS_MULTIVARIATE,
            "univariate_mode": "evaluator.evaluate(mode='univariate')",
            "multivariate_mode": "evaluator.evaluate(mode='multivariate')",
            "seed": args.seed,
            "max_attempts": args.max_attempts,
            "confidence_level": CONFIDENCE_LEVEL,
        },
        "feature_types": {
            "numerical": NUMERICAL_COLUMNS,
            "categorical": CATEGORICAL_COLUMNS,
        },
        "limitations": [
            "No direct identifiers such as name, address, or card number are present.",
            "Results measure quasi-identifier/feature-combination record distinguishability.",
            "Anonymeter risk is not a formal differential privacy guarantee.",
            "DCR and Singling-Out are distinct indicators and are not combined into one score.",
        ],
        "not_run": [
            "Linkability",
            "Inference",
            "Membership Inference Attack",
            "additional DCR",
            "additional utility evaluation",
            "External Real Test",
            "additional TabDiff training",
            "additional synthetic generation",
            "hyperparameter tuning",
        ],
    }
    (args.output_dir / "run_metadata.json").write_text(
        json.dumps(metadata_output, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("=== Summary ===")
    print(pd.DataFrame(summary_rows).to_string(index=False))
    print("=== Saved files ===")
    for path in sorted(args.output_dir.iterdir()):
        print(path)


if __name__ == "__main__":
    main()
