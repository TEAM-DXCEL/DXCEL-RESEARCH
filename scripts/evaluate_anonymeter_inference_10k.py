#!/usr/bin/env python3
"""Evaluate Anonymeter Inference risk for the binary secret ``is_fraud``.

Only the official Anonymeter InferenceEvaluator is used.  The TabDiff
training data is ``ori``, the final synthetic data is ``syn``, and the
untouched privacy holdout is ``control``.  External Real Test is not read.
The eight auxiliary columns and the secret are fixed by the experiment
protocol; no result-driven feature tuning is performed.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import inspect
import json
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from anonymeter.evaluators import InferenceEvaluator
from anonymeter.evaluators.inference_evaluator import KNNInferencePredictor


SECRET_COLUMN = "is_fraud"
N_ATTACKS = 500
SEED = 42
CONFIDENCE_LEVEL = 0.95
N_JOBS = -2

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

AUXILIARY_COLUMNS = [
    "amount",
    "transaction_hour",
    "merchant_category",
    "foreign_transaction",
    "location_mismatch",
    "device_trust_score",
    "velocity_last_24h",
    "cardholder_age",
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
        default=Path("results/privacy/credit_fraud_10k/anonymeter_inference"),
    )
    parser.add_argument("--n-attacks", type=int, default=N_ATTACKS)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--n-jobs", type=int, default=N_JOBS)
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

    secret_values = set(frame[SECRET_COLUMN].astype(int).unique().tolist())
    if secret_values != {0, 1}:
        raise ValueError(
            f"{name}.{SECRET_COLUMN} must contain exactly 0 and 1, got {secret_values}"
        )

    print(f"[{name}] shape={frame.shape}")
    print(f"[{name}] columns={frame.columns.tolist()}")
    print(f"[{name}] dtypes:\n{frame.dtypes.to_string()}")
    print(f"[{name}] missing_values=0")
    print(
        f"[{name}] {SECRET_COLUMN} counts="
        f"{frame[SECRET_COLUMN].value_counts().sort_index().to_dict()}"
    )
    print(
        f"[{name}] {SECRET_COLUMN} proportions="
        f"{frame[SECRET_COLUMN].value_counts(normalize=True).sort_index().to_dict()}"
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
    direct_identifier_columns = sorted(
        {
            column
            for frame in frames.values()
            for column in frame.columns
            if column in {"name", "address", "card_number", "transaction_id"}
        }
    )
    result = {
        "column_order_match": column_order_match,
        "logical_metadata_type_match": bool(logical_type_compatible),
        "exact_pandas_dtype_match": len(
            {json.dumps(value, sort_keys=True) for value in dtype_by_dataset.values()}
        )
        == 1,
        "dtype_by_dataset": dtype_by_dataset,
        "direct_identifier_columns_present": direct_identifier_columns,
    }
    if not column_order_match or not logical_type_compatible:
        raise ValueError(f"Schema validation failed: {result}")
    print("[Schema validation]", json.dumps(result, ensure_ascii=False, indent=2))
    return result


def validate_protocol() -> dict[str, Any]:
    if SECRET_COLUMN in AUXILIARY_COLUMNS:
        raise ValueError("The secret column must not be in auxiliary columns")
    if set(AUXILIARY_COLUMNS) != set(ALL_COLUMNS) - {SECRET_COLUMN}:
        raise ValueError("Auxiliary columns must contain every non-secret column exactly once")
    result = {
        "secret": SECRET_COLUMN,
        "auxiliary_columns": AUXILIARY_COLUMNS,
        "secret_excluded_from_auxiliary": SECRET_COLUMN not in AUXILIARY_COLUMNS,
        "regression": False,
    }
    print("[Protocol]", json.dumps(result, ensure_ascii=False, indent=2))
    return result


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def success_rate_to_dict(rate: Any) -> dict[str, float] | None:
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


def risk_to_dict(risk: Any) -> dict[str, float]:
    return {
        "value": float(risk.value),
        "ci_lower": float(risk.ci[0]),
        "ci_upper": float(risk.ci[1]),
    }


def evaluate(
    ori: pd.DataFrame,
    syn: pd.DataFrame,
    control: pd.DataFrame,
    n_attacks: int,
    seed: int,
    n_jobs: int,
) -> dict[str, Any]:
    set_seed(seed)
    evaluator = InferenceEvaluator(
        ori=ori,
        syn=syn,
        aux_cols=AUXILIARY_COLUMNS,
        secret=SECRET_COLUMN,
        regression=False,
        n_attacks=n_attacks,
        control=control,
    )
    evaluator.evaluate(n_jobs=n_jobs)
    results = evaluator.results(confidence_level=CONFIDENCE_LEVEL)
    main_rate = success_rate_to_dict(results.attack_rate)
    control_rate = success_rate_to_dict(results.control_rate)
    baseline_rate = success_rate_to_dict(results.baseline_rate)
    privacy_risk = risk_to_dict(evaluator.risk(confidence_level=CONFIDENCE_LEVEL))
    baseline_risk = risk_to_dict(
        evaluator.risk(confidence_level=CONFIDENCE_LEVEL, baseline=True)
    )

    result = {
        "secret": SECRET_COLUMN,
        "regression": False,
        "requested_n_attacks": n_attacks,
        "n_jobs": n_jobs,
        "seed": seed,
        "confidence_level": CONFIDENCE_LEVEL,
        "n_attacks_ori": int(results.n_attacks_ori),
        "n_attacks_baseline": int(results.n_attacks_baseline),
        "n_attacks_control": int(results.n_attacks_control),
        "n_success_main": int(results.n_success),
        "n_success_baseline": int(results.n_baseline),
        "n_success_control": int(results.n_control),
        "main_attack_success_rate": main_rate,
        "control_attack_success_rate": control_rate,
        "baseline_attack_success_rate": baseline_rate,
        "privacy_risk": privacy_risk,
        "baseline_risk": baseline_risk,
    }
    return result


def summary_row(result: dict[str, Any]) -> dict[str, Any]:
    def value(metric: str) -> float | None:
        item = result[metric]
        return None if item is None else item["value"]

    def ci(metric: str, bound: str) -> float | None:
        item = result[metric]
        return None if item is None else item[bound]

    return {
        "secret": result["secret"],
        "auxiliary_columns": "|".join(AUXILIARY_COLUMNS),
        "n_attacks": result["requested_n_attacks"],
        "n_success_main": result["n_success_main"],
        "n_success_control": result["n_success_control"],
        "n_success_baseline": result["n_success_baseline"],
        "main_attack_success_rate": value("main_attack_success_rate"),
        "main_ci_lower": ci("main_attack_success_rate", "ci_lower"),
        "main_ci_upper": ci("main_attack_success_rate", "ci_upper"),
        "control_attack_success_rate": value("control_attack_success_rate"),
        "control_ci_lower": ci("control_attack_success_rate", "ci_lower"),
        "control_ci_upper": ci("control_attack_success_rate", "ci_upper"),
        "baseline_attack_success_rate": value("baseline_attack_success_rate"),
        "baseline_ci_lower": ci("baseline_attack_success_rate", "ci_lower"),
        "baseline_ci_upper": ci("baseline_attack_success_rate", "ci_upper"),
        "privacy_risk": value("privacy_risk"),
        "risk_ci_lower": ci("privacy_risk", "ci_lower"),
        "risk_ci_upper": ci("privacy_risk", "ci_upper"),
    }


def package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def main() -> None:
    args = parse_args()
    if args.n_attacks != N_ATTACKS:
        raise ValueError(f"n_attacks is protocol-fixed at {N_ATTACKS}; got {args.n_attacks}")

    print("[API] InferenceEvaluator signature:")
    print(inspect.signature(InferenceEvaluator))
    print("[API] evaluate signature:")
    print(inspect.signature(InferenceEvaluator.evaluate))
    print("[API] results signature:")
    print(inspect.signature(InferenceEvaluator.results))
    print("[API] risk signature:")
    print(inspect.signature(InferenceEvaluator.risk))
    print("[API] default predictor signature:")
    print(inspect.signature(KNNInferencePredictor))
    print(
        "[Protocol] regression=False is explicit because is_fraud is a binary categorical secret."
    )

    frames = {
        "ori_training": load_and_validate(args.ori_path, "ori_training"),
        "synthetic": load_and_validate(args.syn_path, "synthetic"),
        "control_privacy_holdout": load_and_validate(args.control_path, "control_privacy_holdout"),
    }
    schema = validate_schema(frames)
    protocol = validate_protocol()

    result = evaluate(
        ori=frames["ori_training"],
        syn=frames["synthetic"],
        control=frames["control_privacy_holdout"],
        n_attacks=args.n_attacks,
        seed=args.seed,
        n_jobs=args.n_jobs,
    )

    print("[Inference raw result]")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print("[Inference summary]")
    print(json.dumps(summary_row(result), ensure_ascii=False, indent=2))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([summary_row(result)]).to_csv(
        args.output_dir / "inference_is_fraud_summary.csv", index=False
    )

    raw_payload = {
        "evaluator": "anonymeter.evaluators.InferenceEvaluator",
        "anonymeter_version": package_version("anonymeter"),
        "api_signatures": {
            "constructor": str(inspect.signature(InferenceEvaluator)),
            "evaluate": str(inspect.signature(InferenceEvaluator.evaluate)),
            "results": str(inspect.signature(InferenceEvaluator.results)),
            "risk": str(inspect.signature(InferenceEvaluator.risk)),
            "default_predictor": str(inspect.signature(KNNInferencePredictor)),
        },
        "result": result,
        "baseline_definition": {
            "implementation": "InferenceEvaluator._run_attack(..., naive=True)",
            "behavior": "syn.sample(n_attacks)[secret]",
            "interpretation": "random guesses sampled from the synthetic secret marginal; not an explicit majority-class predictor",
        },
        "main_attack_definition": {
            "implementation": "KNNInferencePredictor(data=syn, columns=aux_cols, target_col=secret)",
            "behavior": "one nearest synthetic record in the mixed-type auxiliary feature space, then return its secret",
        },
        "raw_count_definition": {
            "main": "results.n_success",
            "control": "results.n_control",
            "baseline": "results.n_baseline",
            "note": "API rates and raw counts are recorded separately because confidence-corrected rates need not equal raw_count / n_attacks.",
        },
    }
    with (args.output_dir / "inference_raw_results.json").open("w", encoding="utf-8") as file:
        json.dump(raw_payload, file, ensure_ascii=False, indent=2)

    metadata = {
        "experiment": "credit_fraud_10k_anonymeter_inference_is_fraud",
        "python": sys.version,
        "packages": {
            "anonymeter": package_version("anonymeter"),
            "numpy": package_version("numpy"),
            "pandas": package_version("pandas"),
            "scikit_learn": package_version("scikit-learn"),
            "scipy": package_version("scipy"),
        },
        "paths": {
            "ori_training": str(args.ori_path),
            "synthetic": str(args.syn_path),
            "control_privacy_holdout": str(args.control_path),
            "external_real_test_used": False,
        },
        "rows": {name: int(frame.shape[0]) for name, frame in frames.items()},
        "schema_validation": schema,
        "protocol": protocol,
        "configuration": {
            "n_attacks": args.n_attacks,
            "n_jobs": args.n_jobs,
            "seed_requested": args.seed,
            "confidence_level": CONFIDENCE_LEVEL,
            "regression": False,
        },
        "seed_note": {
            "global_python_and_numpy_seed_set": True,
            "public_inference_evaluator_seed_argument": False,
            "official_source_modified": False,
        },
        "limitations": [
            "is_fraud is a fraud-classification target, not a direct personal identity, medical, income, or demographic secret.",
            "Success rate is sensitive to the approximately 1.5% minority prevalence and should be interpreted with main/control/baseline together.",
            "No name, address, card number, or person identifier is present.",
            "Inference is a target-attribute leakage proxy, not a formal privacy guarantee.",
            "External Real Test was not read or used.",
        ],
        "not_run": [
            "other secret columns",
            "Membership Inference Attack",
            "additional Singling-Out",
            "additional Linkability",
            "utility re-evaluation",
            "TabDiff retraining",
            "additional synthetic generation",
            "auxiliary-column tuning",
            "attack-parameter tuning",
        ],
    }
    with (args.output_dir / "run_metadata.json").open("w", encoding="utf-8") as file:
        json.dump(metadata, file, ensure_ascii=False, indent=2)

    print(f"[Saved] {args.output_dir / 'inference_is_fraud_summary.csv'}")
    print(f"[Saved] {args.output_dir / 'inference_raw_results.json'}")
    print(f"[Saved] {args.output_dir / 'run_metadata.json'}")


if __name__ == "__main__":
    main()
