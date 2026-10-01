#!/usr/bin/env python3
"""Evaluate Anonymeter Inference risk for ``is_fraud`` in fraud_detection.

This is the final privacy step for the second experiment.  It reuses the
official Anonymeter 1.1.0 ``InferenceEvaluator`` protocol used in the first
experiment: 500 attacks, ``regression=False``, the default KNN predictor, and
the fixed random seed 42.  The external real test is intentionally never
loaded.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import inspect
import json
import random
import resource
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from anonymeter.evaluators import InferenceEvaluator
from anonymeter.evaluators.inference_evaluator import KNNInferencePredictor


N_ATTACKS = 500
SEED = 42
N_JOBS = -2
CONFIDENCE_LEVEL = 0.95
SECRET_COLUMN = "is_fraud"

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
]

ALL_COLUMNS = NUMERICAL_COLUMNS + CATEGORICAL_COLUMNS + [SECRET_COLUMN]
AUXILIARY_COLUMNS = NUMERICAL_COLUMNS + CATEGORICAL_COLUMNS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ori-path",
        type=Path,
        default=Path("TabDiff/data/fraud_detection/train.csv"),
    )
    parser.add_argument(
        "--syn-path",
        type=Path,
        default=Path("data/synthetic/fraud_detection/tabdiff_final_1167007.csv"),
    )
    parser.add_argument(
        "--control-path",
        type=Path,
        default=Path("data/processed/fraud_detection/privacy_holdout.csv"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/privacy/fraud_detection/anonymeter_inference"),
    )
    parser.add_argument("--n-attacks", type=int, default=N_ATTACKS)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--n-jobs", type=int, default=N_JOBS)
    return parser.parse_args()


def package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def jsonable(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [jsonable(v) for v in value]
    return value


def peak_rss_gib() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**2))


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def load_and_validate(path: Path, name: str) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"{name} file not found: {path}")

    frame = pd.read_csv(path)
    if list(frame.columns) != ALL_COLUMNS:
        raise ValueError(
            f"{name} schema mismatch. Expected {ALL_COLUMNS}; "
            f"got {frame.columns.tolist()}"
        )
    if frame.isna().any().any():
        missing = frame.isna().sum()
        raise ValueError(f"{name} contains missing values: {missing[missing > 0].to_dict()}")

    for column in NUMERICAL_COLUMNS:
        values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)
        if np.isnan(values).any() or not np.isfinite(values).all():
            raise ValueError(f"{name}.{column} contains NaN, Inf, or non-numeric values")

    fraud_values = set(frame[SECRET_COLUMN].astype(int).unique().tolist())
    if fraud_values != {0, 1}:
        raise ValueError(
            f"{name}.{SECRET_COLUMN} must contain exactly {{0, 1}}, got {fraud_values}"
        )

    print(f"[{name}] shape={frame.shape}", flush=True)
    print(f"[{name}] columns={frame.columns.tolist()}", flush=True)
    print(f"[{name}] dtypes:\n{frame.dtypes.to_string()}", flush=True)
    print(f"[{name}] missing_values=0", flush=True)
    print(
        f"[{name}] {SECRET_COLUMN} counts="
        f"{frame[SECRET_COLUMN].value_counts().sort_index().to_dict()}",
        flush=True,
    )
    print(
        f"[{name}] {SECRET_COLUMN} proportions="
        f"{frame[SECRET_COLUMN].value_counts(normalize=True).sort_index().to_dict()}",
        flush=True,
    )
    return frame


def validate_schema(frames: dict[str, pd.DataFrame]) -> dict[str, Any]:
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
        "column_order_match": all(
            list(frame.columns) == ALL_COLUMNS for frame in frames.values()
        ),
        "logical_metadata_type_match": bool(logical_type_compatible),
        "exact_pandas_dtype_match": len(
            {json.dumps(value, sort_keys=True) for value in dtype_by_dataset.values()}
        )
        == 1,
        "dtype_by_dataset": dtype_by_dataset,
        "logical_numerical_columns": NUMERICAL_COLUMNS,
        "logical_categorical_columns": CATEGORICAL_COLUMNS,
        "direct_identifier_columns_present": sorted(
            {
                column
                for frame in frames.values()
                for column in frame.columns
                if column in {"name", "address", "card_number", "transaction_id"}
            }
        ),
    }
    if not result["column_order_match"] or not result["logical_metadata_type_match"]:
        raise ValueError(f"Schema validation failed: {result}")
    print("[Schema validation]", json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    return result


def class_imbalance_rows(frames: dict[str, pd.DataFrame]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for name, frame in frames.items():
        counts = frame[SECRET_COLUMN].astype(int).value_counts().to_dict()
        normal_count = int(counts.get(0, 0))
        fraud_count = int(counts.get(1, 0))
        total = len(frame)
        rows.append(
            {
                "dataset": name,
                "rows": total,
                "normal_count": normal_count,
                "fraud_count": fraud_count,
                "normal_prevalence": normal_count / total,
                "fraud_prevalence": fraud_count / total,
                "majority_class": 0 if normal_count >= fraud_count else 1,
                "majority_class_accuracy": max(normal_count, fraud_count) / total,
                "majority_class_diagnostic": "always_is_fraud=0",
            }
        )
    return rows


def rate_dict(rate: Any) -> dict[str, float]:
    value = float(rate.value)
    error = float(rate.error)
    return {
        "value": value,
        "error": error,
        "ci_lower": max(0.0, value - error),
        "ci_upper": min(1.0, value + error),
    }


def risk_dict(risk: Any) -> dict[str, float]:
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

    main_rate = rate_dict(results.attack_rate)
    control_rate = rate_dict(results.control_rate)
    baseline_rate = rate_dict(results.baseline_rate)
    privacy_risk = risk_dict(evaluator.risk(confidence_level=CONFIDENCE_LEVEL))
    baseline_risk = risk_dict(
        evaluator.risk(confidence_level=CONFIDENCE_LEVEL, baseline=True)
    )

    return {
        "status": "completed",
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
        "main_minus_control_corrected_rate": main_rate["value"] - control_rate["value"],
        "main_minus_control_raw_success": int(results.n_success) - int(results.n_control),
    }


def result_rows(result: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for label in [
        "main_attack_success_rate",
        "control_attack_success_rate",
        "baseline_attack_success_rate",
        "privacy_risk",
        "baseline_risk",
    ]:
        item = result.get(label)
        if item is None:
            rows.append({"metric": label, "value": np.nan, "ci_lower": np.nan, "ci_upper": np.nan, "error": np.nan})
        else:
            rows.append(
                {
                    "metric": label,
                    "value": item["value"],
                    "ci_lower": item.get("ci_lower", np.nan),
                    "ci_upper": item.get("ci_upper", np.nan),
                    "error": item.get("error", np.nan),
                }
            )
    rows.extend(
        [
            {"metric": "n_success_main", "value": result.get("n_success_main", np.nan)},
            {"metric": "n_success_control", "value": result.get("n_success_control", np.nan)},
            {"metric": "n_success_baseline", "value": result.get("n_success_baseline", np.nan)},
        ]
    )
    return rows


def baseline_definition() -> dict[str, str]:
    return {
        "implementation": "anonymeter.evaluators.inference_evaluator._run_attack(..., naive=True)",
        "behavior": "syn.sample(n_attacks)[secret]",
        "meaning": "random guesses sampled from the synthetic secret marginal",
        "not_majority_predictor": "The official baseline is not an explicit always-is_fraud=0 majority classifier.",
    }


def main() -> int:
    args = parse_args()
    if args.n_attacks != N_ATTACKS or args.seed != SEED:
        raise ValueError("This experiment fixes n_attacks=500 and seed=42.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    started_at = datetime.now(timezone.utc).isoformat()
    metadata: dict[str, Any] = {
        "experiment": "fraud_detection_anonymeter_inference_is_fraud",
        "status": "running",
        "started_at_utc": started_at,
        "environment": {
            "conda_environment": "anonymeter_compat",
            "python": sys.version,
            "anonymeter": package_version("anonymeter"),
            "numpy": package_version("numpy"),
            "scipy": package_version("scipy"),
            "pandas": package_version("pandas"),
            "scikit_learn": package_version("scikit-learn"),
        },
        "paths": {
            "ori_training": str(args.ori_path),
            "synthetic": str(args.syn_path),
            "control_privacy_holdout": str(args.control_path),
            "external_real_test_used": False,
        },
        "protocol": {
            "evaluator": "anonymeter.evaluators.InferenceEvaluator",
            "secret": SECRET_COLUMN,
            "auxiliary_columns": AUXILIARY_COLUMNS,
            "auxiliary_column_count": len(AUXILIARY_COLUMNS),
            "regression": False,
            "n_attacks": N_ATTACKS,
            "seed_requested": args.seed,
            "n_jobs": args.n_jobs,
            "confidence_level": CONFIDENCE_LEVEL,
            "predictor": "official default KNNInferencePredictor",
        },
        "baseline_definition": baseline_definition(),
        "seed_note": {
            "python_and_numpy_global_seed_set": True,
            "public_inference_evaluator_seed_argument": False,
            "official_source_modified": False,
        },
        "limitations": [
            "is_fraud is a fraud-classification target, not a direct personal, medical, income, or identity secret.",
            "Attack success is sensitive to the severe class imbalance and must be interpreted with main/control/baseline together.",
            "The official Anonymeter baseline is synthetic-secret-marginal random sampling, not the majority-class diagnostic.",
            "No name, address, card number, or person identifier is present; this is a target-attribute inference proxy.",
            "Inference risk is not a formal differential privacy guarantee.",
            "External Real Test was not read or used.",
        ],
        "not_run": [
            "other secret attributes",
            "auxiliary feature sweep",
            "Singling-Out rerun",
            "Linkability rerun",
            "Membership Inference Attack",
            "External Real Test",
            "TabDiff retraining",
            "additional synthetic generation",
            "attack-parameter tuning",
        ],
    }

    print("=== Anonymeter Inference: fraud_detection / is_fraud ===", flush=True)
    print(f"anonymeter_version: {package_version('anonymeter')}", flush=True)
    print(f"InferenceEvaluator signature: {inspect.signature(InferenceEvaluator)}", flush=True)
    print(f"evaluate signature: {inspect.signature(InferenceEvaluator.evaluate)}", flush=True)
    print(f"results signature: {inspect.signature(InferenceEvaluator.results)}", flush=True)
    print(f"risk signature: {inspect.signature(InferenceEvaluator.risk)}", flush=True)
    print(f"KNNInferencePredictor signature: {inspect.signature(KNNInferencePredictor)}", flush=True)
    print(f"official baseline: {json.dumps(baseline_definition(), ensure_ascii=False)}", flush=True)

    frames: dict[str, pd.DataFrame] = {}
    result: dict[str, Any] | None = None
    error_payload: dict[str, str] | None = None
    try:
        frames = {
            "ori_training": load_and_validate(args.ori_path, "ori_training"),
            "synthetic": load_and_validate(args.syn_path, "synthetic"),
            "control_privacy_holdout": load_and_validate(args.control_path, "control_privacy_holdout"),
        }
        metadata["rows"] = {name: int(frame.shape[0]) for name, frame in frames.items()}
        metadata["schema_validation"] = validate_schema(frames)
        imbalance_rows = class_imbalance_rows(frames)
        pd.DataFrame(imbalance_rows).to_csv(
            args.output_dir / "class_imbalance_diagnostic.csv", index=False
        )
        print("[Class imbalance diagnostic]")
        print(pd.DataFrame(imbalance_rows).to_string(index=False), flush=True)

        result = evaluate(
            ori=frames["ori_training"],
            syn=frames["synthetic"],
            control=frames["control_privacy_holdout"],
            n_attacks=args.n_attacks,
            seed=args.seed,
            n_jobs=args.n_jobs,
        )
        print("[Inference result]")
        print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
        pd.DataFrame(result_rows(result)).to_csv(
            args.output_dir / "inference_results.csv", index=False
        )
        status = "completed"
    except Exception as exc:  # preserve failure as N/A; never replace with zero
        status = "failed"
        error_payload = {
            "type": type(exc).__name__,
            "message": str(exc),
            "traceback": traceback.format_exc(),
        }
        print("[Inference failed: result is N/A]", flush=True)
        print(error_payload["traceback"], flush=True)
        pd.DataFrame(
            [
                {
                    "metric": metric,
                    "value": np.nan,
                    "ci_lower": np.nan,
                    "ci_upper": np.nan,
                    "error": np.nan,
                }
                for metric in [
                    "main_attack_success_rate",
                    "control_attack_success_rate",
                    "baseline_attack_success_rate",
                    "privacy_risk",
                    "baseline_risk",
                ]
            ]
        ).to_csv(args.output_dir / "inference_results.csv", index=False)

    raw_payload: dict[str, Any] = {
        "status": status,
        "evaluator": "anonymeter.evaluators.InferenceEvaluator",
        "anonymeter_version": package_version("anonymeter"),
        "api_signatures": {
            "constructor": str(inspect.signature(InferenceEvaluator)),
            "evaluate": str(inspect.signature(InferenceEvaluator.evaluate)),
            "results": str(inspect.signature(InferenceEvaluator.results)),
            "risk": str(inspect.signature(InferenceEvaluator.risk)),
            "default_predictor": str(inspect.signature(KNNInferencePredictor)),
        },
        "baseline_definition": baseline_definition(),
        "main_attack_definition": {
            "implementation": "official default KNNInferencePredictor(data=syn, columns=aux_cols, target_col=secret)",
            "secret": SECRET_COLUMN,
            "auxiliary_columns": AUXILIARY_COLUMNS,
        },
        "raw_count_definition": {
            "main": "results.n_success",
            "control": "results.n_control",
            "baseline": "results.n_baseline",
            "note": "API confidence-corrected rates and raw counts are recorded separately.",
        },
        "result": result,
        "error": error_payload,
    }
    with (args.output_dir / "inference_raw_results.json").open("w", encoding="utf-8") as file:
        json.dump(jsonable(raw_payload), file, ensure_ascii=False, indent=2)

    if result is None:
        summary = {
            "status": status,
            "secret": SECRET_COLUMN,
            "n_attacks": N_ATTACKS,
            "error_type": error_payload["type"] if error_payload else None,
            "error_message": error_payload["message"] if error_payload else None,
            "main_attack_success_rate": np.nan,
            "control_attack_success_rate": np.nan,
            "baseline_attack_success_rate": np.nan,
            "privacy_risk": np.nan,
            "main_minus_control_corrected_rate": np.nan,
            "main_minus_control_raw_success": np.nan,
        }
    else:
        summary = {
            "status": status,
            "secret": SECRET_COLUMN,
            "auxiliary_column_count": len(AUXILIARY_COLUMNS),
            "n_attacks": result["requested_n_attacks"],
            "n_success_main": result["n_success_main"],
            "n_success_control": result["n_success_control"],
            "n_success_baseline": result["n_success_baseline"],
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
            "main_minus_control_corrected_rate": result["main_minus_control_corrected_rate"],
            "main_minus_control_raw_success": result["main_minus_control_raw_success"],
        }
    pd.DataFrame([summary]).to_csv(
        args.output_dir / "inference_summary.csv", index=False
    )

    metadata["status"] = status
    metadata["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    metadata["runtime_seconds"] = time.monotonic() - started
    metadata["peak_rss_gib"] = peak_rss_gib()
    metadata["result"] = result
    metadata["error"] = error_payload
    with (args.output_dir / "run_metadata.json").open("w", encoding="utf-8") as file:
        json.dump(jsonable(metadata), file, ensure_ascii=False, indent=2)

    print(f"[Saved] {args.output_dir / 'inference_results.csv'}", flush=True)
    print(f"[Saved] {args.output_dir / 'inference_summary.csv'}", flush=True)
    print(f"[Saved] {args.output_dir / 'class_imbalance_diagnostic.csv'}", flush=True)
    print(f"[Saved] {args.output_dir / 'inference_raw_results.json'}", flush=True)
    print(f"[Saved] {args.output_dir / 'run_metadata.json'}", flush=True)
    return 0 if status == "completed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
