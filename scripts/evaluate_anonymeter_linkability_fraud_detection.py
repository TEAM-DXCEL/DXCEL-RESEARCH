#!/usr/bin/env python3
"""Evaluate the fixed Anonymeter Linkability protocol for fraud_detection.

This reuses the official Anonymeter 1.1.0 LinkabilityEvaluator semantics from
the first experiment.  It does not modify Anonymeter source code, input data,
feature groups, or attack parameters.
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
from anonymeter.evaluators import LinkabilityEvaluator


N_ATTACKS = 500
N_NEIGHBORS = 1
SEED = 42
N_JOBS = -2
CONFIDENCE_LEVEL = 0.95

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

ALL_COLUMNS = NUMERICAL_COLUMNS[:7] + CATEGORICAL_COLUMNS

AUXILIARY_GROUP_A = [
    "amt",
    "transaction_hour",
    "transaction_weekday",
    "transaction_month",
    "merchant",
    "category",
]

AUXILIARY_GROUP_B = [
    "age",
    "gender",
    "city",
    "state",
    "job",
    "lat",
    "long",
    "city_pop",
]

EXCLUDED_FROM_AUXILIARY = ["merch_lat", "merch_long", "is_fraud"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ori-path", type=Path, default=Path("TabDiff/data/fraud_detection/train.csv"))
    parser.add_argument(
        "--syn-path", type=Path, default=Path("data/synthetic/fraud_detection/tabdiff_final_1167007.csv")
    )
    parser.add_argument(
        "--control-path", type=Path, default=Path("data/processed/fraud_detection/privacy_holdout.csv")
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/privacy/fraud_detection/anonymeter_linkability"),
    )
    parser.add_argument("--n-attacks", type=int, default=N_ATTACKS)
    parser.add_argument("--n-neighbors", type=int, default=N_NEIGHBORS)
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
            f"{name} schema mismatch. Expected {ALL_COLUMNS}; got {frame.columns.tolist()}"
        )
    if frame.isna().any().any():
        missing = frame.isna().sum()
        raise ValueError(f"{name} contains missing values: {missing[missing > 0].to_dict()}")
    for column in NUMERICAL_COLUMNS:
        values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)
        if np.isnan(values).any() or not np.isfinite(values).all():
            raise ValueError(f"{name}.{column} contains NaN, Inf, or non-numeric values")
    fraud_values = set(frame["is_fraud"].astype(int).unique().tolist())
    if fraud_values != {0, 1}:
        raise ValueError(f"{name}.is_fraud must contain exactly {{0, 1}}, got {fraud_values}")
    print(f"[{name}] shape={frame.shape}", flush=True)
    print(f"[{name}] columns={frame.columns.tolist()}", flush=True)
    print(f"[{name}] dtypes:\n{frame.dtypes.to_string()}", flush=True)
    print(f"[{name}] missing_values=0", flush=True)
    print(f"[{name}] is_fraud counts={frame['is_fraud'].value_counts().sort_index().to_dict()}", flush=True)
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
        "column_order_match": all(list(frame.columns) == ALL_COLUMNS for frame in frames.values()),
        "logical_metadata_type_match": bool(logical_type_compatible),
        "exact_pandas_dtype_match": len({json.dumps(v, sort_keys=True) for v in dtype_by_dataset.values()}) == 1,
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
    if not result["column_order_match"] or not result["logical_metadata_type_match"]:
        raise ValueError(f"Schema validation failed: {result}")
    print("[Schema validation]", json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    return result


def validate_groups() -> dict[str, Any]:
    group_a = set(AUXILIARY_GROUP_A)
    group_b = set(AUXILIARY_GROUP_B)
    expected = set(ALL_COLUMNS) - set(EXCLUDED_FROM_AUXILIARY)
    if group_a & group_b:
        raise ValueError(f"Auxiliary groups overlap: {sorted(group_a & group_b)}")
    if group_a | group_b != expected:
        raise ValueError(
            "Auxiliary groups do not match the fixed protocol: "
            f"missing={sorted(expected - (group_a | group_b))}, "
            f"unexpected={sorted((group_a | group_b) - expected)}"
        )
    result = {
        "group_a": AUXILIARY_GROUP_A,
        "group_b": AUXILIARY_GROUP_B,
        "overlap": sorted(group_a & group_b),
        "excluded": EXCLUDED_FROM_AUXILIARY,
        "is_fraud_used_as_auxiliary": False,
    }
    print("[Auxiliary groups]", json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    return result


def rate_dict(rate: Any) -> dict[str, float] | None:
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
    seed: int,
    n_jobs: int,
) -> dict[str, Any]:
    set_seed(seed)
    evaluator = LinkabilityEvaluator(
        ori=ori,
        syn=syn,
        aux_cols=(AUXILIARY_GROUP_A, AUXILIARY_GROUP_B),
        n_attacks=N_ATTACKS,
        n_neighbors=N_NEIGHBORS,
        control=control,
    )
    evaluator.evaluate(n_jobs=n_jobs)
    results = evaluator.results(confidence_level=CONFIDENCE_LEVEL, n_neighbors=N_NEIGHBORS)
    return {
        "n_attacks_ori": int(results.n_attacks_ori),
        "n_attacks_baseline": int(results.n_attacks_baseline),
        "n_attacks_control": int(results.n_attacks_control),
        "n_success_main": int(results.n_success),
        "n_success_control": int(results.n_control),
        "n_success_baseline": int(results.n_baseline),
        "main_attack_success_rate": rate_dict(results.attack_rate),
        "control_attack_success_rate": rate_dict(results.control_rate),
        "baseline_attack_success_rate": rate_dict(results.baseline_rate),
        "privacy_risk": risk_dict(evaluator.risk(confidence_level=CONFIDENCE_LEVEL, n_neighbors=N_NEIGHBORS)),
        "baseline_risk": risk_dict(
            evaluator.risk(confidence_level=CONFIDENCE_LEVEL, baseline=True, n_neighbors=N_NEIGHBORS)
        ),
    }


def result_rows(result: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for label in [
        "main_attack_success_rate",
        "control_attack_success_rate",
        "baseline_attack_success_rate",
        "privacy_risk",
        "baseline_risk",
    ]:
        item = result[label]
        rows.append(
            {
                "metric": label,
                "value": item["value"],
                "ci_lower": item["ci_lower"],
                "ci_upper": item["ci_upper"],
                "error": item.get("error", np.nan),
            }
        )
    rows.extend(
        [
            {"metric": "n_success_main", "value": result["n_success_main"]},
            {"metric": "n_success_control", "value": result["n_success_control"]},
            {"metric": "n_success_baseline", "value": result["n_success_baseline"]},
        ]
    )
    return rows


def base_metadata(args: argparse.Namespace, started_at: str) -> dict[str, Any]:
    return {
        "experiment": "fraud_detection_anonymeter_linkability",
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
            "polars": package_version("polars"),
            "pyarrow": package_version("pyarrow"),
        },
        "paths": {
            "ori_training": str(args.ori_path),
            "synthetic": str(args.syn_path),
            "control_privacy_holdout": str(args.control_path),
            "external_real_test_used": False,
        },
        "configuration": {
            "n_attacks": N_ATTACKS,
            "n_neighbors": N_NEIGHBORS,
            "seed_requested": args.seed,
            "n_jobs": args.n_jobs,
            "confidence_level": CONFIDENCE_LEVEL,
        },
        "feature_groups": {
            "group_a": AUXILIARY_GROUP_A,
            "group_b": AUXILIARY_GROUP_B,
            "excluded": EXCLUDED_FROM_AUXILIARY,
        },
        "seed_note": {
            "python_and_numpy_global_seed_set": True,
            "LinkabilityEvaluator_public_seed_argument": False,
            "random_baseline_uses_unseeded_default_rng_in_official_source": True,
            "official_source_modified": False,
        },
        "limitations": [
            "Direct identifiers such as name, address, and card number are absent.",
            "Rows are transactions; this is record-level linkage, not person/cardholder re-identification.",
            "Linkability is a privacy-risk proxy, not a formal differential privacy guarantee.",
            "Singling-Out is recorded as N/A because its official control correction failed; it is not rerun here.",
        ],
        "not_run": [
            "Singling-Out rerun",
            "Inference",
            "Membership Inference Attack",
            "additional DCR",
            "External Real Test",
            "fraud-only attack",
            "feature-group optimization",
            "n_neighbors sweep",
            "TabDiff retraining",
            "additional synthetic generation",
        ],
    }


def main() -> None:
    args = parse_args()
    if args.n_attacks != N_ATTACKS or args.n_neighbors != N_NEIGHBORS or args.seed != SEED:
        raise ValueError("This experiment fixes n_attacks=500, n_neighbors=1, and seed=42.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    started_at = datetime.now(timezone.utc).isoformat()
    metadata = base_metadata(args, started_at)

    print("=== Anonymeter Linkability ===", flush=True)
    print(f"anonymeter_version: {package_version('anonymeter')}", flush=True)
    print(f"constructor_signature: {inspect.signature(LinkabilityEvaluator)}", flush=True)
    print(f"evaluate_signature: {inspect.signature(LinkabilityEvaluator.evaluate)}", flush=True)
    print(f"results_signature: {inspect.signature(LinkabilityEvaluator.results)}", flush=True)
    print(f"risk_signature: {inspect.signature(LinkabilityEvaluator.risk)}", flush=True)
    print("Singling-Out is not rerun.", flush=True)

    try:
        frames = {
            "ori_training": load_and_validate(args.ori_path, "ori_training"),
            "synthetic": load_and_validate(args.syn_path, "synthetic"),
            "control_privacy_holdout": load_and_validate(args.control_path, "control_privacy_holdout"),
        }
        metadata["rows"] = {name: int(frame.shape[0]) for name, frame in frames.items()}
        metadata["schema_validation"] = validate_schema(frames)
        metadata["auxiliary_group_validation"] = validate_groups()
        print("[Protocol] n_attacks=500, n_neighbors=1, seed=42, n_jobs=-2", flush=True)
        result = evaluate(
            ori=frames["ori_training"],
            syn=frames["synthetic"],
            control=frames["control_privacy_holdout"],
            seed=args.seed,
            n_jobs=args.n_jobs,
        )
        metadata["status"] = "completed"
        metadata["result"] = result
        pd.DataFrame(result_rows(result)).to_csv(args.output_dir / "linkability_results.csv", index=False)
        pd.DataFrame(
            [
                {
                    "status": "completed",
                    "n_attacks": N_ATTACKS,
                    "n_neighbors": N_NEIGHBORS,
                    "n_success_main": result["n_success_main"],
                    "n_success_control": result["n_success_control"],
                    "n_success_baseline": result["n_success_baseline"],
                    "main_attack": result["main_attack_success_rate"]["value"],
                    "control_attack": result["control_attack_success_rate"]["value"],
                    "baseline_attack": result["baseline_attack_success_rate"]["value"],
                    "privacy_risk": result["privacy_risk"]["value"],
                    "risk_ci_lower": result["privacy_risk"]["ci_lower"],
                    "risk_ci_upper": result["privacy_risk"]["ci_upper"],
                }
            ]
        ).to_csv(args.output_dir / "linkability_summary.csv", index=False)
        raw_payload = {
            "status": "completed",
            "evaluator": "anonymeter.evaluators.LinkabilityEvaluator",
            "result": result,
            "raw_count_definition": "n_success, n_success_control, and n_success_baseline are official EvaluationResults counts; Linkability 1.1.0 does not apply Singling-Out-style control-size correction.",
        }
        (args.output_dir / "linkability_raw_results.json").write_text(
            json.dumps(jsonable(raw_payload), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print("[Linkability result]", json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    except Exception as exc:
        error_payload = {
            "status": "failed",
            "error_type": type(exc).__name__,
            "error_message": str(exc),
            "traceback": traceback.format_exc(),
        }
        metadata["status"] = "failed"
        metadata["error"] = error_payload
        # Failure is recorded explicitly; no metric is replaced with zero.
        pd.DataFrame([error_payload]).to_csv(args.output_dir / "linkability_results.csv", index=False)
        pd.DataFrame(
            [{"status": "failed", "metric_result": "N/A", "error_type": type(exc).__name__, "error_message": str(exc)}]
        ).to_csv(args.output_dir / "linkability_summary.csv", index=False)
        (args.output_dir / "linkability_raw_results.json").write_text(
            json.dumps(jsonable(error_payload), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(traceback.format_exc(), flush=True)
    finally:
        metadata["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        metadata["runtime_seconds"] = time.monotonic() - started
        metadata["peak_rss_gib"] = peak_rss_gib()
        (args.output_dir / "feature_groups.json").write_text(
            json.dumps(jsonable(metadata["feature_groups"]), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        (args.output_dir / "run_metadata.json").write_text(
            json.dumps(jsonable(metadata), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(f"[Runtime] {metadata['runtime_seconds']:.3f}s; peak RSS {metadata['peak_rss_gib']:.3f} GiB", flush=True)


if __name__ == "__main__":
    main()
