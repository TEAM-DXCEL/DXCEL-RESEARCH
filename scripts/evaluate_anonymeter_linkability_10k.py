#!/usr/bin/env python3
"""Evaluate Anonymeter Linkability risk for credit_fraud_10k.

This script runs only the official Anonymeter 1.1.0 LinkabilityEvaluator
using the TabDiff training data as ``ori``, final synthetic data as ``syn``,
and the untouched privacy holdout as ``control``.  External Real Test is not
read.  The two auxiliary groups are fixed by the experiment protocol and
are not tuned from the result.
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
from anonymeter.evaluators import LinkabilityEvaluator


N_ATTACKS = 500
N_NEIGHBORS = 1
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

AUXILIARY_GROUP_A = [
    "amount",
    "transaction_hour",
    "merchant_category",
    "foreign_transaction",
]

AUXILIARY_GROUP_B = [
    "device_trust_score",
    "velocity_last_24h",
    "cardholder_age",
    "location_mismatch",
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
        default=Path("results/privacy/credit_fraud_10k/anonymeter_linkability"),
    )
    parser.add_argument("--n-attacks", type=int, default=N_ATTACKS)
    parser.add_argument("--n-neighbors", type=int, default=N_NEIGHBORS)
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


def validate_auxiliary_groups() -> dict[str, Any]:
    group_a = set(AUXILIARY_GROUP_A)
    group_b = set(AUXILIARY_GROUP_B)
    allowed = set(ALL_COLUMNS) - {"is_fraud"}
    if group_a & group_b:
        raise ValueError("Auxiliary groups overlap")
    if group_a | group_b != allowed:
        raise ValueError(
            "Auxiliary groups must cover all non-target columns exactly once"
        )
    result = {
        "group_a": AUXILIARY_GROUP_A,
        "group_b": AUXILIARY_GROUP_B,
        "overlap": sorted(group_a & group_b),
        "is_fraud_excluded": "is_fraud" not in group_a | group_b,
    }
    print("[Auxiliary groups]", json.dumps(result, ensure_ascii=False, indent=2))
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
    n_neighbors: int,
    seed: int,
    n_jobs: int,
) -> dict[str, Any]:
    set_seed(seed)
    evaluator = LinkabilityEvaluator(
        ori=ori,
        syn=syn,
        aux_cols=(AUXILIARY_GROUP_A, AUXILIARY_GROUP_B),
        n_attacks=n_attacks,
        n_neighbors=n_neighbors,
        control=control,
    )
    evaluator.evaluate(n_jobs=n_jobs)
    results = evaluator.results(
        confidence_level=CONFIDENCE_LEVEL,
        n_neighbors=n_neighbors,
    )
    main_rate = success_rate_to_dict(results.attack_rate)
    control_rate = success_rate_to_dict(results.control_rate)
    baseline_rate = success_rate_to_dict(results.baseline_rate)
    privacy_risk = risk_to_dict(
        evaluator.risk(
            confidence_level=CONFIDENCE_LEVEL,
            n_neighbors=n_neighbors,
        )
    )
    baseline_risk = risk_to_dict(
        evaluator.risk(
            confidence_level=CONFIDENCE_LEVEL,
            baseline=True,
            n_neighbors=n_neighbors,
        )
    )

    result = {
        "requested_n_attacks": n_attacks,
        "n_neighbors": n_neighbors,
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
        "aux_group_a": "amount|transaction_hour|merchant_category|foreign_transaction",
        "aux_group_b": "device_trust_score|velocity_last_24h|cardholder_age|location_mismatch",
        "n_attacks": result["requested_n_attacks"],
        "n_neighbors": result["n_neighbors"],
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
    if args.n_neighbors != N_NEIGHBORS:
        raise ValueError(
            f"n_neighbors is protocol-fixed at the Anonymeter 1.1.0 default "
            f"{N_NEIGHBORS}; got {args.n_neighbors}"
        )

    print("[API] LinkabilityEvaluator signature:")
    print(inspect.signature(LinkabilityEvaluator))
    print("[API] evaluate signature:")
    print(inspect.signature(LinkabilityEvaluator.evaluate))
    print("[API] results signature:")
    print(inspect.signature(LinkabilityEvaluator.results))
    print("[API] risk signature:")
    print(inspect.signature(LinkabilityEvaluator.risk))
    print("[Protocol] n_neighbors=1 is the Anonymeter 1.1.0 constructor default; fixed without tuning.")

    frames = {
        "ori_training": load_and_validate(args.ori_path, "ori_training"),
        "synthetic": load_and_validate(args.syn_path, "synthetic"),
        "control_privacy_holdout": load_and_validate(args.control_path, "control_privacy_holdout"),
    }
    schema = validate_schema(frames)
    aux_groups = validate_auxiliary_groups()

    # The public evaluator API has no seed parameter.  This sets Python and
    # NumPy global RNGs before evaluation, but Anonymeter 1.1.0 internally
    # creates an unseeded np.random.default_rng() for its random baseline.
    # The official source is not modified; this limitation is recorded.
    result = evaluate(
        ori=frames["ori_training"],
        syn=frames["synthetic"],
        control=frames["control_privacy_holdout"],
        n_attacks=args.n_attacks,
        n_neighbors=args.n_neighbors,
        seed=args.seed,
        n_jobs=args.n_jobs,
    )

    print("[Linkability raw result]")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print("[Linkability summary]")
    print(json.dumps(summary_row(result), ensure_ascii=False, indent=2))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([summary_row(result)]).to_csv(
        args.output_dir / "linkability_summary.csv", index=False
    )

    raw_payload = {
        "evaluator": "anonymeter.evaluators.LinkabilityEvaluator",
        "anonymeter_version": package_version("anonymeter"),
        "api_signatures": {
            "constructor": str(inspect.signature(LinkabilityEvaluator)),
            "evaluate": str(inspect.signature(LinkabilityEvaluator.evaluate)),
            "results": str(inspect.signature(LinkabilityEvaluator.results)),
            "risk": str(inspect.signature(LinkabilityEvaluator.risk)),
        },
        "result": result,
        "raw_count_definition": {
            "main": "results.n_success",
            "control": "results.n_control",
            "baseline": "results.n_baseline",
            "note": "Rates are the API EvaluationResults rates; counts are recorded separately.",
        },
    }
    with (args.output_dir / "linkability_raw_results.json").open("w", encoding="utf-8") as file:
        json.dump(raw_payload, file, ensure_ascii=False, indent=2)

    metadata = {
        "experiment": "credit_fraud_10k_anonymeter_linkability",
        "python": sys.version,
        "packages": {
            "anonymeter": package_version("anonymeter"),
            "numpy": package_version("numpy"),
            "pandas": package_version("pandas"),
        },
        "paths": {
            "ori_training": str(args.ori_path),
            "synthetic": str(args.syn_path),
            "control_privacy_holdout": str(args.control_path),
            "external_real_test_used": False,
        },
        "rows": {name: int(frame.shape[0]) for name, frame in frames.items()},
        "schema_validation": schema,
        "feature_types": {
            "numerical": NUMERICAL_COLUMNS,
            "categorical": CATEGORICAL_COLUMNS,
            "is_fraud_used_as_auxiliary": False,
        },
        "auxiliary_groups": aux_groups,
        "configuration": {
            "n_attacks": args.n_attacks,
            "n_neighbors": args.n_neighbors,
            "n_jobs": args.n_jobs,
            "seed_requested": args.seed,
            "confidence_level": CONFIDENCE_LEVEL,
        },
        "seed_note": {
            "global_python_and_numpy_seed_set": True,
            "public_evaluator_seed_argument": False,
            "random_baseline_uses_unseeded_default_rng": True,
            "official_source_modified": False,
        },
        "limitations": [
            "No name, address, card number, or person identifier is present.",
            "This is record-level linkage in the current feature space, not direct person-level linkage.",
            "Linkability is a privacy-risk proxy, not a formal differential privacy guarantee.",
            "External Real Test was not read or used.",
        ],
        "not_run": [
            "Inference",
            "Membership Inference Attack",
            "additional DCR",
            "additional Singling-Out",
            "utility re-evaluation",
            "TabDiff retraining",
            "additional synthetic generation",
            "auxiliary-column tuning",
            "n_neighbors tuning",
        ],
    }
    with (args.output_dir / "run_metadata.json").open("w", encoding="utf-8") as file:
        json.dump(metadata, file, ensure_ascii=False, indent=2)

    print(f"[Saved] {args.output_dir / 'linkability_summary.csv'}")
    print(f"[Saved] {args.output_dir / 'linkability_raw_results.json'}")
    print(f"[Saved] {args.output_dir / 'run_metadata.json'}")


if __name__ == "__main__":
    main()
