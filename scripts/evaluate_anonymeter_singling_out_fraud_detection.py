#!/usr/bin/env python3
"""Evaluate Anonymeter Singling-Out for fraud_detection.

This wrapper reuses the first experiment's Anonymeter 1.1.0 protocol and
result extraction.  It changes only the fraud_detection schema and input
paths.  It runs univariate and fixed n_cols=3 multivariate attacks using
ori=TabDiff Actual Train, syn=final synthetic data, and control=Privacy
Holdout.  External Real Test is not loaded.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import inspect
import json
import resource
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from anonymeter.evaluators import SinglingOutEvaluator

import evaluate_anonymeter_singling_out_10k as protocol


# Reconfigure the first experiment's protocol at runtime.  The imported
# module is not edited and the Anonymeter package/source is not modified.
protocol.NUMERICAL_COLUMNS = [
    "amt",
    "lat",
    "long",
    "city_pop",
    "merch_lat",
    "merch_long",
    "age",
]
protocol.CATEGORICAL_COLUMNS = [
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
protocol.ALL_COLUMNS = protocol.NUMERICAL_COLUMNS + protocol.CATEGORICAL_COLUMNS
protocol.N_ATTACKS = 500
protocol.N_COLS_MULTIVARIATE = 3
protocol.SEED = 42
protocol.CONFIDENCE_LEVEL = 0.95
protocol.MAX_ATTEMPTS = 10_000_000

N_ATTACKS = 500
N_COLS_MULTIVARIATE = 3
SEED = 42
MAX_ATTEMPTS = 10_000_000
CONFIDENCE_LEVEL = 0.95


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
        default=Path("results/privacy/fraud_detection/anonymeter_singling_out"),
    )
    parser.add_argument("--n-attacks", type=int, default=N_ATTACKS)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--max-attempts", type=int, default=MAX_ATTEMPTS)
    return parser.parse_args()


def rss_gib() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**2))


def jsonable(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    return value


def class_summary(frame: pd.DataFrame) -> dict[str, Any]:
    counts = frame["is_fraud"].astype(int).value_counts().sort_index()
    return {
        "rows": int(len(frame)),
        "normal_count": int(counts.get(0, 0)),
        "fraud_count": int(counts.get(1, 0)),
        "fraud_ratio": float(counts.get(1, 0) / len(frame)),
    }


def main() -> None:
    args = parse_args()
    if args.n_attacks <= 0 or args.max_attempts <= 0:
        raise ValueError("n_attacks and max_attempts must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    started_at = datetime.now(timezone.utc)
    started_monotonic = time.monotonic()
    anonymeter_version = importlib.metadata.version("anonymeter")

    print("=== Anonymeter Singling-Out ===", flush=True)
    print(f"anonymeter_version: {anonymeter_version}", flush=True)
    print(f"python: {sys.version}", flush=True)
    print(f"evaluator_signature: {inspect.signature(SinglingOutEvaluator)}", flush=True)
    print(f"evaluate_signature: {inspect.signature(SinglingOutEvaluator.evaluate)}", flush=True)
    print(f"results_signature: {inspect.signature(SinglingOutEvaluator.results)}", flush=True)
    print(f"risk_signature: {inspect.signature(SinglingOutEvaluator.risk)}", flush=True)
    print(flush=True)

    ori = protocol.load_and_validate(args.ori_path, "ori Real Training")
    syn = protocol.load_and_validate(args.syn_path, "syn Synthetic")
    control = protocol.load_and_validate(args.control_path, "control Privacy Holdout")
    schema_validation = protocol.validate_schema(
        {"ori": ori, "syn": syn, "control": control}
    )

    print("=== Scope ===", flush=True)
    print("ori: TabDiff Actual Train", flush=True)
    print("syn: final synthetic", flush=True)
    print("control: Privacy Holdout", flush=True)
    print("external_real_test_used: False", flush=True)
    print(f"n_attacks: {args.n_attacks}", flush=True)
    print(f"multivariate_n_cols: {N_COLS_MULTIVARIATE}", flush=True)
    print(f"seed: {args.seed}", flush=True)
    print(f"max_attempts: {args.max_attempts}", flush=True)
    print(flush=True)

    results: dict[str, dict[str, Any]] = {}
    per_mode_seconds: dict[str, float] = {}
    for mode in ("univariate", "multivariate"):
        print(f"=== {mode} Singling-Out ===", flush=True)
        mode_started = time.monotonic()
        result = protocol.evaluate_mode(
            ori=ori,
            syn=syn,
            control=control,
            mode=mode,
            n_attacks=args.n_attacks,
            seed=args.seed,
            max_attempts=args.max_attempts,
        )
        per_mode_seconds[mode] = time.monotonic() - mode_started
        results[mode] = result
        print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
        pd.DataFrame(protocol.result_rows(result)).to_csv(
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
                "control_attack_success_rate_corrected": result["control_attack_success_rate"]["value"],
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
                "control_raw_count_public_api": False,
            }
        )
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(args.output_dir / "singling_out_summary.csv", index=False)

    raw_output = {
        "anonymeter_version": anonymeter_version,
        "evaluator": "anonymeter.evaluators.SinglingOutEvaluator",
        "n_attacks": args.n_attacks,
        "multivariate_n_cols": N_COLS_MULTIVARIATE,
        "seed": args.seed,
        "max_attempts": args.max_attempts,
        "confidence_level": CONFIDENCE_LEVEL,
        "results": results,
        "raw_count_note": (
            "Main and baseline raw success counts are exposed as results.n_success and "
            "results.n_baseline. In anonymeter 1.1.0, results.n_control is corrected for "
            "different control/original sizes before it is exposed; the public API does "
            "not retain the pre-correction control count."
        ),
    }
    (args.output_dir / "singling_out_raw_results.json").write_text(
        json.dumps(jsonable(raw_output), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    metadata_output = {
        "analysis": "fraud_detection Anonymeter Singling-Out",
        "started_at_utc": started_at.isoformat(),
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_runtime_seconds": time.monotonic() - started_monotonic,
        "per_mode_runtime_seconds": per_mode_seconds,
        "peak_rss_gib_observed": rss_gib(),
        "environment": {
            "conda_environment": "anonymeter",
            "python": sys.version,
            "anonymeter_version": anonymeter_version,
            "numpy": importlib.metadata.version("numpy"),
            "pandas": importlib.metadata.version("pandas"),
            "scikit_learn": importlib.metadata.version("scikit-learn"),
            "scipy": importlib.metadata.version("scipy"),
        },
        "inputs": {
            "ori_path": str(args.ori_path),
            "syn_path": str(args.syn_path),
            "control_path": str(args.control_path),
            "external_real_test_used": False,
            "ori_summary": class_summary(ori),
            "syn_summary": class_summary(syn),
            "control_summary": class_summary(control),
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
            "evaluator_constructor_n_cols": N_COLS_MULTIVARIATE,
        },
        "feature_types": {
            "numerical": protocol.NUMERICAL_COLUMNS,
            "categorical": protocol.CATEGORICAL_COLUMNS,
        },
        "protocol_reuse": {
            "source_script": "scripts/evaluate_anonymeter_singling_out_10k.py",
            "same_anonymeter_environment": True,
            "same_attack_count_and_seed": True,
            "same_n_cols": True,
        },
        "raw_count_note": (
            "Control rate/count is corrected by Anonymeter for control/original size "
            "difference. The pre-correction control raw success count is not exposed by "
            "the public results object in version 1.1.0."
        ),
        "limitations": [
            "Direct identifiers such as name, address, and card number are absent.",
            "Each row is a transaction; this is not a person-level re-identification estimate.",
            "High-cardinality city/job/merchant were not ablated or tuned in this stage.",
            "Anonymeter risk is not a formal differential privacy guarantee.",
            "DCR and Singling-Out are distinct indicators and are not combined.",
        ],
        "not_run": [
            "Linkability",
            "Inference",
            "Membership Inference Attack",
            "additional DCR",
            "fraud-only Singling-Out",
            "n_cols sweep",
            "city/job/merchant ablation",
            "External Real Test",
            "additional synthetic generation",
            "aggregate privacy score",
        ],
    }
    (args.output_dir / "run_metadata.json").write_text(
        json.dumps(jsonable(metadata_output), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print("=== Summary ===", flush=True)
    print(summary.to_string(index=False), flush=True)
    print("=== Saved files ===", flush=True)
    for path in sorted(args.output_dir.iterdir()):
        print(path, flush=True)
    print(f"total_seconds: {metadata_output['total_runtime_seconds']:.3f}", flush=True)
    print(f"peak_rss_gib_observed: {metadata_output['peak_rss_gib_observed']:.3f}", flush=True)


if __name__ == "__main__":
    main()
