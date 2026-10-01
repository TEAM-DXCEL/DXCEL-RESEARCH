"""Evaluate a fraud generator with the unchanged EXP-002 metric implementations.

Each metric runs in a fresh process. Fidelity modules expose path constants,
which are redirected in memory; their source and metric definitions stay intact.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
PYTHON = Path("/home/youngseok3/.conda/envs/tabdiff/bin/python")
TABPC_PYTHON = Path("/home/youngseok3/.conda/envs/tabpc/bin/python")
ANON_PYTHON = Path("/home/youngseok3/.conda/envs/anonymeter/bin/python")
MODELS = {
    "tabpc": ROOT / "data/synthetic/fraud_detection/tabpc_main_best_1167007.csv",
    "tabsyn": ROOT / "data/synthetic/fraud_detection/tabsyn_main_1167007.csv",
    "tabdiff_best_ema": ROOT / "data/synthetic/fraud_detection/tabdiff_best_ema_1167007.csv",
    "tabpc_train_only": ROOT / "data/synthetic/fraud_detection/tabpc_train_only_best_1167007.csv",
    "tabsyn_diffusion_selected": ROOT / "data/synthetic/fraud_detection/tabsyn_diffusion_selected_1167007.csv",
}
IMPORT_STAGES = {
    "marginal": "evaluate_marginal_fidelity_fraud_detection",
    "pairwise": "evaluate_pairwise_fidelity_fraud_detection",
    "conditional": "evaluate_conditional_fidelity_fraud_detection",
    "c2st": "evaluate_c2st_fidelity_fraud_detection",
}
STAGES = (
    "marginal", "pairwise", "conditional", "amount_structure", "wnmis", "sdmetrics", "utility",
    "exact_match", "dcr_overfitting", "dcr_baseline", "linkability", "inference", "singling_out", "c2st",
)


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def output(model: str, stage: str) -> Path:
    if stage == "utility":
        return ROOT / "results/utility/fraud_detection" / model / "tstr"
    if stage in ("exact_match", "dcr_overfitting", "dcr_baseline", "linkability", "inference", "singling_out"):
        return ROOT / "results/privacy/fraud_detection" / model / stage
    return ROOT / "results/fidelity/fraud_detection" / model / stage


def expected_synthetic_fraud(model: str) -> int:
    if model == "tabdiff_best_ema":
        metadata = json.loads((ROOT / "results/tabdiff/fraud_detection/best_ema_sampling/run_metadata.json").read_text())
        return int(metadata["validation"]["target_distribution"][-1]["fraud_count"])
    if model == "tabpc_train_only":
        status = json.loads((ROOT / "results/tabpc/fraud_detection/full/train_only_v1/status.json").read_text())
        if status.get("stage") != "generation_complete":
            raise RuntimeError("TabPC train-only generation is incomplete")
        return int(status["integrity"]["target_counts"]["1"])
    if model == "tabsyn_diffusion_selected":
        status = json.loads((ROOT / "results/tabsyn/fraud_detection/diffusion_diagnostic_v1/status.json").read_text())
        if status.get("stage") != "generation_complete":
            raise RuntimeError("TabSyn diffusion diagnostic generation is incomplete")
        return int(status["fraud_rows"])
    status = json.loads((ROOT / "results" / model / "fraud_detection" / ("full/attempt2/status.json" if model == "tabpc" else "full/status.json")).read_text())
    if status.get("stage") != "generation_complete":
        raise RuntimeError(f"{model} generation is incomplete")
    counts = status["integrity"]["target_counts"]
    if sum(int(value) for value in counts.values()) != status["sample_rows"]:
        raise RuntimeError(f"{model} target counts do not total generated rows")
    return int(counts.get("1", 0))


def run_imported(model: str, stage: str) -> None:
    sys.path.insert(0, str(SCRIPTS))
    module = importlib.import_module(IMPORT_STAGES[stage])
    expected_fraud = expected_synthetic_fraud(model)
    if hasattr(module, "EXPECTED_SYNTHETIC_FRAUD"):
        module.EXPECTED_SYNTHETIC_FRAUD = expected_fraud
    if hasattr(module, "EXPECTED_COUNTS"):
        module.EXPECTED_COUNTS["synthetic_fraud"] = expected_fraud
    module.SYNTHETIC_PATH = MODELS[model]
    module.OUTPUT_DIR = output(model, stage)
    module.PLOTS_DIR = module.OUTPUT_DIR / "plots"
    if stage == "conditional":
        module.MARGINAL_DIR = output(model, "marginal")
    module.main()


def cli_command(model: str, stage: str) -> list[str]:
    synthetic = MODELS[model]
    directory = output(model, stage)
    if stage == "sdmetrics":
        return [str(PYTHON), str(SCRIPTS / "evaluate_sdmetrics_quality_fraud_detection.py"),
                "--synthetic-path", str(synthetic), "--output-dir", str(directory),
                "--expected-synthetic-fraud", str(expected_synthetic_fraud(model))]
    if stage == "amount_structure":
        return [str(PYTHON), str(SCRIPTS / "evaluate_amount_fraud_structure.py"),
                "--real-path", "TabDiff/data/fraud_detection/train.csv",
                "--synthetic-path", str(synthetic), "--output-dir", str(directory),
                "--amount-column", "amt", "--bin-quantiles", "0.5,0.75,0.9,0.95",
                "--z-column", "category", "--min-subgroup-n", "50", "--min-cell-n", "100",
                "--n-bootstrap", "1000", "--seed", "42", "--n-jobs", "16"]
    if stage == "wnmis":
        return [str(TABPC_PYTHON), str(SCRIPTS / "evaluate_stronger_fidelity.py"),
                "--real-path", "TabDiff/data/fraud_detection/train.csv",
                "--synthetic-path", str(synthetic), "--output-dir", str(directory),
                "--wnmis-only"]
    if stage == "exact_match":
        return [str(PYTHON), str(SCRIPTS / "evaluate_exact_match_fraud_model.py"),
                "--synthetic-path", str(synthetic), "--output-dir", str(directory)]
    if stage == "utility":
        return [str(PYTHON), str(SCRIPTS / "train_synthetic_tstr_fraud_detection.py"),
                "--synthetic-train-path", str(synthetic), "--output-dir", str(directory),
                "--save-predictions"]
    if stage in ("dcr_overfitting", "dcr_baseline"):
        return [str(PYTHON), str(SCRIPTS / f"evaluate_{stage}_fraud_detection.py"),
                "--synthetic-path", str(synthetic), "--output-dir", str(directory)]
    if stage in ("linkability", "inference", "singling_out"):
        return [str(ANON_PYTHON), str(SCRIPTS / f"evaluate_anonymeter_{stage}_fraud_detection.py"),
                "--syn-path", str(synthetic), "--output-dir", str(directory)]
    return [str(PYTHON), str(Path(__file__)), "--model", model, "--stage", stage]


def run_all(model: str) -> None:
    synthetic = MODELS[model]
    if not synthetic.is_file():
        raise FileNotFoundError(synthetic)
    status_dir = ROOT / "results" / model / "fraud_detection" / "evaluation"
    status_dir.mkdir(parents=True, exist_ok=True)
    status_path = status_dir / "status.json"
    status = {"model": model, "synthetic": str(synthetic), "started_at_utc": now(), "stages": {}}
    if status_path.exists():
        raise FileExistsError(status_path)
    status_path.write_text(json.dumps(status, indent=2) + "\n")
    for stage in STAGES:
        directory = output(model, stage)
        if directory.exists() and any(directory.iterdir()):
            raise FileExistsError(f"Refusing to overwrite existing stage: {directory}")
        directory.mkdir(parents=True, exist_ok=True)
        command = cli_command(model, stage)
        log = ROOT / "logs" / f"{model}_fraud_eval_{stage}.log"
        status["stages"][stage] = {"state": "running", "started_at_utc": now(), "command": command,
                                   "output_dir": str(directory), "log": str(log)}
        status_path.write_text(json.dumps(status, indent=2) + "\n")
        with log.open("w") as handle:
            code = subprocess.run(command, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT,
                                  env=dict(os.environ, PYTHONHASHSEED="42")).returncode
        status["stages"][stage].update(state="complete" if code == 0 else "failed",
                                         exit_code=code, finished_at_utc=now())
        status_path.write_text(json.dumps(status, indent=2) + "\n")
    failed = [stage for stage, item in status["stages"].items() if item["state"] != "complete"]
    status.update(state="complete" if not failed else "partial", failed_stages=failed,
                  finished_at_utc=now())
    status_path.write_text(json.dumps(status, indent=2) + "\n")
    if failed:
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--stage", choices=IMPORT_STAGES)
    args = parser.parse_args()
    if args.stage:
        run_imported(args.model, args.stage)
    else:
        run_all(args.model)


if __name__ == "__main__":
    main()
