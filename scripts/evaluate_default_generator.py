"""Run the unchanged TabPC evaluation functions for another Default generator."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def module(filename: str):
    path = ROOT / "scripts" / filename
    spec = importlib.util.spec_from_file_location(path.stem, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def evaluate_synthetic(syn: Path, fidelity_out: Path, utility_out: Path, privacy_out: Path) -> Path:
    """Run the unchanged exact-match, fidelity, utility and privacy evaluations on one
    24,300-row synthetic CSV; returns the privacy summary path."""
    exact = module("evaluate_tabpc_default_privacy_exact.py")
    exact.SYNTHETIC = syn
    exact.OUT = privacy_out
    exact.main()

    fidelity = module("evaluate_tabpc_default_fidelity.py")
    fidelity.SYNTHETIC_PATH = syn
    fidelity.OUT = fidelity_out
    fidelity.main()

    utility = module("evaluate_tabpc_default_utility.py")
    utility.SYNTHETIC_TRAIN = syn
    utility.OUT = utility_out
    utility.main()

    privacy = module("evaluate_tabpc_default_privacy.py")
    privacy.SYNTHETIC = syn
    privacy.OUT = privacy_out
    privacy.EXACT = privacy_out / "exact_match_summary.json"
    privacy.main()
    return privacy_out / "summary.json"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=["tabsyn", "tabdiff"])
    args = parser.parse_args()
    model = args.model
    syn = ROOT / "data/synthetic/default_credit" / f"{model}_main_24300.csv"
    if not syn.is_file():
        raise FileNotFoundError(syn)
    fidelity_out = ROOT / "results/fidelity/default_credit" / f"{model}_main"
    utility_out = ROOT / "results/utility/default_credit" / f"{model}_main"
    summary_path = evaluate_synthetic(syn, fidelity_out, utility_out,
                                      ROOT / "results/privacy/default_credit" / f"{model}_main")
    summary = json.loads(summary_path.read_text())
    if model == "tabsyn":
        summary["generator_exposure_caveat"] = (
            "Official TabSyn fits transforms on Train 24300 only; its VAE uses the fixed "
            "Validation 2700 for scheduling/checkpoint selection. Diffusion uses Train latents only."
        )
    else:
        summary["generator_exposure_caveat"] = (
            "Official TabDiff optimizer uses Train 24300; fixed Validation 2700 is its "
            "internal test for diagnostics, not External Real Test. Best EMA selection uses train loss."
        )
    summary["protocol"] = "EVALUATION_PROTOCOL.md Privacy: Exact Match + DCR Overfitting + nearest-synthetic-record MIA"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    print(json.dumps({"model": model, "fidelity": str(fidelity_out / "summary.json"),
                      "utility": str(utility_out / "summary.json"),
                      "privacy": str(summary_path)}), flush=True)


if __name__ == "__main__":
    main()
