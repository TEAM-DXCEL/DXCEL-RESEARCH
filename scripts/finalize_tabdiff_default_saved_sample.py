"""Finalize the saved official TabDiff sample after its optional MLE diagnostic failed.

The official source, model, and sample are never rerun or modified here.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

from run_default_generator_suite import ROOT, integrity


OUT = ROOT / "results/tabdiff/default_credit/full"
STATUS = OUT / "mle_failure_recovery_status.json"
ORIGINAL_STATUS = OUT / "parallel_status.json"
LOG = ROOT / "logs/tabdiff_default_full.log"
CHECKPOINT = ROOT / "TabDiff/tabdiff/ckpt/default_credit_main/default_credit_main_baseline/best_ema_model_1.6069_6301.pt"
OFFICIAL_SAMPLE = ROOT / "TabDiff/tabdiff/result/default_credit_main/default_credit_main_baseline/6301/samples.csv"
FINAL_SAMPLE = ROOT / "data/synthetic/default_credit/tabdiff_main_24300.csv"


def save(stage: str, **details: object) -> None:
    STATUS.write_text(json.dumps({"stage": stage, "time": datetime.now(timezone.utc).isoformat(),
                                  **details}, indent=2, ensure_ascii=False) + "\n")


def digest(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def main() -> None:
    previous = json.loads(ORIGINAL_STATUS.read_text())
    if previous.get("stage") != "finished" or previous.get("status") != "failed":
        raise RuntimeError("Expected finished TabDiff job with failed post-sampling diagnostic")
    if "sampling_and_official_internal_diagnostics exited 1" not in previous.get("error", ""):
        raise RuntimeError("Unexpected official failure; do not recover automatically")
    log = LOG.read_text(errors="replace")
    for evidence in (
        '"stage": "training", "exit_code": 0',
        f"Weights are loaded from {CHECKPOINT}",
        f"Samples are saved at {OFFICIAL_SAMPLE}",
        "sklearn.exceptions.NotFittedError: need to call fit or load_model beforehand",
    ):
        if evidence not in log:
            raise RuntimeError(f"Missing official run evidence: {evidence}")
    checkpoints = list(CHECKPOINT.parent.glob("best_ema_model_*.pt"))
    if checkpoints != [CHECKPOINT] or not OFFICIAL_SAMPLE.is_file():
        raise RuntimeError("Best EMA checkpoint/sample is not uniquely verified")
    if FINAL_SAMPLE.exists():
        if digest(FINAL_SAMPLE) != digest(OFFICIAL_SAMPLE):
            raise RuntimeError("Existing final sample differs from official saved sample")
    else:
        FINAL_SAMPLE.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(OFFICIAL_SAMPLE, FINAL_SAMPLE)
        if digest(FINAL_SAMPLE) != digest(OFFICIAL_SAMPLE):
            raise RuntimeError("Copied sample SHA-256 mismatch")
    report = integrity("tabdiff", FINAL_SAMPLE)
    if any(report["invalid_categories"].values()):
        raise ValueError(f"Generated invalid categorical values: {report['invalid_categories']}")
    metadata_path = OUT / "run_metadata.json"
    metadata = json.loads(metadata_path.read_text())
    metadata.update({
        "end": datetime.now(timezone.utc).isoformat(),
        "end_role": "saved-sample integrity recovery, not a successful official test-mode exit",
        "sampling_checkpoint": str(CHECKPOINT),
        "official_sample_path": str(OFFICIAL_SAMPLE),
        "synthetic": str(FINAL_SAMPLE),
        "synthetic_sha256": digest(FINAL_SAMPLE),
        "integrity": str(OUT / "integrity.json"),
        "official_test_mode_exit_code": 1,
        "official_test_mode_failure_stage": "optional MLE diagnostic after sample saved",
        "official_mle_failure_cause": "XGBoost 3.2.0 rejects official tree_method='gpu_hist'; ValueError is suppressed before predict on an unfitted estimator",
        "official_source_modified": False,
        "sample_regenerated": False,
    })
    metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n")
    save("evaluation", sample_sha256=metadata["synthetic_sha256"], gpu_used=False)
    command = [sys.executable, str(ROOT / "scripts/evaluate_default_generator.py"), "tabdiff"]
    print(json.dumps({"stage": "evaluation", "command": command}), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)
    save("complete", fidelity=str(ROOT / "results/fidelity/default_credit/tabdiff_main/summary.json"),
         utility=str(ROOT / "results/utility/default_credit/tabdiff_main/summary.json"),
         privacy=str(ROOT / "results/privacy/default_credit/tabdiff_main/summary.json"))


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        save("failed", error=str(error), traceback=traceback.format_exc())
        raise
