"""Wait for the already-running Default TabDiff job; recover only its known integrity bug.

Never retrain or resample. A non-matching failure remains a failure for review.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

from run_default_generator_suite import ROOT, integrity


OUT = ROOT / "results/tabdiff/default_credit/full"
PARALLEL = OUT / "parallel_status.json"
RECOVERY = OUT / "recovery_status.json"
SYNTHETIC = ROOT / "data/synthetic/default_credit/tabdiff_main_24300.csv"
CHECKPOINT_DIR = ROOT / "TabDiff/tabdiff/ckpt/default_credit_main/default_credit_main_baseline"
RESULT_DIR = ROOT / "TabDiff/tabdiff/result/default_credit_main/default_credit_main_baseline"


def record(stage: str, **details: object) -> None:
    RECOVERY.write_text(json.dumps({"stage": stage, "time": datetime.now(timezone.utc).isoformat(),
                                    **details}, indent=2, ensure_ascii=False) + "\n")


def wait_for_parallel() -> dict:
    # Up to 6 hours. No intervention while GPU training/sampling is running.
    for _ in range(720):
        status = json.loads(PARALLEL.read_text())
        if status.get("stage") == "finished":
            return status
        time.sleep(30)
    raise TimeoutError("TabDiff parallel job did not finish within 6 hours")


def main() -> None:
    record("waiting_for_parallel", parallel_status=str(PARALLEL), gpu_used=False)
    parallel = wait_for_parallel()
    if parallel.get("status") == "complete":
        record("not_needed", reason="Original parallel job completed", parallel_status=str(PARALLEL))
        return
    if parallel.get("status") != "failed" or "unhashable type: 'numpy.ndarray'" not in parallel.get("error", ""):
        raise RuntimeError(f"Parallel job failed for a different reason: {parallel.get('error')}")
    checkpoints = list(CHECKPOINT_DIR.glob("best_ema_model_*.pt"))
    samples = list(RESULT_DIR.glob("*/samples.csv"))
    if len(checkpoints) != 1 or len(samples) != 1 or not SYNTHETIC.is_file():
        raise RuntimeError("Cannot verify one official best EMA checkpoint, one sample, and copied final CSV")
    report = integrity("tabdiff", SYNTHETIC)
    metadata_path = OUT / "run_metadata.json"
    metadata = json.loads(metadata_path.read_text())
    metadata.update({
        "end": datetime.now(timezone.utc).isoformat(),
        "end_role": "post-sampling integrity recovery timestamp, not sampling end timestamp",
        "sampling_checkpoint": str(checkpoints[0]),
        "official_sample_path": str(samples[0]),
        "synthetic": str(SYNTHETIC),
        "integrity": str(OUT / "integrity.json"),
        "postprocess_recovered_after_integrity_type_error": True,
        "original_parallel_status": str(PARALLEL),
    })
    metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n")
    record("evaluation", synthetic_rows=report["shape"][0], gpu_used=False)
    command = [sys.executable, str(ROOT / "scripts/evaluate_default_generator.py"), "tabdiff"]
    print(json.dumps({"stage": "evaluation", "command": command}), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)
    record("complete", fidelity=str(ROOT / "results/fidelity/default_credit/tabdiff_main/summary.json"),
           utility=str(ROOT / "results/utility/default_credit/tabdiff_main/summary.json"),
           privacy=str(ROOT / "results/privacy/default_credit/tabdiff_main/summary.json"))


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        record("failed", error=str(error), traceback=traceback.format_exc())
        raise
