"""Run the pre-audited TabDiff Default job independently on physical GPU 2.

The already-running sequential supervisor will later skip its TabDiff branch
because the parallel run owns the same checkpoint directory. This process
keeps a separate status record so its actual result is unambiguous.
"""

from __future__ import annotations

import json
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import prepare_tabdiff_default_full as dataset
import run_default_generator_suite as suite


ROOT = Path(__file__).resolve().parents[1]
STATUS = ROOT / "results/tabdiff/default_credit/full/parallel_status.json"
OWNER = ROOT / "results/tabdiff/default_credit/full/parallel_owner.json"
SUITE_STATUS = ROOT / "results/default_credit_generator_suite_status.json"


def write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def reconcile(original: dict) -> bool:
    """Describe the sequential branch's expected skip, preserving its error."""
    if original.get("stage") != "finished":
        return False
    branch = original.get("outcomes", {}).get("tabdiff", {})
    if branch.get("status") == "failed" and "checkpoint path already exists" in branch.get("error", ""):
        original["outcomes"]["tabdiff"] = {
            "status": "skipped_due_parallel_checkpoint_owner",
            "original_sequential_error": branch["error"],
            "parallel_status_path": str(STATUS),
            "note": "The independent parallel TabDiff job owns this checkpoint path; its status is authoritative.",
        }
        write(SUITE_STATUS, original)
    return True


def main() -> None:
    dataset.verify_processed()
    suite.ENV["CUDA_VISIBLE_DEVICES"] = "2"
    suite.ENV.pop("PYTHONNOUSERSITE", None)  # existing XGBoost is installed in user site-packages
    suite.STATUS = STATUS
    start = time.monotonic()
    write(OWNER, {"execution": "parallel", "physical_gpu": 2,
                  "checkpoint_owner": "run_tabdiff_parallel_default.py",
                  "sequential_branch_behavior": "skip because checkpoint directory is occupied",
                  "source_modified": False,
                  "started_at_utc": datetime.now(timezone.utc).isoformat()})
    try:
        suite.tabdiff()
        outcome = {"stage": "finished", "status": "complete", "physical_gpu": 2,
                   "elapsed_seconds": time.monotonic() - start}
    except Exception as error:
        outcome = {"stage": "finished", "status": "failed", "physical_gpu": 2,
                   "elapsed_seconds": time.monotonic() - start,
                   "error": str(error), "traceback": traceback.format_exc()}
    write(STATUS, outcome)
    print(json.dumps(outcome, ensure_ascii=False), flush=True)
    # The sequential process may finish much later; no GPU resources are kept.
    for _ in range(60 * 72):
        try:
            if reconcile(json.loads(SUITE_STATUS.read_text())):
                return
        except (FileNotFoundError, json.JSONDecodeError):
            pass
        time.sleep(60)


if __name__ == "__main__":
    main()
