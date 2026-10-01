"""Detach the independent TabDiff job; refuse duplicate launch."""

from __future__ import annotations

import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "logs/tabdiff_default_parallel_supervisor.log"
RECORD = ROOT / "results/tabdiff/default_credit/full/parallel_launch.json"
SCRIPT = ROOT / "scripts/run_tabdiff_parallel_default.py"
PYTHON = Path("/home/youngseok3/.conda/envs/tabdiff/bin/python")
CHECKPOINT = ROOT / "TabDiff/tabdiff/ckpt/default_credit_main/default_credit_main_baseline"


def main() -> None:
    if not PYTHON.is_file() or not SCRIPT.is_file():
        raise RuntimeError("tabdiff environment or parallel runner missing")
    if CHECKPOINT.exists() or RECORD.exists() or LOG.exists():
        raise RuntimeError("TabDiff full job/output already exists; refusing duplicate launch")
    RECORD.parent.mkdir(parents=True, exist_ok=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    command = [str(PYTHON), "-u", str(SCRIPT)]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="2", PYTHONHASHSEED="42", PYTHONNOUSERSITE="1")
    with LOG.open("x") as output:
        process = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                   stdout=output, stderr=subprocess.STDOUT,
                                   start_new_session=True, close_fds=True)
    record = {"pid": process.pid, "command": command, "log": str(LOG),
              "physical_gpu": 2, "logical_gpu": 0,
              "started_at_utc": datetime.now(timezone.utc).isoformat(),
              "official_source_modified": False,
              "sequential_supervisor": "TabDiff branch will be skipped because this process owns checkpoint directory"}
    RECORD.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(record, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
