"""Start the sequential Default generator suite in a detached process."""

from __future__ import annotations

import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "logs/default_credit_generator_suite.log"
RUNNER = ROOT / "scripts/run_default_generator_suite.py"
PYTHON = Path("/home/youngseok3/.conda/envs/tabsyn/bin/python")
LAUNCH = ROOT / "results/default_credit_generator_suite_launch.json"


def main() -> None:
    if not PYTHON.is_file() or not RUNNER.is_file():
        raise RuntimeError("Suite runner or tabsyn Python missing")
    if LOG.exists() or LAUNCH.exists():
        raise RuntimeError("Launch metadata/log already exists; refusing accidental second run")
    LOG.parent.mkdir(parents=True, exist_ok=True)
    LAUNCH.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="1", PYTHONHASHSEED="42", PYTHONNOUSERSITE="1")
    command = [str(PYTHON), "-u", str(RUNNER)]
    with LOG.open("x") as output:
        process = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                   stdout=output, stderr=subprocess.STDOUT, start_new_session=True,
                                   close_fds=True)
    record = {"pid": process.pid, "command": command, "log": str(LOG),
              "started_at_utc": datetime.now(timezone.utc).isoformat(),
              "gpu_physical": 1, "sequence": ["tabsyn", "tabdiff"],
              "tabtreeformer": "blocked_before_full_training; official code issue"}
    LAUNCH.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(record, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
