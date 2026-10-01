"""Retry failed fraud evaluation stages after the original supervisor finishes.

The first-attempt status and logs remain available. No completed metric is run
again, and partial files from a failed stage are moved aside before retry.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import run_fraud_generator_evaluation as evaluation

ROOT = Path(__file__).resolve().parents[1]


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def save(path: Path, data: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=evaluation.MODELS, required=True)
    args = parser.parse_args()
    model = args.model
    status_dir = ROOT / "results" / model / "fraud_detection" / "evaluation"
    status_path = status_dir / "status.json"
    retry_path = status_dir / "retry_status.json"
    if retry_path.exists():
        raise FileExistsError(retry_path)
    retry = {"model": model, "started_at_utc": now(), "state": "waiting_for_original", "stages": {}}
    save(retry_path, retry)
    while True:
        original = json.loads(status_path.read_text()) if status_path.is_file() else {"stages": {}}
        failed = [stage for stage in evaluation.STAGES
                  if original["stages"].get(stage, {}).get("state") == "failed"
                  and stage not in retry["stages"]]
        if not failed:
            if original.get("state") in {"complete", "partial"}:
                break
            time.sleep(30)
            continue
        retry["state"] = "running"
        save(retry_path, retry)
        for stage in failed:
            directory = evaluation.output(model, stage)
            archived = directory.with_name(directory.name + "_failed_attempt1")
            if archived.exists():
                raise FileExistsError(archived)
            if directory.exists() and any(directory.iterdir()):
                directory.rename(archived)
            else:
                directory.mkdir(parents=True, exist_ok=True)
            directory.mkdir(parents=True, exist_ok=True)
            command = evaluation.cli_command(model, stage)
            log = ROOT / "logs" / f"{model}_fraud_eval_{stage}_retry1.log"
            if log.exists():
                raise FileExistsError(log)
            retry["stages"][stage] = {"state": "running", "started_at_utc": now(),
                                      "command": command, "log": str(log), "output_dir": str(directory),
                                      "archived_failed_output": str(archived) if archived.exists() else None}
            save(retry_path, retry)
            with log.open("w") as handle:
                code = subprocess.run(command, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT,
                                      env=dict(os.environ, PYTHONHASHSEED="42")).returncode
            retry["stages"][stage].update(state="complete" if code == 0 else "failed",
                                           exit_code=code, finished_at_utc=now())
            save(retry_path, retry)
    retry["failed_stages"] = [stage for stage, item in retry["stages"].items() if item["state"] != "complete"]
    retry.update(state="complete" if not retry["failed_stages"] else "partial", finished_at_utc=now())
    save(retry_path, retry)
    if retry["failed_stages"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
