"""Start model-specific EXP-002 evaluations after both background generators finish."""

from __future__ import annotations

import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PYTHON = Path("/home/youngseok3/.conda/envs/tabdiff/bin/python")
GENERATOR_STATUS = {
    "tabpc": ROOT / "results/tabpc/fraud_detection/full/attempt2/status.json",
    "tabsyn": ROOT / "results/tabsyn/fraud_detection/full/status.json",
}
WATCH_STATUS = ROOT / "results/preparation/fraud_detection/evaluation_watcher_status.json"


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def save(value: dict) -> None:
    temporary = WATCH_STATUS.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(WATCH_STATUS)


def main() -> None:
    if WATCH_STATUS.exists():
        raise FileExistsError(WATCH_STATUS)
    state = {"started_at_utc": now(), "stage": "waiting", "models": {name: "waiting" for name in GENERATOR_STATUS}}
    save(state)
    remaining = set(GENERATOR_STATUS)
    while remaining:
        for model in sorted(remaining):
            path = GENERATOR_STATUS[model]
            if not path.is_file():
                continue
            generator = json.loads(path.read_text())
            stage = generator.get("stage")
            if stage == "failed":
                state["models"][model] = "generation_failed"
                remaining.remove(model)
                save(state)
                continue
            if stage != "generation_complete":
                continue
            state["models"][model] = "evaluating"
            state["stage"] = f"evaluating_{model}"
            save(state)
            command = [str(PYTHON), str(ROOT / "scripts/run_fraud_generator_evaluation.py"), "--model", model]
            log = ROOT / "logs" / f"{model}_fraud_evaluation_supervisor.log"
            with log.open("w") as handle:
                code = subprocess.run(command, cwd=ROOT, env=dict(os.environ, PYTHONHASHSEED="42"),
                                      stdout=handle, stderr=subprocess.STDOUT).returncode
            state["models"][model] = "evaluation_complete" if code == 0 else "evaluation_failed"
            state[model + "_evaluation_exit_code"] = code
            remaining.remove(model)
            save(state)
        if remaining:
            time.sleep(60)
    state["stage"] = "finished"
    state["finished_at_utc"] = now()
    save(state)


if __name__ == "__main__":
    main()
