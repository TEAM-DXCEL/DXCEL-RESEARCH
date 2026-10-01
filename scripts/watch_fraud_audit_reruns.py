"""Wait for isolated generator reruns and apply the existing evaluation protocol."""

from __future__ import annotations

import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
STATUS = ROOT / "results/summary/fraud_detection/audit_rerun_supervisor_status.json"
PYTHON = "/home/youngseok3/.conda/envs/tabdiff/bin/python"
GENERATORS = {
    "tabdiff_best_ema": {
        "output": ROOT / "data/synthetic/fraud_detection/tabdiff_best_ema_1167007.csv",
        "status": ROOT / "results/tabdiff/fraud_detection/best_ema_sampling/run_metadata.json",
        "ready_stage": None,
    },
    "tabpc_train_only": {
        "output": ROOT / "data/synthetic/fraud_detection/tabpc_train_only_best_1167007.csv",
        "status": ROOT / "results/tabpc/fraud_detection/full/train_only_v1/status.json",
        "ready_stage": "generation_complete",
    },
    "tabsyn_diffusion_selected": {
        "output": ROOT / "data/synthetic/fraud_detection/tabsyn_diffusion_selected_1167007.csv",
        "status": ROOT / "results/tabsyn/fraud_detection/diffusion_diagnostic_v1/status.json",
        "ready_stage": "generation_complete",
    },
}


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def save(data: dict) -> None:
    temporary = STATUS.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(STATUS)


def ready(item: dict) -> bool:
    if not item["output"].is_file() or not item["status"].is_file():
        return False
    status = json.loads(item["status"].read_text())
    return item["ready_stage"] is None or status.get("stage") == item["ready_stage"]


def wait_for_idle_gpu() -> int:
    while True:
        lines = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu",
             "--format=csv,noheader,nounits"], text=True
        ).splitlines()
        for line in lines:
            index, memory, utilization = (int(field.strip()) for field in line.split(","))
            if memory < 500 and utilization <= 5:
                return index
        time.sleep(30)


def main() -> None:
    if STATUS.exists():
        raise FileExistsError(STATUS)
    state = {"started_at_utc": now(), "stage": "waiting", "models": {}}
    save(state)
    for model, item in GENERATORS.items():
        state["models"][model] = {"stage": "waiting_for_generation"}
        save(state)
        while not ready(item):
            if item["status"].is_file():
                source = json.loads(item["status"].read_text())
                if source.get("stage") == "failed":
                    state["models"][model] = {
                        "stage": "generation_failed", "source_status": str(item["status"]),
                        "error": source.get("error"), "completed_at_utc": now(),
                    }
                    save(state)
                    break
            time.sleep(30)
        if not ready(item):
            continue
        state["stage"] = "evaluating"
        state["models"][model] = {"stage": "evaluating", "started_at_utc": now()}
        save(state)
        command = [PYTHON, "-u", "scripts/run_fraud_generator_evaluation.py", "--model", model]
        log = ROOT / "logs" / f"{model}_fraud_evaluation_background.log"
        with log.open("x") as handle:
            code = subprocess.run(command, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT,
                                  env=dict(os.environ, PYTHONHASHSEED="42")).returncode
        state["models"][model].update(evaluation_exit_code=code, evaluation_log=str(log),
                                      evaluation_finished_at_utc=now(), stage="mia")
        save(state)
        mia_command = [PYTHON, "-u", "scripts/evaluate_mia_fraud_detection.py", "--model", model]
        mia_log = ROOT / "logs" / f"{model}_fraud_mia_background.log"
        mia_gpu = wait_for_idle_gpu()
        state["models"][model]["mia_gpu_physical"] = mia_gpu
        save(state)
        with mia_log.open("x") as handle:
            mia_code = subprocess.run(mia_command, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT,
                                      env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(mia_gpu), PYTHONHASHSEED="42")).returncode
        state["models"][model].update(stage="complete" if code == 0 and mia_code == 0 else "partial",
                                      mia_exit_code=mia_code, mia_log=str(mia_log),
                                      completed_at_utc=now())
        save(state)
    state.update(stage="complete_with_statuses", completed_at_utc=now())
    save(state)


if __name__ == "__main__":
    main()
