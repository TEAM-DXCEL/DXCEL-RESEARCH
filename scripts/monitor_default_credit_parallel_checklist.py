"""Keep the project checklist current until both independent jobs terminate."""

from __future__ import annotations

import json
import time
from pathlib import Path

import monitor_default_credit_checklist as tracker


ROOT = Path(__file__).resolve().parents[1]
PARALLEL_STATUS = ROOT / "results/tabdiff/default_credit/full/parallel_status.json"


def read(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def main() -> None:
    for _ in range(60 * 72):
        original, parallel = read(tracker.STATUS), read(PARALLEL_STATUS)
        tracker.update(original)
        if original.get("stage") == "finished" and parallel.get("stage") == "finished":
            print("Both background suites finished; checklist monitoring complete.", flush=True)
            return
        time.sleep(60)
    print("72-hour checklist monitoring window expired; inspect status files.", flush=True)


if __name__ == "__main__":
    main()
