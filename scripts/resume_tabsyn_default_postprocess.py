"""Resume Default TabSyn after successful generation without retraining/resampling."""

from __future__ import annotations

import json
import subprocess
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

from run_default_generator_suite import ROOT, integrity


OUT = ROOT / "results/tabsyn/default_credit/full"
STATUS = OUT / "postprocess_status.json"
SYNTHETIC = ROOT / "data/synthetic/default_credit/tabsyn_main_24300.csv"


def save_status(stage: str, **details: object) -> None:
    STATUS.write_text(json.dumps({"stage": stage, "time": datetime.now(timezone.utc).isoformat(),
                                  **details}, indent=2, ensure_ascii=False) + "\n")


def main() -> None:
    metadata_path = OUT / "run_metadata.json"
    metadata = json.loads(metadata_path.read_text())
    vae = Path(metadata["vae_checkpoint_dir"])
    diffusion = Path(metadata["diffusion_checkpoint_dir"])
    for path in (vae / "model.pt", vae / "decoder.pt", vae / "train_z.npy",
                 diffusion / "model.pt", SYNTHETIC):
        if not path.is_file():
            raise FileNotFoundError(path)
    report = integrity("tabsyn", SYNTHETIC)
    metadata.update({
        "end": "2026-09-27T06:44:00.934694+00:00",  # official sampling exit timestamp in log
        "elapsed_seconds_through_sampling": (
            datetime.fromisoformat("2026-09-27T06:44:00.934694+00:00")
            - datetime.fromisoformat(metadata["start"])
        ).total_seconds(),
        "vae_best_checkpoint": str(vae / "model.pt"),
        "diffusion_sampling_checkpoint": str(diffusion / "model.pt"),
        "official_decoder_checkpoint": str(vae / "decoder.pt"),
        "synthetic": str(SYNTHETIC),
        "integrity": str(OUT / "integrity.json"),
        "postprocess_recovered_after_integrity_type_error": True,
    })
    metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n")
    save_status("evaluation", synthetic_rows=report["shape"][0], gpu_used_for_evaluation=False)
    command = [sys.executable, str(ROOT / "scripts/evaluate_default_generator.py"), "tabsyn"]
    print(json.dumps({"stage": "evaluation", "command": command}), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)
    save_status("complete", fidelity=str(ROOT / "results/fidelity/default_credit/tabsyn_main/summary.json"),
                utility=str(ROOT / "results/utility/default_credit/tabsyn_main/summary.json"),
                privacy=str(ROOT / "results/privacy/default_credit/tabsyn_main/summary.json"))


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        save_status("failed", error=str(error), traceback=traceback.format_exc())
        raise
