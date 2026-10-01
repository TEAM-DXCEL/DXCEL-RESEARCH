"""Run the official TabSyn fraud pipeline using the audited TabDiff split."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OFFICIAL = ROOT / "TabSyn"
NAME = "fraud_detection_tabsyn"
DATA = OFFICIAL / "data" / NAME
REFERENCE = ROOT / "TabDiff/data/fraud_detection"
RESULTS = ROOT / "results/tabsyn/fraud_detection/full"
SYNTHETIC = ROOT / "data/synthetic/fraud_detection/tabsyn_main_1167007.csv"
PYTHON = Path(sys.executable)
SEED = 42
TRAIN_ROWS = 1_050_306
VALIDATION_ROWS = 116_701
SAMPLE_ROWS = TRAIN_ROWS + VALIDATION_ROWS
NUMERICAL = ["amt", "lat", "long", "city_pop", "merch_lat", "merch_long", "age"]
CATEGORICAL = [
    "transaction_hour", "transaction_weekday", "transaction_month", "merchant",
    "category", "gender", "city", "state", "job",
]


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save(path: Path, obj: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    status_path = RESULTS / "status.json"
    if status_path.exists() or SYNTHETIC.exists():
        raise FileExistsError("Existing TabSyn fraud run or synthetic output")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise RuntimeError("Expected one visible device: physical GPU 1")
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Exactly one visible CUDA device is required")
    hashes = {}
    for name in ("train.csv", "test.csv"):
        actual = sha256(DATA / name)
        expected = sha256(REFERENCE / name)
        if actual != expected:
            raise RuntimeError(f"TabSyn {name} differs from TabDiff actual split")
        hashes[name] = actual
    info = json.loads((DATA / "info.json").read_text())
    if (info["train_num"], info["test_num"]) != (TRAIN_ROWS, VALIDATION_ROWS):
        raise RuntimeError("Official TabSyn split sizes changed")
    ckpt_vae = OFFICIAL / "tabsyn/vae/ckpt" / NAME
    ckpt_diff = OFFICIAL / "tabsyn/ckpt" / NAME
    if ckpt_vae.exists() or ckpt_diff.exists():
        raise FileExistsError("Existing TabSyn fraud checkpoint")
    status = {
        "model": "TabSyn", "dataset": NAME, "stage": "preflight_complete",
        "started_at_utc": now(), "seed": SEED, "gpu_physical": 1,
        "gpu_name": torch.cuda.get_device_name(0), "train_rows": TRAIN_ROWS,
        "validation_rows": VALIDATION_ROWS, "sample_rows": SAMPLE_ROWS,
        "split_csv_sha256": hashes, "official_source_modified": False,
        "vae_checkpoint_rule": "lowest validation categorical CE model.pt; final VAE decoder/latent",
        "diffusion_checkpoint_rule": "lowest training loss model.pt",
        "external_test_or_privacy_holdout_read": False,
    }
    save(status_path, status)
    env = dict(os.environ, PYTHONHASHSEED=str(SEED))
    command = [str(PYTHON), str(ROOT / "scripts/seeded_official_main.py"), str(OFFICIAL / "main.py")]

    def run(stage: str, *args: str) -> None:
        status.update(stage=stage, stage_started_at_utc=now(), command=command + list(args))
        save(status_path, status)
        print(f"[{now()}] {stage}: {' '.join(command + list(args))}", flush=True)
        subprocess.run(command + list(args), cwd=OFFICIAL, env=env, check=True)
        status[stage + "_completed_at_utc"] = now()
        save(status_path, status)

    try:
        run("vae_training", "--dataname", NAME, "--method", "vae", "--mode", "train", "--gpu", "0")
        for name in ("model.pt", "decoder.pt", "train_z.npy"):
            if not (ckpt_vae / name).is_file():
                raise FileNotFoundError(ckpt_vae / name)
        latent = np.load(ckpt_vae / "train_z.npy", mmap_mode="r")
        if latent.shape[0] != TRAIN_ROWS:
            raise RuntimeError("VAE latent rows do not match actual training rows")
        run("diffusion_training", "--dataname", NAME, "--method", "tabsyn", "--mode", "train", "--gpu", "0")
        if not (ckpt_diff / "model.pt").is_file():
            raise FileNotFoundError(ckpt_diff / "model.pt")
        SYNTHETIC.parent.mkdir(parents=True, exist_ok=True)
        run("sampling", "--dataname", NAME, "--method", "tabsyn", "--mode", "sample",
            "--gpu", "0", "--save_path", str(SYNTHETIC))
        sample = pd.read_csv(SYNTHETIC)
        train = pd.read_csv(DATA / "train.csv")
        invalid = {column: int((~sample[column].isin(train[column].unique())).sum())
                   for column in CATEGORICAL}
        numeric = sample[NUMERICAL].apply(pd.to_numeric, errors="coerce")
        integrity = {
            "shape": list(sample.shape), "column_order_valid": sample.columns.tolist() == train.columns.tolist(),
            "nan_cells": int(sample.isna().sum().sum()),
            "non_numeric_cells": int(numeric.isna().sum().sum()),
            "infinite_numeric_cells": int(np.isinf(numeric.to_numpy(float)).sum()),
            "invalid_categories": invalid,
            "invalid_target_count": int((~sample["is_fraud"].isin([0, 1])).sum()),
            "target_counts": {str(k): int(v) for k, v in sample["is_fraud"].value_counts().items()},
            "internal_duplicate_excess": int(sample.duplicated().sum()),
        }
        integrity["passed"] = bool(
            sample.shape == (SAMPLE_ROWS, 17) and integrity["column_order_valid"]
            and integrity["nan_cells"] == 0 and integrity["non_numeric_cells"] == 0
            and integrity["infinite_numeric_cells"] == 0 and integrity["invalid_target_count"] == 0
            and all(value == 0 for value in invalid.values())
        )
        save(RESULTS / "integrity.json", integrity)
        if not integrity["passed"]:
            raise RuntimeError("TabSyn sample integrity failed")
        status.update(stage="generation_complete", completed_at_utc=now(),
                      synthetic=str(SYNTHETIC), synthetic_sha256=sha256(SYNTHETIC), integrity=integrity)
        save(status_path, status)
    except BaseException as exc:
        status.update(stage="failed", failed_at_utc=now(), error_type=type(exc).__name__, error=str(exc))
        save(status_path, status)
        raise


if __name__ == "__main__":
    main()
