"""Detached sequential official TabSyn -> TabDiff run; leave blocked TabTreeFormer untouched."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SCHEMA = json.loads((ROOT / "data/processed/default_credit/tabpc_schema.json").read_text())
TRAIN = ROOT / "data/processed/default_credit/train.csv"
VAL = ROOT / "data/processed/default_credit/validation.csv"
TABSYN = ROOT / "TabSyn"
TABDIFF = ROOT / "TabDiff"
SYN_DIR = ROOT / "data/synthetic/default_credit"
LOG_DIR = ROOT / "logs"
CONDA = "/opt/conda/bin/conda"
SEED_WRAPPER = ROOT / "scripts/seeded_official_main.py"
EXP = "default_credit_main_baseline"
ENV = dict(os.environ, CUDA_VISIBLE_DEVICES="1", PYTHONHASHSEED="42", PYTHONNOUSERSITE="1")
STATUS = ROOT / "results/default_credit_generator_suite_status.json"


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def save_status(value: dict) -> None:
    STATUS.parent.mkdir(parents=True, exist_ok=True)
    STATUS.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def run_stage(model: str, name: str, command: list[str], cwd: Path) -> None:
    log = LOG_DIR / f"{model}_default_full.log"
    with log.open("a") as handle:
        print(json.dumps({"stage": name, "command": command, "cwd": str(cwd), "start": now()}), file=handle, flush=True)
        child = subprocess.Popen(command, cwd=cwd, env=ENV, stdout=handle,
                                 stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        save_status({"model": model, "stage": name, "pid": child.pid, "command": command,
                     "log": str(log), "start": now(), "gpu_physical": int(ENV["CUDA_VISIBLE_DEVICES"].split(",")[0])})
        code = child.wait()
        print(json.dumps({"stage": name, "exit_code": code, "end": now()}), file=handle, flush=True)
    if code:
        raise RuntimeError(f"{model} {name} exited {code}; see {log}")


def conda_main(env: str, main: Path, *args: str) -> list[str]:
    return [CONDA, "run", "--no-capture-output", "-n", env, "python", str(SEED_WRAPPER),
            str(main), *args]


def check_common() -> None:
    if not SEED_WRAPPER.is_file() or not Path(CONDA).is_file():
        raise RuntimeError("Runner/conda missing")
    if SYN_DIR.joinpath("tabsyn_main_24300.csv").exists() or SYN_DIR.joinpath("tabdiff_main_24300.csv").exists():
        raise RuntimeError("A final synthetic file already exists; refusing overwrite")
    train, val = pd.read_csv(TRAIN), pd.read_csv(VAL)
    assert train.shape == (24300, 24) and val.shape == (2700, 24)
    assert train.columns.tolist() == val.columns.tolist() == SCHEMA["column_order"]
    assert not train.isna().any().any() and not val.isna().any().any()
    # Do not load External Test in generator preflight.
    print(json.dumps({"preflight": "PASS", "train_rows": len(train), "validation_rows": len(val),
                      "num": 14, "cat": 9, "target": SCHEMA["target_column"],
                      "external_test_read": False}), flush=True)


def integrity(model: str, path: Path) -> dict:
    real, syn = pd.read_csv(TRAIN), pd.read_csv(path)
    nums, cats, target = SCHEMA["numerical_columns"], SCHEMA["categorical_columns"], SCHEMA["target_column"]
    if syn.shape != (24300, 24) or syn.columns.tolist() != SCHEMA["column_order"]:
        raise ValueError(f"{model} synthetic shape/columns invalid: {syn.shape}")
    result = {"model": model, "path": str(path), "shape": list(syn.shape),
              "nan_cells": int(syn.isna().sum().sum()),
              "infinite_numeric_cells": int(np.isinf(syn[nums].to_numpy(float)).sum()),
              "invalid_categories": {c: int((~syn[c].isin(real[c].unique())).sum()) for c in cats},
              "invalid_target_count": int((~syn[target].isin([0, 1])).sum()),
              "target_counts": {str(k): int(v) for k, v in syn[target].value_counts().sort_index().items()},
              "target_prevalence": float((syn[target] == 1).mean()),
              "internal_duplicate_excess": int(syn.duplicated().sum())}
    real_keys = set(map(tuple, real.to_numpy(dtype=np.float64)))
    result["exact_real_train_match_rows"] = int(sum(tuple(row) in real_keys for row in syn.to_numpy(dtype=np.float64)))
    out = ROOT / "results" / model / "default_credit/full"
    out.mkdir(parents=True, exist_ok=True)
    (out / "integrity.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    if result["nan_cells"] or result["infinite_numeric_cells"] or result["invalid_target_count"]:
        raise ValueError(f"{model} generated invalid rows; no filtering performed")
    print(json.dumps(result), flush=True)
    return result


def evaluate(model: str) -> None:
    run_stage(model, "evaluation", [CONDA, "run", "--no-capture-output", "-n", "tabdiff",
                                    "python", str(ROOT / "scripts/evaluate_default_generator.py"), model], ROOT)


def tabsyn() -> None:
    dataset = TABSYN / "data/default_credit_tabsyn"
    a, b = pd.read_csv(dataset / "train.csv"), pd.read_csv(dataset / "test.csv")
    real_train, real_val = pd.read_csv(TRAIN), pd.read_csv(VAL)
    nums = SCHEMA["numerical_columns"]
    for frame in (a, b, real_train, real_val):
        frame[nums] = frame[nums].astype(np.float32)
    pd.testing.assert_frame_equal(a, real_train, check_dtype=False, check_exact=False, atol=1e-5, rtol=0)
    pd.testing.assert_frame_equal(b, real_val, check_dtype=False, check_exact=False, atol=1e-5, rtol=0)
    vae_ckpt = TABSYN / "tabsyn/vae/ckpt/default_credit_tabsyn"
    diffusion_ckpt = TABSYN / "tabsyn/ckpt/default_credit_tabsyn"
    if vae_ckpt.exists() or diffusion_ckpt.exists():
        raise RuntimeError("TabSyn full checkpoint path already exists; refusing overwrite")
    metadata = {"official_repo": "amazon-science/tabsyn", "dataset": "default_credit_tabsyn",
                "train_rows": 24300, "validation_rows": 2700, "external_test_read": False,
                "preprocess_fit": "Train only (official preprocess)",
                "vae_selection": "best fixed-validation categorical CE model.pt; official latent+decoder use final VAE weights",
                "diffusion_selection": "minimum diffusion training loss model.pt, no validation checkpoint",
                "source_modified": False, "seed": 42, "gpu_physical": int(ENV["CUDA_VISIBLE_DEVICES"].split(",")[0]), "vae_checkpoint_dir": str(vae_ckpt),
                "diffusion_checkpoint_dir": str(diffusion_ckpt), "start": now()}
    out = ROOT / "results/tabsyn/default_credit/full"
    out.mkdir(parents=True, exist_ok=True)
    (out / "run_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    started = time.monotonic()
    run_stage("tabsyn", "vae_training", conda_main("tabsyn", TABSYN / "main.py",
              "--dataname", "default_credit_tabsyn", "--method", "vae", "--mode", "train", "--gpu", "0"), TABSYN)
    for name in ("model.pt", "decoder.pt", "train_z.npy"):
        assert (vae_ckpt / name).is_file(), name
    train_z = np.load(vae_ckpt / "train_z.npy", mmap_mode="r")
    assert train_z.shape[0] == 24300
    run_stage("tabsyn", "diffusion_training", conda_main("tabsyn", TABSYN / "main.py",
              "--dataname", "default_credit_tabsyn", "--method", "tabsyn", "--mode", "train", "--gpu", "0"), TABSYN)
    assert (diffusion_ckpt / "model.pt").is_file()
    SYN_DIR.mkdir(parents=True, exist_ok=True)
    final = SYN_DIR / "tabsyn_main_24300.csv"
    run_stage("tabsyn", "sampling", conda_main("tabsyn", TABSYN / "main.py",
              "--dataname", "default_credit_tabsyn", "--method", "tabsyn", "--mode", "sample",
              "--gpu", "0", "--save_path", str(final)), TABSYN)
    integrity("tabsyn", final)
    metadata.update({"end": now(), "elapsed_seconds_through_sampling": time.monotonic() - started,
                     "vae_best_checkpoint": str(vae_ckpt / "model.pt"),
                     "diffusion_sampling_checkpoint": str(diffusion_ckpt / "model.pt"),
                     "official_decoder_checkpoint": str(vae_ckpt / "decoder.pt"),
                     "synthetic": str(final)})
    (out / "run_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    evaluate("tabsyn")


def tabdiff() -> None:
    dataset = TABDIFF / "data/default_credit_main"
    a, b = pd.read_csv(dataset / "train.csv"), pd.read_csv(dataset / "test.csv")
    assert a.shape == (24300, 24) and b.shape == (2700, 24)
    assert a.columns.tolist() == b.columns.tolist() == SCHEMA["column_order"]
    ckpt_dir = TABDIFF / "tabdiff/ckpt/default_credit_main" / EXP
    if ckpt_dir.exists():
        raise RuntimeError("TabDiff full checkpoint path already exists; refusing overwrite")
    out = ROOT / "results/tabdiff/default_credit/full"
    out.mkdir(parents=True, exist_ok=True)
    metadata = {"official_repo": "MinkaiXu/TabDiff", "dataset": "default_credit_main",
                "train_rows": 24300, "validation_rows": 2700,
                "validation_role": "official internal test/density diagnostics, not External Real Test",
                "external_test_read": False, "checkpoint_protocol": "official minimum EMA training loss after step 4000",
                "source_modified": False, "seed": 42, "gpu_physical": int(ENV["CUDA_VISIBLE_DEVICES"].split(",")[0]), "checkpoint_dir": str(ckpt_dir), "start": now()}
    (out / "run_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    started = time.monotonic()
    run_stage("tabdiff", "training", conda_main("tabdiff", TABDIFF / "main.py",
              "--dataname", "default_credit_main", "--mode", "train", "--gpu", "0",
              "--no_wandb", "--exp_name", EXP), TABDIFF)
    checkpoints = sorted(ckpt_dir.glob("best_ema_model_*.pt"))
    if len(checkpoints) != 1:
        raise RuntimeError(f"Expected one official best EMA checkpoint, found {len(checkpoints)}")
    checkpoint = checkpoints[0]
    run_stage("tabdiff", "sampling_and_official_internal_diagnostics",
              conda_main("tabdiff", TABDIFF / "main.py", "--dataname", "default_credit_main",
                         "--mode", "test", "--gpu", "0", "--no_wandb", "--exp_name", EXP,
                         "--num_samples_to_generate", "24300", "--ckpt_path", str(checkpoint)), TABDIFF)
    result_dir = TABDIFF / "tabdiff/result/default_credit_main" / EXP
    sample_files = list(result_dir.glob("*/samples.csv"))
    if len(sample_files) != 1:
        raise RuntimeError(f"Expected one official test sample CSV, got {sample_files}")
    SYN_DIR.mkdir(parents=True, exist_ok=True)
    final = SYN_DIR / "tabdiff_main_24300.csv"
    shutil.copyfile(sample_files[0], final)
    integrity("tabdiff", final)
    metadata.update({"end": now(), "elapsed_seconds_through_sampling": time.monotonic() - started,
                     "sampling_checkpoint": str(checkpoint), "official_sample_path": str(sample_files[0]),
                     "synthetic": str(final)})
    (out / "run_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    evaluate("tabdiff")


def main() -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    try:
        check_common()
    except Exception as error:
        save_status({"stage": "preflight_failed", "error": str(error), "traceback": traceback.format_exc()})
        raise
    outcomes = {}
    for name, task in (("tabsyn", tabsyn), ("tabdiff", tabdiff)):
        try:
            task()
            outcomes[name] = {"status": "complete"}
        except Exception as error:
            outcomes[name] = {"status": "failed", "error": str(error), "traceback": traceback.format_exc()}
            print(json.dumps({"model": name, "failure": str(error)}), flush=True)
        save_status({"stage": "model_complete", "outcomes": outcomes, "time": now()})
    outcomes["tabtreeformer"] = {
        "status": "blocked_before_full_training",
        "reason": "Official HEAD import error; previous official commit has LightGBM categorical index mismatch. Full-data official masked pipeline/100-row sample not verified without source correction.",
        "source_modified": False,
    }
    save_status({"stage": "finished", "outcomes": outcomes, "time": now()})


if __name__ == "__main__":
    main()
