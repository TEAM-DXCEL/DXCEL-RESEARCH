"""Sample a synthetic table from one saved official TabDiff checkpoint (no evaluation).

Parameterised version of sample_tabdiff_final_8000.py: the official dataset,
diffusion model and Trainer.sample_synthetic(ema=False) path are used unchanged;
the checkpoint is loaded through the official Trainer `ckpt_path` argument, so it
must contain 'denoise_fn', 'num_schedule' and 'cat_schedule' (model_*.pt,
best_model_*.pt, best_ema_model_*.pt; the bare ema_model_*.pt files do not).
External Test / Privacy Holdout are never read. Existing outputs are not overwritten.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1] / "TabDiff"


class NullLogger:
    def log(self, payload):
        print(f"Logger payload: {payload}")


def sample(dataname: str, checkpoint: Path, num_samples: int, seed: int, output: Path) -> dict:
    """Sample num_samples rows from one checkpoint into output (+ .json metadata)."""
    output = Path(output).resolve()
    checkpoint = Path(checkpoint).resolve()
    if output.exists():
        raise FileExistsError(f"{output} already exists; refusing to overwrite")
    config_path = checkpoint.parent / "config.pkl"
    if not checkpoint.is_file() or not config_path.is_file():
        raise FileNotFoundError(f"checkpoint or config.pkl missing: {checkpoint}")

    # The official code resolves data paths relative to the repository root.
    os.chdir(REPO)
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    from tabdiff.modules.main_modules import Model, UniModMLP
    from tabdiff.models.unified_ctime_diffusion import UnifiedCtimeDiffusion
    from tabdiff.trainer import Trainer
    from utils_train import TabDiffDataset

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    data_dir = REPO / "data" / dataname
    info = json.loads((data_dir / "info.json").read_text())
    with open(config_path, "rb") as file:
        config = pickle.load(file)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    dataset = TabDiffDataset(dataname, str(data_dir), info, isTrain=True, y_only=False,
                             dequant_dist=config["data"]["dequant_dist"],
                             int_dequant_factor=config["data"]["int_dequant_factor"])
    categories = np.asarray(dataset.categories)
    backbone = UniModMLP(**config["unimodmlp_params"])
    model = Model(backbone, **config["diffusion_params"]["edm_params"])
    diffusion = UnifiedCtimeDiffusion(num_classes=categories, num_numerical_features=dataset.d_numerical,
                                      denoise_fn=model, y_only_model=None,
                                      **config["diffusion_params"], device=device)
    diffusion.to(device)
    diffusion.eval()
    # sample_synthetic() only needs info and the inverse transforms; a minimal metadata
    # object avoids TabMetrics, whose test path would run density/MLE/C2ST diagnostics.
    trainer = Trainer(diffusion, train_iter=None, dataset=dataset, test_dataset=None,
                      metrics=SimpleNamespace(info=info, real_data_size=len(dataset)), logger=NullLogger(),
                      **config["train"]["main"], sample_batch_size=config["sample"]["batch_size"],
                      num_samples_to_generate=num_samples, model_save_path=None, result_save_path=None,
                      device=device, ckpt_path=str(checkpoint), y_only=False)

    start = time.time()
    synthetic = trainer.sample_synthetic(num_samples, keep_nan_samples=True, ema=False)
    elapsed = time.time() - start
    output.parent.mkdir(parents=True, exist_ok=True)
    synthetic.to_csv(output, index=False)
    metadata = {"dataname": dataname, "checkpoint": str(checkpoint), "seed": seed,
                "num_samples": num_samples, "shape": list(synthetic.shape), "device": str(device),
                "nan_cells": int(synthetic.isna().sum().sum()), "sampling_seconds": elapsed,
                "sampling_call": "official Trainer.sample_synthetic(ema=False), checkpoint loaded via ckpt_path",
                "sha256": hashlib.sha256(output.read_bytes()).hexdigest(), "torch": torch.__version__}
    output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata), flush=True)
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dataname", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--num-samples", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sample(args.dataname, args.checkpoint.resolve(), args.num_samples, args.seed, args.output.resolve())


if __name__ == "__main__":
    main()
