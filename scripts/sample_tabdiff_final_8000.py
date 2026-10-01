"""Generate the final TabDiff synthetic table without running evaluations.

This runner uses the official TabDiff dataset, diffusion model, Trainer, and
Trainer.sample_synthetic() path.  The final model checkpoint is loaded through the official Trainer checkpoint path.
"""

import json
import pickle
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from tabdiff.modules.main_modules import Model, UniModMLP
from tabdiff.models.unified_ctime_diffusion import UnifiedCtimeDiffusion
from tabdiff.trainer import Trainer
from utils_train import TabDiffDataset


class NullLogger:
    def log(self, payload):
        print(f"Logger payload: {payload}")


def main():
    repo_root = Path(__file__).resolve().parents[1] / "TabDiff"
    dataname = "credit_fraud_10k"
    data_dir = repo_root / "data" / dataname
    ckpt_path = (
        repo_root
        / "tabdiff"
        / "ckpt"
        / dataname
        / "credit_fraud_10k_baseline"
        / "model_8000.pt"
    )
    config_path = ckpt_path.parent / "config.pkl"
    output_path = (
        repo_root.parent
        / "data"
        / "synthetic"
        / dataname
        / "tabdiff_final_8000.csv"
    )

    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Final model checkpoint not found: {ckpt_path}")
    if not config_path.is_file():
        raise FileNotFoundError(f"Checkpoint config not found: {config_path}")

    with open(data_dir / "info.json", "r", encoding="utf-8") as file:
        info = json.load(file)
    with open(config_path, "rb") as file:
        config = pickle.load(file)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(device)}")
    print(f"Checkpoint: {ckpt_path}")
    print("Checkpoint role: final non-EMA model weights loaded through official Trainer")
    print("External Privacy Holdout / External Real Test: not loaded")
    print("Density, MLE, C2ST, SDMetrics, TSTR, DCR, and privacy evaluation: not run")

    dataset = TabDiffDataset(
        dataname,
        str(data_dir),
        info,
        isTrain=True,
        y_only=False,
        dequant_dist=config["data"]["dequant_dist"],
        int_dequant_factor=config["data"]["int_dequant_factor"],
    )
    d_numerical = dataset.d_numerical
    categories = np.asarray(dataset.categories)
    print(f"TabDiff train rows available: {len(dataset)}")
    print(f"Numerical dimension: {d_numerical}")
    print(f"Categorical sizes: {categories.tolist()}")

    backbone = UniModMLP(**config["unimodmlp_params"])
    model = Model(backbone, **config["diffusion_params"]["edm_params"])
    diffusion = UnifiedCtimeDiffusion(
        num_classes=categories,
        num_numerical_features=d_numerical,
        denoise_fn=model,
        y_only_model=None,
        **config["diffusion_params"],
        device=device,
    )
    diffusion.to(device)
    diffusion.eval()

    # sample_synthetic() only needs metadata and the inverse transforms.  A
    # minimal metadata object avoids constructing TabMetrics, whose test path
    # would otherwise evaluate density/MLE/C2ST.
    sampling_metadata = SimpleNamespace(info=info, real_data_size=len(dataset))
    trainer = Trainer(
        diffusion,
        train_iter=None,
        dataset=dataset,
        test_dataset=None,
        metrics=sampling_metadata,
        logger=NullLogger(),
        **config["train"]["main"],
        sample_batch_size=config["sample"]["batch_size"],
        num_samples_to_generate=8000,
        model_save_path=None,
        result_save_path=None,
        device=device,
        ckpt_path=str(ckpt_path),
        y_only=False,
    )

    start = time.time()
    synthetic = trainer.sample_synthetic(8000, keep_nan_samples=True, ema=False)
    elapsed = time.time() - start

    output_path.parent.mkdir(parents=True, exist_ok=True)
    synthetic.to_csv(output_path, index=False)
    print(f"Synthetic shape: {synthetic.shape}")
    print(f"Synthetic columns: {synthetic.columns.tolist()}")
    print(f"Saved synthetic dataset: {output_path}")
    print(f"Runner wall time: {elapsed:.6f} seconds")


if __name__ == "__main__":
    main()
