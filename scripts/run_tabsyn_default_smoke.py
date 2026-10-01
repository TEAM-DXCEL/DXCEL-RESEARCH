"""Short integration smoke test using unmodified official TabSyn components.

This is deliberately NOT official full training. The official entrypoints
hard-code 4000 VAE and 10001 diffusion epochs, so this harness performs two
VAE optimizer steps and two diffusion optimizer steps with the same classes,
losses, optimizer settings, and sampling/inverse-transform functions.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch


ROOT = Path(__file__).resolve().parents[1]
OFFICIAL = ROOT / "TabSyn"
sys.path.insert(0, str(OFFICIAL))

from tabsyn.diffusion_utils import sample  # noqa: E402
from tabsyn.latent_utils import recover_data, split_num_cat_target  # noqa: E402
from tabsyn.model import MLPDiffusion, Model  # noqa: E402
from tabsyn.vae.main import compute_loss  # noqa: E402
from tabsyn.vae.model import Decoder_model, Encoder_model, Model_VAE  # noqa: E402
from utils_train import preprocess  # noqa: E402


NAME = "default_credit_tabsyn"
DATA_DIR = OFFICIAL / "data" / NAME
OUT = ROOT / "results/tabsyn/default_credit/smoke"
SCHEMA = ROOT / "data/processed/default_credit/tabpc_schema.json"
SEED = 42


def main():
    started = time.monotonic()
    os.chdir(OFFICIAL)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; smoke requires one GPU")
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)

    info = json.loads((DATA_DIR / "info.json").read_text())
    schema = json.loads(SCHEMA.read_text())
    x_num, x_cat, categories, d_numerical, num_inverse, cat_inverse = preprocess(
        str(DATA_DIR), task_type=info["task_type"], inverse=True
    )
    assert x_num[0].shape == (24300, 14)
    assert x_num[1].shape == (2700, 14)
    assert x_cat[0].shape == (24300, 10)
    assert x_cat[1].shape == (2700, 10)

    x_num_train = torch.tensor(x_num[0][:512], dtype=torch.float32, device=device)
    x_cat_train = torch.tensor(x_cat[0][:512], dtype=torch.long, device=device)
    vae = Model_VAE(2, d_numerical, categories, 4, n_head=1, factor=32, bias=True).to(device)
    vae_params = sum(p.numel() for p in vae.parameters())
    vae_optim = torch.optim.Adam(vae.parameters(), lr=1e-3, weight_decay=0)
    vae_losses = []
    for batch_start in (0, 256):
        batch_num = x_num_train[batch_start : batch_start + 256]
        batch_cat = x_cat_train[batch_start : batch_start + 256]
        vae.train()
        vae_optim.zero_grad()
        recon_num, recon_cat, mu, logvar = vae(batch_num, batch_cat)
        mse, ce, kld, _ = compute_loss(batch_num, batch_cat, recon_num, recon_cat, mu, logvar)
        loss = mse + ce + 1e-2 * kld
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite VAE loss")
        loss.backward()
        vae_optim.step()
        vae_losses.append(float(loss.detach().cpu()))

    vae.eval()
    encoder = Encoder_model(2, d_numerical, categories, 4, n_head=1, factor=32).to(device)
    decoder = Decoder_model(2, d_numerical, categories, 4, n_head=1, factor=32)
    encoder.load_weights(vae)
    decoder.load_weights(vae)
    encoder.eval()
    decoder.eval()
    with torch.no_grad():
        train_z = encoder(x_num_train, x_cat_train).detach().cpu()
    assert train_z.ndim == 3 and train_z.shape[0] == 512
    token_dim = train_z.shape[-1]
    train_z = train_z[:, 1:, :].reshape(512, -1)
    mean = train_z.mean(0)
    normalized_z = (train_z - mean) / 2

    in_dim = normalized_z.shape[1]
    denoise = MLPDiffusion(in_dim, 1024).to(device)
    diffusion = Model(denoise_fn=denoise, hid_dim=in_dim).to(device)
    diffusion_params = sum(p.numel() for p in diffusion.parameters())
    diffusion_optim = torch.optim.Adam(diffusion.parameters(), lr=1e-3, weight_decay=0)
    diffusion_losses = []
    for batch_start in (0, 256):
        batch = normalized_z[batch_start : batch_start + 256].to(device)
        diffusion.train()
        diffusion_optim.zero_grad()
        loss = diffusion(batch).mean()
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite diffusion loss")
        loss.backward()
        diffusion_optim.step()
        diffusion_losses.append(float(loss.detach().cpu()))

    OUT.mkdir(parents=True, exist_ok=True)
    # Smoke-only checkpoints are separated from the official full-training paths.
    vae_path = OUT / "vae_smoke.pt"
    diffusion_path = OUT / "diffusion_smoke.pt"
    torch.save(vae.state_dict(), vae_path)
    torch.save(diffusion.state_dict(), diffusion_path)
    assert vae_path.is_file() and diffusion_path.is_file()

    diffusion.eval()
    with torch.no_grad():
        sampled = sample(diffusion.denoise_fn_D, 100, in_dim, device=str(device))
        sampled = sampled * 2 + mean.to(device)
    info["pre_decoder"] = decoder
    info["token_dim"] = token_dim
    syn_num, syn_cat, syn_target = split_num_cat_target(
        sampled.float().cpu().numpy(), info, num_inverse, cat_inverse, str(device)
    )
    synthetic = recover_data(syn_num, syn_cat, syn_target, info)
    synthetic.rename(columns={int(k): v for k, v in info["idx_name_mapping"].items()}, inplace=True)
    assert synthetic.shape == (100, 24)
    assert list(synthetic.columns) == schema["column_order"]
    assert not synthetic.isna().any().any()
    assert np.isfinite(synthetic[schema["numerical_columns"]].to_numpy(dtype=float)).all()
    assert set(synthetic[schema["target_column"]].unique()).issubset({0, 1})
    for col in schema["categorical_columns"]:
        known = set(pd.read_csv(DATA_DIR / "train.csv", usecols=[col])[col].unique())
        assert set(synthetic[col].unique()).issubset(known), col
    sample_path = OUT / "synthetic_smoke_100.csv"
    synthetic.to_csv(sample_path, index=False)

    report = {
        "status": "PASS",
        "purpose": "integration smoke only; not full training or final synthetic data",
        "source_modified": False,
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "visible_gpu": torch.cuda.get_device_name(0),
        "seed": SEED,
        "preprocess_train_num": list(x_num[0].shape),
        "preprocess_train_cat_plus_target": list(x_cat[0].shape),
        "category_cardinalities_with_target": categories,
        "vae_params": vae_params,
        "diffusion_params": diffusion_params,
        "vae_losses_two_steps": vae_losses,
        "diffusion_losses_two_steps": diffusion_losses,
        "vae_checkpoint": str(vae_path),
        "diffusion_checkpoint": str(diffusion_path),
        "synthetic_sample": str(sample_path),
        "synthetic_shape": list(synthetic.shape),
        "synthetic_target_counts": {str(k): int(v) for k, v in synthetic[schema["target_column"]].value_counts().sort_index().items()},
        "elapsed_seconds": time.monotonic() - started,
    }
    (OUT / "smoke_result.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
