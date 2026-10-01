"""Sample the official TabSyn fraud checkpoint in bounded batches.

The upstream sampler always requests the VAE training row count in one
allocation. This experiment needs the full Real Train row count instead.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
OFFICIAL = ROOT / "TabSyn"
DATASET = "fraud_detection_tabsyn"
ROWS = 1_167_007
BATCH_ROWS = 2_048


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataname", required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument("--mode", required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--save_path", type=Path, required=True)
    args = parser.parse_args(argv)
    if (args.dataname, args.method, args.mode, args.gpu) != (DATASET, "tabsyn", "sample", 0):
        raise ValueError("Unexpected TabSyn fraud sampling configuration")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1" or torch.cuda.device_count() != 1:
        raise RuntimeError("Fraud TabSyn sampling requires only physical GPU 1")
    if args.save_path.exists():
        raise FileExistsError(args.save_path)
    partial = args.save_path.with_suffix(args.save_path.suffix + ".partial")
    if partial.exists():
        raise FileExistsError(partial)

    os.chdir(OFFICIAL)
    sys.path.insert(0, str(OFFICIAL))
    from tabsyn.diffusion_utils import sample
    from tabsyn.latent_utils import get_input_generate, recover_data, split_num_cat_target
    from tabsyn.model import MLPDiffusion, Model

    args.device = "cuda:0"
    train_z, _, _, ckpt_path, info, num_inverse, cat_inverse = get_input_generate(args)
    if train_z.shape[0] != 1_050_306:
        raise RuntimeError(f"Unexpected VAE latent count: {train_z.shape[0]}")
    in_dim = train_z.shape[1]
    mean = train_z.mean(0).to(args.device)
    del train_z
    model = Model(denoise_fn=MLPDiffusion(in_dim, 1024).to(args.device), hid_dim=in_dim).to(args.device)
    model.load_state_dict(torch.load(f"{ckpt_path}/model.pt", map_location=args.device))
    model.eval()
    rename = {int(key): value for key, value in info["idx_name_mapping"].items()}
    written = 0
    with partial.open("w", newline="") as handle:
        while written < ROWS:
            count = min(BATCH_ROWS, ROWS - written)
            generated = sample(model.denoise_fn_D, count, in_dim, device=args.device)
            generated = generated * 2 + mean
            values = generated.float().cpu().numpy()
            del generated
            if not np.isfinite(values).all():
                raise RuntimeError(f"Nonfinite TabSyn latent sample at row {written}")
            syn_num, syn_cat, syn_target = split_num_cat_target(
                values, info, num_inverse, cat_inverse, args.device
            )
            frame = recover_data(syn_num, syn_cat, syn_target, info)
            frame.rename(columns=rename, inplace=True)
            frame.to_csv(handle, index=False, header=(written == 0))
            written += count
            if written % (BATCH_ROWS * 20) == 0 or written == ROWS:
                handle.flush()
                print(f"TabSyn sampled {written}/{ROWS} rows", flush=True)
    partial.replace(args.save_path)
    print(f"Saving sampled data to {args.save_path}", flush=True)


if __name__ == "__main__":
    main()
