"""Train periodic TabSyn diffusion checkpoints, select on internal validation, sample.

The completed official VAE's final latent and decoder are reused. The official
MLPDiffusion, Model, loss, optimizer, scheduler, and sampler are unchanged.
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import ks_2samp
from torch.utils.data import DataLoader


ROOT = Path(__file__).resolve().parents[1]
OFFICIAL = ROOT / "TabSyn"
NAME = "fraud_detection_tabsyn"
OUT = ROOT / "results/tabsyn/fraud_detection/diffusion_diagnostic_v1"
SYNTHETIC = ROOT / "data/synthetic/fraud_detection/tabsyn_diffusion_selected_1167007.csv"
SNAPSHOTS = (8, 25, 50, 100, 200, 350, 508, 600)
SEED = 42
DIAGNOSTIC_ROWS = 200_000
FULL_ROWS = 1_167_007
BATCH_ROWS = 2_048


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def save(path: Path, data: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def seed_all() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)


def main() -> None:
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1" or torch.cuda.device_count() != 1:
        raise RuntimeError("Expected only idle physical GPU 1")
    if OUT.exists() or SYNTHETIC.exists():
        raise FileExistsError("TabSyn diagnostic outputs already exist")
    OUT.mkdir(parents=True)
    ckpt_dir = OUT / "checkpoints"
    ckpt_dir.mkdir()
    status_path = OUT / "status.json"
    status = {
        "stage": "initializing", "started_at_utc": now(), "gpu_physical": 1,
        "seed": SEED, "snapshots": SNAPSHOTS,
        "validation_selection_rule": "min(relative fraud prevalence error + fraud amt KS)",
        "diagnostic_rows_per_checkpoint": DIAGNOSTIC_ROWS,
        "train_z_sha256": sha256(OFFICIAL / f"tabsyn/vae/ckpt/{NAME}/train_z.npy"),
        "decoder_sha256": sha256(OFFICIAL / f"tabsyn/vae/ckpt/{NAME}/decoder.pt"),
    }
    save(status_path, status)
    try:
        os.chdir(OFFICIAL)
        sys.path.insert(0, str(OFFICIAL))
        from tabsyn.diffusion_utils import sample
        from tabsyn.latent_utils import get_input_generate, get_input_train, recover_data, split_num_cat_target
        from tabsyn.model import MLPDiffusion, Model

        args = type("Args", (), {"dataname": NAME, "device": "cuda:0"})()
        seed_all()
        train_z, _, _, _, _ = get_input_train(args)
        if train_z.shape[0] != 1_050_306:
            raise RuntimeError("Unexpected training latent rows")
        in_dim = train_z.shape[1]
        train_z = (train_z - train_z.mean(0)) / 2
        loader = DataLoader(train_z, batch_size=4096, shuffle=True, num_workers=4)
        model = Model(denoise_fn=MLPDiffusion(in_dim, 1024).to(args.device), hid_dim=in_dim).to(args.device)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=0)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.9, patience=20
        )
        status.update(stage="training", latent_dim=in_dim, training_started_at_utc=now())
        save(status_path, status)
        loss_path = OUT / "training_losses.csv"
        with loss_path.open("x") as handle:
            handle.write("epoch,train_loss,learning_rate\n")
            for epoch in range(1, max(SNAPSHOTS) + 1):
                model.train()
                total_loss = 0.0
                total_rows = 0
                for batch in loader:
                    inputs = batch.float().to(args.device)
                    loss = model(inputs).mean()
                    total_loss += loss.item() * len(inputs)
                    total_rows += len(inputs)
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                train_loss = total_loss / total_rows
                scheduler.step(train_loss)
                handle.write(f"{epoch},{train_loss:.10g},{optimizer.param_groups[0]['lr']:.10g}\n")
                handle.flush()
                if epoch in SNAPSHOTS:
                    path = ckpt_dir / f"model_epoch_{epoch}.pt"
                    torch.save(model.state_dict(), path)
                    status.update(current_epoch=epoch, last_training_loss=train_loss,
                                  last_checkpoint=str(path), updated_at_utc=now())
                    save(status_path, status)
                    print(f"Saved epoch {epoch}: loss={train_loss:.8f}", flush=True)
        del train_z, loader, optimizer, scheduler
        gc.collect()

        status.update(stage="validation_selection", training_completed_at_utc=now())
        save(status_path, status)
        train_z, _, _, _, info, num_inverse, cat_inverse = get_input_generate(args)
        mean = train_z.mean(0).to(args.device)
        del train_z
        validation = pd.read_csv(ROOT / "TabDiff/data/fraud_detection/test.csv", usecols=["amt", "is_fraud"])
        val_fraud = validation.loc[validation.is_fraud == 1, "amt"].to_numpy(dtype=float)
        val_prevalence = float(validation.is_fraud.mean())
        val_fraud_max = float(val_fraud.max())
        candidates = [
            ("original_best_train_loss", OFFICIAL / f"tabsyn/ckpt/{NAME}/model.pt"),
            *((f"epoch_{epoch}", ckpt_dir / f"model_epoch_{epoch}.pt") for epoch in SNAPSHOTS),
        ]
        summary = []
        for label, path in candidates:
            model.load_state_dict(torch.load(path, map_location=args.device))
            model.eval()
            seed_all()  # Common random numbers for checkpoint comparison.
            targets = []
            fraud_amounts = []
            all_amount_sum = 0.0
            written = 0
            while written < DIAGNOSTIC_ROWS:
                count = min(BATCH_ROWS, DIAGNOSTIC_ROWS - written)
                with torch.no_grad():
                    generated = sample(model.denoise_fn_D, count, in_dim, device=args.device)
                    generated = generated * 2 + mean
                syn_num, _, syn_target = split_num_cat_target(
                    generated.float().cpu().numpy(), info, num_inverse, cat_inverse, args.device
                )
                target = np.asarray(syn_target[:, 0], dtype=np.int8)
                amount = np.asarray(syn_num[:, 0], dtype=float)
                targets.append(target)
                fraud_amounts.append(amount[target == 1])
                all_amount_sum += float(amount.sum())
                written += count
            all_targets = np.concatenate(targets)
            fraud_amt = np.concatenate(fraud_amounts)
            prevalence = float(all_targets.mean())
            ks = float(ks_2samp(val_fraud, fraud_amt).statistic) if len(fraud_amt) else 1.0
            relative_error = abs(prevalence / val_prevalence - 1.0)
            row = {
                "candidate": label, "checkpoint": str(path), "checkpoint_sha256": sha256(path),
                "sample_rows": DIAGNOSTIC_ROWS, "fraud_rows": int(all_targets.sum()),
                "fraud_prevalence": prevalence, "validation_fraud_prevalence": val_prevalence,
                "relative_prevalence_error": relative_error, "fraud_amt_ks": ks,
                "fraud_amt_mean": float(fraud_amt.mean()) if len(fraud_amt) else None,
                "fraud_amt_above_validation_max_fraction": (
                    float((fraud_amt > val_fraud_max).mean()) if len(fraud_amt) else None
                ),
                "all_amt_mean": all_amount_sum / DIAGNOSTIC_ROWS,
                "selection_score": relative_error + ks,
            }
            summary.append(row)
            save(OUT / "candidate_summary.json", {"candidates": summary})
            print(f"Diagnostic {label}: {row}", flush=True)
        selected = min(summary, key=lambda x: (x["selection_score"], x["candidate"]))
        status.update(stage="full_sampling", selected=selected, selection_completed_at_utc=now())
        save(status_path, status)

        model.load_state_dict(torch.load(selected["checkpoint"], map_location=args.device))
        model.eval()
        seed_all()
        rename = {int(key): value for key, value in info["idx_name_mapping"].items()}
        partial = SYNTHETIC.with_suffix(".csv.partial")
        if partial.exists():
            raise FileExistsError(partial)
        written = 0
        fraud_count = 0
        with partial.open("x", newline="") as handle:
            while written < FULL_ROWS:
                count = min(BATCH_ROWS, FULL_ROWS - written)
                with torch.no_grad():
                    generated = sample(model.denoise_fn_D, count, in_dim, device=args.device)
                    generated = generated * 2 + mean
                syn_num, syn_cat, syn_target = split_num_cat_target(
                    generated.float().cpu().numpy(), info, num_inverse, cat_inverse, args.device
                )
                frame = recover_data(syn_num, syn_cat, syn_target, info)
                frame.rename(columns=rename, inplace=True)
                fraud_count += int(frame["is_fraud"].sum())
                frame.to_csv(handle, index=False, header=(written == 0))
                written += count
                if written % (BATCH_ROWS * 20) == 0 or written == FULL_ROWS:
                    handle.flush()
                    print(f"Full sample {written}/{FULL_ROWS}", flush=True)
        partial.replace(SYNTHETIC)
        status.update(stage="generation_complete", completed_at_utc=now(),
                      synthetic=str(SYNTHETIC), synthetic_sha256=sha256(SYNTHETIC),
                      sample_rows=written, fraud_rows=fraud_count)
        save(status_path, status)
    except BaseException as exc:
        status.update(stage="failed", error=repr(exc), failed_at_utc=now())
        save(status_path, status)
        raise


if __name__ == "__main__":
    main()
