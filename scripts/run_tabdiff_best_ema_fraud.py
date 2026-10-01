"""Run the existing TabDiff sampler with the official default best EMA checkpoint.

Outputs are isolated from the original non-EMA experiment.
"""

import random

import numpy as np
import torch

import generate_tabdiff_fraud_detection as run


if __name__ == "__main__":
    run.MODEL_CKPT = (
        run.TABDIFF_ROOT / "tabdiff/ckpt/fraud_detection/fraud_detection_baseline"
        / "best_ema_model_2.3245_4456.pt"
    )
    run.EMA_CKPT = run.MODEL_CKPT
    run.OUTPUT_PATH = (
        run.PROJECT_ROOT / "data/synthetic/fraud_detection/tabdiff_best_ema_1167007.csv"
    )
    run.OUTPUT_DIR = run.PROJECT_ROOT / "results/tabdiff/fraud_detection/best_ema_sampling"
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    run.main()
