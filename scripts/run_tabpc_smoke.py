"""Project-side launcher for the official TabPC smoke test."""
from __future__ import annotations

import sys
import types

TABPC_ROOT = "/home/youngseok3/Dxcel/TabPC"
if TABPC_ROOT not in sys.path:
    sys.path.insert(0, TABPC_ROOT)

# Official README documents these values for the legacy W&B import. W&B stays disabled.
private_constants = types.ModuleType("src.private_constants")
private_constants.ENTITY = "placeholder"
private_constants.PROJECT = "TabPC"
sys.modules["src.private_constants"] = private_constants

from train_scripts.pc_sota import main  # noqa: E402


if __name__ == "__main__":
    main(
        [
            "/home/youngseok3/Dxcel/data/processed/default_credit/tabpc_smoke_pool.csv"
        ],
        target_folder="artifacts/default_credit_smoke",
        seed=42,
    )
