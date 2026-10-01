"""Run an unmodified official main.py with a process-level seed of 42."""

import os
import random
import runpy
import sys

import numpy as np
import torch


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("usage: seeded_official_main.py PATH_TO_MAIN [official args...]")
    source = os.path.abspath(sys.argv[1])
    sys.path.insert(0, os.path.dirname(source))
    sys.argv = [source, *sys.argv[2:]]
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    if ("--dataname" in sys.argv and
            sys.argv[sys.argv.index("--dataname") + 1] == "fraud_detection_tabsyn" and
            "--mode" in sys.argv and sys.argv[sys.argv.index("--mode") + 1] == "sample" and
            "--method" in sys.argv and sys.argv[sys.argv.index("--method") + 1] == "tabsyn"):
        from sample_tabsyn_fraud import main as sample_fraud
        sample_fraud(sys.argv[1:])
        raise SystemExit(0)
    runpy.run_path(source, run_name="__main__")
