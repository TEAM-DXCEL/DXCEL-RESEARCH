#!/usr/bin/env python3
"""Split the EXP-008 UCI Default TRTR/TSTR prediction file into the per-model format
used by ``evaluate_fidelity_utility_linkage.py`` (test_row, target, probability, prediction).

Checks, and fails otherwise: the rows follow the test CSV order (labels identical),
and every prediction equals (probability >= threshold).  No values are changed.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-path", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--target-column", default="default payment next month")
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    test_target = pd.read_csv(args.test_path, usecols=[args.target_column])[args.target_column].to_numpy()
    predictions = pd.read_csv(args.predictions)
    if not np.array_equal(predictions["real_test_target"].to_numpy(), test_target):
        raise ValueError("prediction rows are not in test-file order (labels differ)")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for model in ("trtr", "tstr"):
        probability = predictions[f"{model}_fraud_probability"].to_numpy(dtype=float)
        prediction = predictions[f"{model}_prediction"].to_numpy()
        if not np.array_equal(prediction, (probability >= args.threshold).astype(int)):
            raise ValueError(f"{model}: prediction != (probability >= {args.threshold})")
        pd.DataFrame({"test_row": np.arange(len(test_target)), args.target_column: test_target,
                      "probability": probability, "prediction": prediction}).to_csv(
            args.output_dir / f"{model}_test_predictions.csv", index=False)
    print(f"ok: {len(test_target)} rows, {int(test_target.sum())} positives -> {args.output_dir}")


if __name__ == "__main__":
    main()
