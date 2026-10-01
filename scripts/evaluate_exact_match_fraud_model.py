"""Count exact synthetic matches to the fixed fraud generator training rows."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
NUMERICAL = ["amt", "lat", "long", "city_pop", "merch_lat", "merch_long", "age"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--synthetic-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    real = pd.read_csv(ROOT / "TabDiff/data/fraud_detection/train.csv")
    synthetic = pd.read_csv(args.synthetic_path)
    if real.columns.tolist() != synthetic.columns.tolist():
        raise RuntimeError("Exact match schemas differ")
    for frame in (real, synthetic):
        frame[NUMERICAL] = frame[NUMERICAL].astype(np.float32)
    real_hash = pd.util.hash_pandas_object(real, index=False).to_numpy()
    syn_hash = pd.util.hash_pandas_object(synthetic, index=False).to_numpy()
    candidates = synthetic.loc[np.isin(syn_hash, real_hash)]
    real_candidates = real.loc[np.isin(real_hash, syn_hash)].drop_duplicates()
    # Verify all candidate columns to rule out hash collisions.
    matches = candidates.merge(real_candidates, on=real.columns.tolist(), how="inner")
    result = {
        "real_rows": len(real), "synthetic_rows": len(synthetic),
        "synthetic_internal_duplicate_excess": int(synthetic.duplicated().sum()),
        "synthetic_rows_matching_real_train": int(len(matches)),
        "numeric_normalization": "float32, same as generator input arrays",
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
