#!/usr/bin/env python3
"""Permutation-null excess D of P(X | class) without any Z (EXP-004 post-hoc reference).

Uses the same permutation machinery as ``evaluate_amount_fraud_structure.py``
so the values are directly comparable with the per-Z screening subgroups.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from evaluate_amount_fraud_structure import (  # noqa: E402
    GROUPS, PERMUTATION_CHUNK, log, permutation_null_chunk, permutation_summary, run_parallel,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real-path", type=Path, required=True)
    parser.add_argument("--synthetic-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--columns", nargs="+", required=True, help="Numerical X columns.")
    parser.add_argument("--target-column", default="is_fraud")
    parser.add_argument("--n-permutations", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    columns = [*args.columns, args.target_column]
    real = pd.read_csv(args.real_path, usecols=columns)
    synthetic = pd.read_csv(args.synthetic_path, usecols=columns)
    keys = [(x, target, group) for x in args.columns for target, group in GROUPS]
    tasks, owners = [], []
    for key_index, ((x, target, _), key_seed) in enumerate(zip(keys, np.random.SeedSequence(args.seed).spawn(len(keys)))):
        real_values = real.loc[real[args.target_column] == target, x].to_numpy(dtype=float)
        synthetic_values = synthetic.loc[synthetic[args.target_column] == target, x].to_numpy(dtype=float)
        sizes = [PERMUTATION_CHUNK] * (args.n_permutations // PERMUTATION_CHUNK)
        if args.n_permutations % PERMUTATION_CHUNK:
            sizes.append(args.n_permutations % PERMUTATION_CHUNK)
        for size, chunk_seed in zip(sizes, key_seed.spawn(len(sizes))):
            tasks.append((real_values, synthetic_values, size, chunk_seed))
            owners.append(key_index)
    log(f"No-Z permutation null: {len(keys)} groups × {args.n_permutations} permutations, n_jobs={args.n_jobs}")
    chunks = run_parallel(permutation_null_chunk, tasks, args.n_jobs)

    rows = []
    for key_index, (x, target, group) in enumerate(keys):
        real_values, synthetic_values = next(task[:2] for task, owner in zip(tasks, owners) if owner == key_index)
        null = np.concatenate([chunk for owner, chunk in zip(owners, chunks) if owner == key_index])
        rows.append({"x": x, "group": group, "is_fraud": target, "real_n": len(real_values),
                     "synthetic_n": len(synthetic_values),
                     **permutation_summary(real_values, synthetic_values, null)})
    result = pd.DataFrame(rows)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_dir / "no_z_excess_d.csv", index=False)
    metadata = {
        "purpose": "Post-hoc reference for EXP-004: excess D of P(X | class) with no Z conditioning",
        "real_path": str(args.real_path.resolve()), "synthetic_path": str(args.synthetic_path.resolve()),
        "columns": args.columns, "n_permutations": args.n_permutations, "permutation_chunk": PERMUTATION_CHUNK,
        "seed": args.seed, "seed_derivation": "SeedSequence(seed).spawn per (X, group), then per chunk",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (output_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(result.to_string(index=False, float_format=lambda value: f"{value:.4g}"))


if __name__ == "__main__":
    main()
