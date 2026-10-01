#!/usr/bin/env python3
"""Combine per-combination conditional-fidelity runs into one screening table (EXP-004).

Each run is an output directory of ``evaluate_amount_fraud_structure.py`` made
with ``--z-column`` and ``--n-permutations``.  Every subgroup of every run is
kept in ``screening_all_subgroups.csv``.  The primary summary uses only the
normal / fraud subgroups whose ``sample_status`` is ``ok`` (Real and Synthetic
n >= the run's ``--min-subgroup-n``).  BH-FDR for the primary family is
computed per group across all combinations together.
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

from evaluate_amount_fraud_structure import bh_adjust  # noqa: E402


PRIMARY_GROUPS = ("normal", "fraud")
FDR_LEVEL = 0.05


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", nargs=4, action="append", required=True,
                        metavar=("ID", "X", "Z", "DIR"),
                        help="Pre-registered combination: id, X column, Z column, run output directory.")
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def load_run(combo_id: str, x: str, z: str, run_dir: Path) -> pd.DataFrame:
    metadata = json.loads((run_dir / "run_metadata.json").read_text(encoding="utf-8"))
    if (metadata.get("amount_column"), metadata.get("z_column")) != (x, z):
        raise ValueError(f"{run_dir}: metadata X/Z {metadata.get('amount_column')}/{metadata.get('z_column')} != {x}/{z}")
    if not metadata.get("n_permutations"):
        raise ValueError(f"{run_dir}: run has no permutation null")
    frame = pd.read_csv(run_dir / "z_amount_conditional.csv").rename(columns={z: "z_value"})
    frame.insert(0, "combo_id", combo_id)
    frame.insert(1, "x", x)
    frame.insert(2, "z", z)
    frame["z_value"] = frame["z_value"].astype(str)
    frame["primary"] = frame["group"].isin(PRIMARY_GROUPS) & (frame["sample_status"] == "ok")
    frame["min_subgroup_n"] = metadata["min_subgroup_n"]
    frame["n_permutations_run"] = metadata["n_permutations"]
    return frame


def weighted_mean(values: pd.Series, weights: pd.Series) -> float:
    return float(np.average(values, weights=weights)) if len(values) else np.nan


def summarise(subgroups: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (combo_id, x, z, group), frame in subgroups[subgroups["group"].isin(PRIMARY_GROUPS)].groupby(
            ["combo_id", "x", "z", "group"], sort=False):
        primary = frame[frame["primary"]]
        rows.append({
            "combo_id": combo_id, "x": x, "z": z, "group": group,
            "n_subgroups": len(frame), "n_primary": len(primary),
            "median_excess_d": primary["excess_d"].median(),
            "weighted_mean_excess_d": weighted_mean(primary["excess_d"], primary["real_n"]),
            "min_excess_d": primary["excess_d"].min(), "max_excess_d": primary["excess_d"].max(),
            "median_ks_distance": primary["ks_distance"].median(),
            "median_null_d_mean": primary["null_d_mean"].median(),
            "n_bh_primary_significant": int((primary["p_bh_primary"] < FDR_LEVEL).sum()),
            "share_bh_primary_significant": (primary["p_bh_primary"] < FDR_LEVEL).mean() if len(primary) else np.nan,
            "median_ks_complement_reference": primary["ks_complement"].median(),
            "min_real_n_primary": primary["real_n"].min(),
        })
    return pd.DataFrame(rows)


def contrast(summary: pd.DataFrame) -> pd.DataFrame:
    wide = summary.pivot(index=["combo_id", "x", "z"], columns="group", values="median_excess_d")
    result = wide.rename(columns={"normal": "normal_median_excess_d", "fraud": "fraud_median_excess_d"}).reset_index()
    result["fraud_minus_normal"] = result["fraud_median_excess_d"] - result["normal_median_excess_d"]
    order = {combo_id: index for index, combo_id in enumerate(summary["combo_id"].drop_duplicates())}
    return result.sort_values("combo_id", key=lambda column: column.map(order), ignore_index=True)


def write_report(output_dir: Path, summary: pd.DataFrame, contrasts: pd.DataFrame, subgroups: pd.DataFrame) -> None:
    fraud = subgroups[(subgroups["group"] == "fraud")].sort_values(["combo_id", "excess_d"], ascending=[True, False])
    fraud_columns = ["combo_id", "x", "z", "z_value", "real_n", "synthetic_n", "primary", "ks_distance",
                     "null_d_mean", "excess_d", "p_perm", "p_bh_primary", "ks_complement"]
    report = f"""# Conditional fidelity screening (EXP-004)

Primary subgroups: normal / fraud groups with Real and Synthetic n >= min_subgroup_n. All subgroups are in `screening_all_subgroups.csv`.
excess D = observed KS D − mean permutation-null D (Real/Synthetic sizes kept). p_bh_primary = BH-FDR over primary subgroups, per group, across all combinations.

## Fraud − Normal contrast of median excess D

{contrasts.to_markdown(index=False, floatfmt='.4f')}

## Summary per combination × group

{summary.to_markdown(index=False, floatfmt='.4f')}

## All fraud subgroups (primary and non-primary)

{fraud[fraud_columns].to_markdown(index=False, floatfmt='.4g')}
"""
    (output_dir / "README.md").write_text(report, encoding="utf-8")


def main() -> None:
    args = parse_args()
    runs = [(combo_id, x, z, Path(run_dir).resolve()) for combo_id, x, z, run_dir in args.run]
    subgroups = pd.concat([load_run(*run) for run in runs], ignore_index=True)
    subgroups["p_bh_primary"] = np.nan
    for group in PRIMARY_GROUPS:
        family = subgroups["primary"] & (subgroups["group"] == group)
        subgroups.loc[family, "p_bh_primary"] = bh_adjust(subgroups.loc[family, "p_perm"])

    summary = summarise(subgroups)
    contrasts = contrast(summary)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    subgroups.to_csv(output_dir / "screening_all_subgroups.csv", index=False)
    summary.to_csv(output_dir / "screening_summary.csv", index=False)
    contrasts.to_csv(output_dir / "screening_contrast.csv", index=False)
    write_report(output_dir, summary, contrasts, subgroups)
    metadata = {
        "runs": [{"combo_id": c, "x": x, "z": z, "dir": str(d)} for c, x, z, d in runs],
        "primary_definition": "group in (normal, fraud) and sample_status == ok",
        "primary_summary": "median excess D (main); Real-n-weighted mean excess D; share of BH-significant subgroups",
        "bh_primary_family": "primary subgroups of all combinations, separately for normal and fraud",
        "fdr_level": FDR_LEVEL,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (output_dir / "run_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(contrasts.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"OUTPUT_DIR: {output_dir}")


if __name__ == "__main__":
    main()
