"""Compare selected joint and class-conditional fidelity on Default generators.

Run with the tabpc environment. This is an exploratory follow-up: the column
combinations were selected after the original model evaluations. Quantile bin
boundaries come only from the shared Real Train and are reused for every model.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.stats import ks_2samp, wasserstein_distance


ROOT = Path(__file__).resolve().parents[1]
REAL_PATH = ROOT / "data/processed/default_credit/train.csv"
SYNTHETIC_PATHS = {
    "TabDiff": ROOT / "data/synthetic/default_credit/tabdiff_main_24300.csv",
    "TabPC": ROOT / "data/synthetic/default_credit/tabpc_main_best_24300.csv",
    "TabSyn": ROOT / "data/synthetic/default_credit/tabsyn_main_24300.csv",
}
OUT = ROOT / "results/fidelity/default_credit/comparison_extension"
TARGET = "default payment next month"
NUMERIC_COLUMNS = ("LIMIT_BAL", "BILL_AMT1", "BILL_AMT2", "PAY_AMT1")
CONDITIONAL_NUMERIC_COLUMNS = ("LIMIT_BAL", "BILL_AMT1", "PAY_AMT1")
PAIR_COLUMNS = (
    ("PAY_0", TARGET),
    ("LIMIT_BAL_bin", "PAY_0"),
    ("PAY_AMT1_bin", "PAY_0"),
    ("BILL_AMT1_bin", "BILL_AMT2_bin"),
)
TRIPLE_COLUMNS = ("PAY_0", "BILL_AMT1_bin", "PAY_AMT1_bin")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def quantile_edges(values: pd.Series) -> list[float]:
    cuts = np.quantile(values.to_numpy(float), [0.2, 0.4, 0.6, 0.8])
    inside = sorted(set(float(x) for x in cuts if values.min() < x < values.max()))
    return [-float("inf"), *inside, float("inf")]


def prepare(raw: pd.DataFrame, edges: dict[str, list[float]]) -> pd.DataFrame:
    frame = raw.copy()
    for column, boundaries in edges.items():
        binned = pd.cut(frame[column], boundaries, labels=False, include_lowest=True)
        if binned.isna().any():
            raise ValueError(f"Missing bin assignment: {column}")
        frame[f"{column}_bin"] = binned.astype(int)
    return frame


def distribution(frame: pd.DataFrame, columns: tuple[str, ...]) -> pd.Series:
    return frame.groupby(list(columns), dropna=False).size()


def joint_comparison(
    real: pd.DataFrame, synthetic: pd.DataFrame, columns: tuple[str, ...], model: str
) -> tuple[dict, list[dict]]:
    real_counts = distribution(real, columns)
    synthetic_counts = distribution(synthetic, columns)
    keys = real_counts.index.union(synthetic_counts.index)
    a = real_counts.reindex(keys, fill_value=0)
    b = synthetic_counts.reindex(keys, fill_value=0)
    p = a / len(real)
    q = b / len(synthetic)
    gaps = (p - q).abs()
    name = " × ".join(columns)
    rows = [
        {
            "model": model,
            "combination": name,
            **{column: value for column, value in zip(columns, key if isinstance(key, tuple) else (key,))},
            "real_n": int(a.loc[key]),
            "synthetic_n": int(b.loc[key]),
            "real_share": float(p.loc[key]),
            "synthetic_share": float(q.loc[key]),
            "absolute_share_gap": float(gaps.loc[key]),
        }
        for key in keys
    ]
    result = {
        "model": model,
        "combination": name,
        "dimensions": len(columns),
        "tvd": float(gaps.sum() / 2),
        "max_cell_share_gap": float(gaps.max()),
        "n_cells": len(keys),
        "real_rows": len(real),
        "synthetic_rows": len(synthetic),
    }
    return result, rows


def conditional_comparisons(real: pd.DataFrame, synthetic: pd.DataFrame, model: str):
    numerical = []
    categorical = []
    for target_value in (0, 1):
        a = real.loc[real[TARGET] == target_value]
        b = synthetic.loc[synthetic[TARGET] == target_value]
        if len(a) == 0 or len(b) == 0:
            raise ValueError(f"Empty target group: {model}, {target_value}")
        for column in CONDITIONAL_NUMERIC_COLUMNS:
            numerical.append(
                {
                    "model": model,
                    "target_value": target_value,
                    "column": column,
                    "real_n": len(a),
                    "synthetic_n": len(b),
                    "ks_distance": float(ks_2samp(a[column], b[column]).statistic),
                    "wasserstein": float(wasserstein_distance(a[column], b[column])),
                }
            )
        keys = sorted(set(a["PAY_0"]) | set(b["PAY_0"]))
        p = a["PAY_0"].value_counts(normalize=True).reindex(keys, fill_value=0)
        q = b["PAY_0"].value_counts(normalize=True).reindex(keys, fill_value=0)
        categorical.append(
            {
                "model": model,
                "target_value": target_value,
                "column": "PAY_0",
                "real_n": len(a),
                "synthetic_n": len(b),
                "tvd": float((p - q).abs().sum() / 2),
                "jsd_bits": float(jensenshannon(p, q, base=2) ** 2),
            }
        )
    return numerical, categorical


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    real_raw = pd.read_csv(REAL_PATH)
    edges = {column: quantile_edges(real_raw[column]) for column in NUMERIC_COLUMNS}
    real = prepare(real_raw, edges)
    pair_results = []
    triple_results = []
    cell_rows = []
    numeric_results = []
    categorical_results = []
    inputs = {"Real Train": {"path": str(REAL_PATH), "sha256": sha256(REAL_PATH)}}
    for model, path in SYNTHETIC_PATHS.items():
        synthetic_raw = pd.read_csv(path)
        if list(real_raw.columns) != list(synthetic_raw.columns):
            raise ValueError(f"Column mismatch: {model}")
        if len(real_raw) != len(synthetic_raw):
            raise ValueError(f"Row count mismatch: {model}")
        synthetic = prepare(synthetic_raw, edges)
        inputs[model] = {"path": str(path), "sha256": sha256(path)}
        for columns in PAIR_COLUMNS:
            result, cells = joint_comparison(real, synthetic, columns, model)
            pair_results.append(result)
            cell_rows.extend(cells)
        result, cells = joint_comparison(real, synthetic, TRIPLE_COLUMNS, model)
        triple_results.append(result)
        cell_rows.extend(cells)
        numerical, categorical = conditional_comparisons(real, synthetic, model)
        numeric_results.extend(numerical)
        categorical_results.extend(categorical)
    pd.DataFrame(pair_results).to_csv(OUT / "pairwise_tvd.csv", index=False)
    pd.DataFrame(triple_results).to_csv(OUT / "higher_order_tvd.csv", index=False)
    pd.DataFrame(cell_rows).to_csv(OUT / "joint_cell_gaps.csv", index=False)
    pd.DataFrame(numeric_results).to_csv(OUT / "conditional_numeric.csv", index=False)
    pd.DataFrame(categorical_results).to_csv(OUT / "conditional_categorical.csv", index=False)
    metadata = {
        "status": "exploratory_posthoc",
        "inputs": inputs,
        "target": TARGET,
        "numeric_quantile_edges_from_real_train": {
            key: ["-inf" if x == -float("inf") else "inf" if x == float("inf") else x for x in value]
            for key, value in edges.items()
        },
        "binning": "real_train quintile cut points; duplicate cut points removed; outer edges are infinite",
        "pair_columns": PAIR_COLUMNS,
        "triple_columns": TRIPLE_COLUMNS,
        "conditional_numeric_columns": CONDITIONAL_NUMERIC_COLUMNS,
        "conditional_categorical_column": "PAY_0",
        "joint_tvd": "0.5 * sum over union of joint cells of absolute(real share - synthetic share)",
        "conditional_reference": "within each target group; compare subgroup distributions and report both subgroup counts",
        "uncertainty": "descriptive point estimates; no confidence intervals or held-out query selection",
    }
    (OUT / "run_metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n")
    print(pd.DataFrame(pair_results).to_string(index=False))
    print(pd.DataFrame(triple_results).to_string(index=False))
    print(pd.DataFrame(numeric_results).to_string(index=False))
    print(pd.DataFrame(categorical_results).to_string(index=False))


if __name__ == "__main__":
    main()
