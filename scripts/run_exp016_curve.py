"""EXP-016 driver: fidelity-utility-privacy curve for the UCI Default TabDiff model.

Stages (each is idempotent and never overwrites an existing output):
  sample     A axis: non-EMA model_{2000,4000,6000,8000}.pt and the best-EMA reference,
             sampling seeds 42/43/44, 24,300 rows each; B pool: 48,600 rows from best EMA (seed 42)
  filter     B axis: drop the q% of pool rows closest to Real Train (mixed DCR), keep the
             first 24,300 survivors in generation order, q in {0, 5, 10, 25, 50}
  evaluate   unchanged fidelity / utility / privacy evaluation + EXP-013 class-wise privacy per point
  aggregate  one row per point -> curve_points.csv

All heavy imports happen once per process because process start-up is slow on this NFS home.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CKPT = ROOT / "TabDiff/tabdiff/ckpt/default_credit_main/default_credit_main_baseline"
DATANAME = "default_credit_main"
SYN = ROOT / "data/synthetic/default_credit/curve"
OUT = ROOT / "results/curve/default_credit/tabdiff"
SCHEMA = json.loads((ROOT / "data/processed/default_credit/tabpc_schema.json").read_text())
TRAIN = ROOT / "data/processed/default_credit/train.csv"
ROWS = 24_300
CHECKPOINTS = {"2000": "model_2000.pt", "4000": "model_4000.pt", "6000": "model_6000.pt",
               "8000": "model_8000.pt", "best": "best_ema_model_1.6069_6301.pt"}
SEEDS = [42, 43, 44]
POOL = SYN / "pool_best_s42_48600.csv"
POOL_ROWS, POOL_SEED = 48_600, 42
FILTER_Q = [0, 5, 10, 25, 50]
TABDIFF_CAVEAT = ("Official TabDiff optimizer uses Train 24300; fixed Validation 2700 is its internal test for "
                  "diagnostics, not External Real Test. Re-sampled from a saved checkpoint for EXP-016.")


def module(filename: str):
    path = ROOT / "scripts" / filename
    spec = importlib.util.spec_from_file_location(path.stem, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def points() -> dict[str, dict]:
    """Every curve point: name -> axis, knob value, sampling seed, synthetic CSV."""
    result = {}
    for tag in CHECKPOINTS:
        for seed in SEEDS:
            name = f"A-{tag}-s{seed}"
            result[name] = {"axis": "A", "knob": tag, "seed": seed, "path": SYN / f"{name}.csv"}
    for q in FILTER_Q:
        name = f"B-q{q:02d}"
        result[name] = {"axis": "B", "knob": q, "seed": POOL_SEED, "path": SYN / f"{name}.csv"}
    return result


def stage_sample() -> None:
    sampler = module("sample_tabdiff_checkpoint.py")
    jobs = [(CKPT / CHECKPOINTS[p["knob"]], ROWS, p["seed"], p["path"]) for p in points().values() if p["axis"] == "A"]
    jobs.append((CKPT / CHECKPOINTS["best"], POOL_ROWS, POOL_SEED, POOL))
    for checkpoint, rows, seed, path in jobs:
        if path.exists():
            print(f"skip existing {path.name}", flush=True)
            continue
        sampler.sample(DATANAME, checkpoint, rows, seed, path)


def integrity(frame: pd.DataFrame, real: pd.DataFrame, rows: int) -> dict:
    """Same checks as run_default_generator_suite.integrity, for an arbitrary row count."""
    nums, cats, target = SCHEMA["numerical_columns"], SCHEMA["categorical_columns"], SCHEMA["target_column"]
    result = {"shape": list(frame.shape), "columns_ok": frame.columns.tolist() == SCHEMA["column_order"],
              "nan_cells": int(frame.isna().sum().sum()),
              "infinite_numeric_cells": int(np.isinf(frame[nums].to_numpy(float)).sum()),
              "invalid_categories": {c: int((~frame[c].isin(real[c].unique())).sum()) for c in cats},
              "invalid_target_count": int((~frame[target].isin([0, 1])).sum()),
              "target_prevalence": float((frame[target] == 1).mean()),
              "internal_duplicate_excess": int(frame.duplicated().sum())}
    result["valid"] = bool(result["shape"] == [rows, len(SCHEMA["column_order"])] and result["columns_ok"]
                           and not result["nan_cells"] and not result["infinite_numeric_cells"]
                           and not result["invalid_target_count"])
    return result


def stage_filter() -> None:
    priv = module("evaluate_tabpc_default_privacy.py")
    real, pool = pd.read_csv(TRAIN), pd.read_csv(POOL)
    check = integrity(pool, real, POOL_ROWS)
    if not check["valid"]:
        raise ValueError(f"pool is invalid, no filtering performed: {check}")
    numerical, target = SCHEMA["numerical_columns"], SCHEMA["target_column"]
    categorical = SCHEMA["categorical_columns"] + [target]
    distance_path = OUT / "filter/pool_dcr_to_train.csv"
    distance_path.parent.mkdir(parents=True, exist_ok=True)
    if distance_path.exists():
        distance = pd.read_csv(distance_path)["dcr_to_train"].to_numpy()
    else:
        distance = priv.min_mixed_dcr(pool, real, numerical, categorical)
        pd.DataFrame({"pool_row": np.arange(len(pool)), "target": pool[target].to_numpy(dtype=int),
                      "dcr_to_train": distance}).to_csv(distance_path, index=False)
    order = np.argsort(distance, kind="stable")  # ties broken by generation order
    rows = []
    for q in FILTER_Q:
        path = SYN / f"B-q{q:02d}.csv"
        removed = order[: POOL_ROWS * q // 100]
        keep = np.ones(POOL_ROWS, dtype=bool)
        keep[removed] = False
        kept = pool.loc[keep].iloc[:ROWS]
        if len(kept) != ROWS:
            raise RuntimeError(f"q={q}: only {len(kept)} rows survive")
        rows.append({"q_percent": q, "removed_rows": len(removed),
                     "threshold_dcr": float(distance[removed].max()) if len(removed) else 0.0,
                     "removed_default_share": float(pool[target].to_numpy()[removed].mean()) if len(removed) else np.nan,
                     "kept_default_share": float(kept[target].mean()), "pool_default_share": float(pool[target].mean()),
                     "last_pool_row_used": int(kept.index.max())})
        if path.exists():
            print(f"skip existing {path.name}", flush=True)
        else:
            kept.to_csv(path, index=False)
    pd.DataFrame(rows).to_csv(OUT / "filter/filter_summary.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False), flush=True)


def stage_evaluate(names: list[str]) -> None:
    generator = module("evaluate_default_generator.py")
    target_privacy = module("evaluate_target_privacy_default.py")
    real = pd.read_csv(TRAIN)
    for name in names:
        point = points()[name]
        out = OUT / name
        if (out / "done.json").exists():
            print(f"skip finished {name}", flush=True)
            continue
        out.mkdir(parents=True, exist_ok=True)
        try:
            check = integrity(pd.read_csv(point["path"]), real, ROWS)
            (out / "integrity.json").write_text(json.dumps(check, indent=2) + "\n")
            if not check["valid"]:
                raise ValueError(f"invalid synthetic rows; point recorded as failed, no rows filtered: {check}")
            summary_path = generator.evaluate_synthetic(point["path"], out / "fidelity", out / "utility", out / "privacy")
            summary = json.loads(summary_path.read_text())
            summary["generator_exposure_caveat"] = TABDIFF_CAVEAT
            summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
            target_privacy.run({name: (point["path"], out / "privacy")}, out / "privacy/target_privacy")
            (out / "done.json").write_text(json.dumps({"point": name, "status": "complete"}) + "\n")
        except Exception as error:  # a failed point is recorded, the others continue
            (out / "failed.json").write_text(json.dumps({"point": name, "error": str(error),
                                                         "traceback": traceback.format_exc()}, indent=2) + "\n")
            print(f"FAILED {name}: {error}", flush=True)


def stage_aggregate() -> None:
    rows = []
    for name, point in points().items():
        out = OUT / name
        row = {"point": name, "axis": point["axis"], "knob": point["knob"], "sampling_seed": point["seed"],
               "status": "complete" if (out / "done.json").exists() else "failed" if (out / "failed.json").exists() else "missing"}
        if row["status"] == "complete":
            fid = json.loads((out / "fidelity/summary.json").read_text())
            util = json.loads((out / "utility/summary.json").read_text())
            priv = json.loads((out / "privacy/summary.json").read_text())
            pr = next(c for c in util["comparison"] if c["metric"] == "pr_auc")
            row.update({
                "syn_default_share": fid["marginal"]["target_synthetic_proportion"],
                "c2st_without_target": fid["c2st_without_target"]["mean_auc"],
                "c2st_with_target": fid["c2st_with_target"]["mean_auc"],
                "ks_complement_mean": fid["marginal"]["ks_complement_mean"],
                "wnmis": fid["wnmis"]["wnmis"], "sdmetrics_overall": fid["sdmetrics"]["overall"],
                "pearson_mad": fid["dependency"]["pearson_mean_absolute_difference"],
                "trtr_pr_auc": pr["trtr"], "tstr_pr_auc": pr["tstr"], "pr_auc_retention_percent": pr["retention_percent"],
                "tstr_recall": util["tstr"]["recall"], "tstr_roc_auc": util["tstr"]["roc_auc"],
                "mia_auc": priv["mia"]["roc_auc"], "mia_ci_low": priv["mia"]["bootstrap_95pct_ci"][0],
                "mia_ci_high": priv["mia"]["bootstrap_95pct_ci"][1],
                "exact_match_rows": priv["exact_match"]["synthetic_rows_exactly_matching_real_train"],
                "dcr_overfitting_score": priv["dcr"]["score"], "dcr_closer_to_training": priv["dcr"]["closer_to_training"]})
            tp = out / "privacy/target_privacy"
            for _, r in pd.read_csv(tp / "class_mia.csv").iterrows():
                key = "default" if r["target"] == 1 else "nondefault"
                row.update({f"mia_auc_{key}": r["auc"], f"mia_{key}_ci_low": r["ci_low"], f"mia_{key}_ci_high": r["ci_high"]})
            diff = pd.read_csv(tp / "class_mia_diff.csv").iloc[0]
            row.update({"mia_class_diff": diff["diff"], "mia_class_diff_ci_low": diff["ci_low"],
                        "mia_class_diff_ci_high": diff["ci_high"]})
            for _, r in pd.read_csv(tp / "class_dcr.csv").iterrows():
                row[f"dcr_closer_to_training_{'default' if r['target'] == 1 else 'nondefault'}"] = r["closer_to_training"]
            decomposition = out / "fidelity_class_c2st/c2st_decomposition_summary.csv"
            if decomposition.exists():
                table = pd.read_csv(decomposition).set_index(["group", "quantity"])["mean"]
                for group, key in (("fraud", "default"), ("normal", "nondefault")):
                    for quantity in ("full", "marg", "dep"):
                        row[f"class_c2st_{quantity}_{key}"] = table[(group, quantity)]
        rows.append(row)
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "curve_points.csv", index=False)
    print(frame.to_string(index=False), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("stage", choices=["sample", "filter", "evaluate", "aggregate"])
    parser.add_argument("--points", nargs="+", default=None, help="evaluate: subset of point names (default all)")
    args = parser.parse_args()
    if args.stage == "sample":
        stage_sample()
    elif args.stage == "filter":
        stage_filter()
    elif args.stage == "evaluate":
        stage_evaluate(args.points or list(points()))
    else:
        stage_aggregate()


if __name__ == "__main__":
    main()
