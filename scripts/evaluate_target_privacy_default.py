"""EXP-013: target-class and subgroup breakdown of Default privacy (TabPC / TabSyn / TabDiff).

Reuses the unchanged attack of evaluate_tabpc_default_privacy.py (nearest-synthetic
mixed-type DCR MIA; External Test reused as non-dedicated non-member control).
The query set is rebuilt with the same seed and its distances must equal the
saved mia_distance_scores.csv before anything is split. No new attack, no
threshold tuning, no retraining.

Outputs (results/privacy/default_credit/target_privacy/):
  reproduction_check.csv   recomputed vs saved distances / overall AUC
  class_mia.csv            P1  MIA AUC per target class, bootstrap CI
  class_mia_diff.csv       P1-diff  AUC(default) - AUC(non-default), joint bootstrap
  class_dcr.csv            P2  SDMetrics DCROverfittingProtection per class
  class_exact_match.csv    P3  synthetic rows exactly equal to a Train row, per class
  subgroup_mia.csv         L1-L3  MIA AUC per PAY_0 group / LIMIT_BAL bin / atypicality quartile
  fidelity_link.csv        F   EXP-012 class-wise C2ST full/dep next to P1
  query_scores_<model>.csv per-query attack scores with subgroup labels
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
from sdmetrics.single_table import DCROverfittingProtection
from sklearn.metrics import roc_auc_score


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/default_credit"
SYNTHETIC = {
    "tabpc": ROOT / "data/synthetic/default_credit/tabpc_main_best_24300.csv",
    "tabsyn": ROOT / "data/synthetic/default_credit/tabsyn_main_24300.csv",
    "tabdiff": ROOT / "data/synthetic/default_credit/tabdiff_main_24300.csv",
}
SAVED_PRIVACY = ROOT / "results/privacy/default_credit"
EXP012 = ROOT / "results/fidelity/default_credit/c2st_decomposition_generators"
LIMIT_QUANTILES = [0.5, 0.75, 0.9, 0.95]  # EXP-009 / 011 global bins
PAY0_GROUPS = [("-2,-1", [-2, -1]), ("0", [0]), ("1", [1]), (">=2", None)]
MIN_CONTROL = 50


def load_privacy_module():
    """Import the original privacy script so the attack code is not duplicated."""
    path = ROOT / "scripts/evaluate_tabpc_default_privacy.py"
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def auc_with_ci(priv, labels: np.ndarray, scores: np.ndarray) -> dict:
    """ROC-AUC of member (1) vs non-member (0) with the original bootstrap CI."""
    member, control = scores[labels == 1], scores[labels == 0]
    if len(member) == 0 or len(control) == 0:
        return {"auc": np.nan, "ci_low": np.nan, "ci_high": np.nan,
                "n_member": len(member), "n_control": len(control)}
    low, high = priv.bootstrap_auc(member, control)
    return {"auc": float(roc_auc_score(labels, scores)), "ci_low": low, "ci_high": high,
            "n_member": len(member), "n_control": len(control)}


def class_diff_bootstrap(labels, scores, target, reps: int, seed: int) -> dict:
    """AUC(target=1) - AUC(target=0); members and controls resampled within each class."""
    rng = np.random.default_rng(seed)
    parts = {c: (scores[(labels == 1) & (target == c)], scores[(labels == 0) & (target == c)]) for c in (0, 1)}

    def auc(m, n):
        return roc_auc_score(np.r_[np.ones(len(m)), np.zeros(len(n))], np.r_[m, n])

    point = auc(*parts[1]) - auc(*parts[0])
    samples = np.empty(reps)
    for i in range(reps):
        values = []
        for c in (1, 0):
            m, n = parts[c]
            values.append(auc(rng.choice(m, len(m)), rng.choice(n, len(n))))
        samples[i] = values[0] - values[1]
    low, high = np.quantile(samples, [0.025, 0.975])
    return {"diff": float(point), "ci_low": float(low), "ci_high": float(high), "reps": reps}


def build_queries(priv, frames: dict, target: str) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    """Rebuild member+control queries exactly as the original MIA did."""
    control, _ = priv.exclude_seen_value_rows(frames["train"], frames["validation"], frames["test"])
    member = priv.balanced_member_sample(frames["train"], control, target)
    queries = pd.concat([member, control], ignore_index=True)
    labels = np.r_[np.ones(len(member), dtype=int), np.zeros(len(control), dtype=int)]
    return queries, labels, control


def subgroup_labels(queries: pd.DataFrame, train: pd.DataFrame, atypicality: np.ndarray) -> pd.DataFrame:
    """PAY_0 group, Real-Train LIMIT_BAL bin and pooled atypicality quartile per query."""
    pay0 = queries["PAY_0"].astype(int)
    pay_group = pd.Series(">=2", index=queries.index)
    for name, values in PAY0_GROUPS:
        if values is not None:
            pay_group[pay0.isin(values)] = name
    edges = np.r_[-np.inf, train["LIMIT_BAL"].quantile(LIMIT_QUANTILES).to_numpy(), np.inf]
    limit_bin = pd.cut(queries["LIMIT_BAL"], edges, labels=[f"B0{i}" for i in range(1, 6)], right=True)
    quartile = pd.qcut(atypicality, 4, labels=["Q1", "Q2", "Q3", "Q4"])
    return pd.DataFrame({"pay0_group": pay_group.to_numpy(), "limit_bin": limit_bin.astype(str).to_numpy(),
                         "atypicality": atypicality, "atypicality_quartile": np.asarray(quartile, dtype=str)})


def class_dcr(train, synthetic, control, target, metadata, table, subsample, iterations, seed) -> list[dict]:
    rows = []
    for c in (0, 1):
        random.seed(seed)
        np.random.seed(seed)
        result = DCROverfittingProtection.compute_breakdown(
            real_training_data=train[train[target] == c], synthetic_data=synthetic[synthetic[target] == c],
            real_validation_data=control[control[target] == c], metadata=metadata, table_name=table,
            num_rows_subsample=subsample, num_iterations=iterations)
        rows.append({"target": c, "score": float(result["score"]),
                     "closer_to_training": float(result["synthetic_data_percentages"]["closer_to_training"]),
                     "subsample": subsample, "iterations": iterations})
    return rows


def class_exact(train, synthetic, target) -> list[dict]:
    keys = set(map(tuple, train.to_numpy(dtype=np.float64)))
    hit = np.array([tuple(r) in keys for r in synthetic.to_numpy(dtype=np.float64)])
    return [{"target": c, "synthetic_rows": int((synthetic[target] == c).sum()),
             "exact_match_rows": int(hit[synthetic[target].to_numpy() == c].sum()),
             "exact_match_rate": float(hit[synthetic[target].to_numpy() == c].mean())} for c in (0, 1)]


def run(models: dict[str, tuple[Path, Path]], out: Path, dcr_subsample: int = 600, dcr_iterations: int = 20,
        diff_bootstraps: int = 1000, seed: int = 42, fidelity_dirs: dict[str, Path] | None = None) -> None:
    """Class / subgroup privacy breakdown for each model.

    models maps a name to (synthetic CSV, directory holding the saved mia_distance_scores.csv
    and mia_summary.json of the original attack). fidelity_dirs optionally maps a name to a
    directory with c2st_decomposition_summary.csv (EXP-012) for the fidelity link table.
    """
    fidelity_dirs = fidelity_dirs or {}
    out.mkdir(parents=True, exist_ok=True)

    priv = load_privacy_module()
    schema = json.loads((DATA / "tabpc_schema.json").read_text())
    numerical = schema["numerical_columns"]
    target = schema["target_column"]
    categorical = schema["categorical_columns"] + [target]
    frames = {name: pd.read_csv(DATA / f"{name}.csv") for name in ("train", "validation", "test")}
    metadata = {"tables": {priv.TABLE: {"columns": {c: {"sdtype": "numerical" if c in numerical else "categorical"}
                                                    for c in schema["column_order"]}}}}

    queries, labels, control = build_queries(priv, frames, target)
    y = queries[target].to_numpy(dtype=int)
    # Atypicality: distance to the nearest *other* Train row (members drop their own zero-distance self).
    print("atypicality: 2-NN distances of queries to Real Train", flush=True)
    two_nn = priv.min_mixed_dcr(queries, frames["train"], numerical, categorical, k=2)
    if not np.all(two_nn[labels == 1, 0] == 0.0):
        raise RuntimeError("A member's nearest Train row is not itself (distance 0)")
    atypicality = np.where(labels == 1, two_nn[:, 1], two_nn[:, 0])
    groups = subgroup_labels(queries, frames["train"], atypicality)

    repro, class_rows, diff_rows, dcr_rows, exact_rows, sub_rows, link_rows = [], [], [], [], [], [], []
    for model, (synthetic_path, saved_dir) in models.items():
        synthetic = pd.read_csv(synthetic_path)
        print(f"[{model}] MIA distances", flush=True)
        distances = priv.min_mixed_dcr(queries, synthetic, numerical, categorical)
        saved = pd.read_csv(saved_dir / "mia_distance_scores.csv")
        saved_auc = json.loads((saved_dir / "mia_summary.json").read_text())["roc_auc"]
        scores = -distances
        check = {"model": model,
                 "labels_equal": bool(np.array_equal(saved["membership_label"].to_numpy(), labels)),
                 "target_equal": bool(np.array_equal(saved["target_value"].to_numpy(), y)),
                 "max_abs_distance_diff": float(np.max(np.abs(saved["nearest_synthetic_dcr"].to_numpy() - distances))),
                 "auc_recomputed": float(roc_auc_score(labels, scores)), "auc_saved": saved_auc}
        repro.append(check)
        if not (check["labels_equal"] and check["target_equal"] and check["max_abs_distance_diff"] <= 1e-12):
            pd.DataFrame(repro).to_csv(out / "reproduction_check.csv", index=False)
            raise RuntimeError(f"Reconstructed queries differ from saved MIA scores for {model}: {check}")

        for c in (0, 1):
            mask = y == c
            class_rows.append({"model": model, "target": c, **auc_with_ci(priv, labels[mask], scores[mask])})
        diff_rows.append({"model": model, **class_diff_bootstrap(labels, scores, y, diff_bootstraps, seed)})
        print(f"[{model}] class DCR", flush=True)
        dcr_rows += [{"model": model, **r} for r in class_dcr(frames["train"], synthetic, control, target, metadata,
                                                               priv.TABLE, dcr_subsample, dcr_iterations, seed)]
        exact_rows += [{"model": model, **r} for r in class_exact(frames["train"], synthetic, target)]

        for column in ("pay0_group", "limit_bin", "atypicality_quartile"):
            for value in sorted(groups[column].unique()):
                mask = (groups[column] == value).to_numpy()
                row = auc_with_ci(priv, labels[mask], scores[mask])
                sub_rows.append({"model": model, "subgroup": column, "value": value, **row,
                                 "interpretable": row["n_control"] >= MIN_CONTROL})

        if model not in fidelity_dirs:
            summary = None
        else:
            summary = pd.read_csv(fidelity_dirs[model] / "c2st_decomposition_summary.csv").set_index(["group", "quantity"])
        for c, group in ((1, "fraud"), (0, "normal")) if summary is not None else ():
            mia = next(r for r in class_rows if r["model"] == model and r["target"] == c)
            link_rows.append({"model": model, "target": c, "c2st_full": summary.loc[(group, "full"), "mean"],
                              "c2st_dep": summary.loc[(group, "dep"), "mean"], "mia_auc": mia["auc"],
                              "mia_ci_low": mia["ci_low"], "mia_ci_high": mia["ci_high"]})

        pd.concat([pd.DataFrame({"membership_label": labels, "target_value": y, "nearest_synthetic_dcr": distances,
                                 "attack_score_negative_dcr": scores}), groups], axis=1).to_csv(
            out / f"query_scores_{model}.csv", index=False)

    for name, rows in (("reproduction_check", repro), ("class_mia", class_rows), ("class_mia_diff", diff_rows),
                       ("class_dcr", dcr_rows), ("class_exact_match", exact_rows), ("subgroup_mia", sub_rows),
                       ("fidelity_link", link_rows)):
        pd.DataFrame(rows).to_csv(out / f"{name}.csv", index=False)
    (out / "run_metadata.json").write_text(json.dumps({
        "models": {name: str(path) for name, (path, _) in models.items()}, "seed": seed,
        "attack": "unchanged nearest-synthetic mixed-type DCR MIA (evaluate_tabpc_default_privacy.py)",
        "control": "External Real Test reused (non-dedicated), exact exposed-value rows excluded",
        "bootstrap_auc_reps": priv.BOOTSTRAPS, "diff_bootstraps": diff_bootstraps,
        "dcr_subsample": dcr_subsample, "dcr_iterations": dcr_iterations,
        "pay0_groups": [g for g, _ in PAY0_GROUPS], "limit_quantiles": LIMIT_QUANTILES,
        "limit_edges": frames["train"]["LIMIT_BAL"].quantile(LIMIT_QUANTILES).tolist(),
        "atypicality": "min DCR to another Real Train row (member: 2nd nearest, non-member: nearest), pooled quartiles",
        "min_control_for_interpretation": MIN_CONTROL,
        "input_sha256": {name: priv.sha256(DATA / f"{name}.csv") for name in ("train", "validation", "test")}
        | {name: priv.sha256(path) for name, (path, _) in models.items()},
    }, indent=2) + "\n")
    print(f"done -> {out}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--models", nargs="+", default=list(SYNTHETIC))
    parser.add_argument("--output-dir", type=Path, default=SAVED_PRIVACY / "target_privacy")
    parser.add_argument("--dcr-subsample", type=int, default=600)
    parser.add_argument("--dcr-iterations", type=int, default=20)
    parser.add_argument("--diff-bootstraps", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run({m: (SYNTHETIC[m], SAVED_PRIVACY / f"{m}_main") for m in args.models}, args.output_dir,
        args.dcr_subsample, args.dcr_iterations, args.diff_bootstraps, args.seed,
        fidelity_dirs={m: EXP012 / m for m in args.models})


if __name__ == "__main__":
    main()
