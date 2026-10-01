"""Fidelity-only evaluation for Default / main TabPC per EVALUATION_PROTOCOL.md.

Run with: conda run --no-capture-output -n tabdiff python scripts/evaluate_tabpc_default_fidelity.py
Only the fixed Real Train and final synthetic CSV are read; no Test or Holdout.
"""

from __future__ import annotations

import hashlib
import json
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy.spatial.distance import jensenshannon
from scipy.stats import chi2_contingency, ks_2samp, wasserstein_distance
from sdmetrics.reports import QualityReport
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mutual_info_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier
import sdmetrics
import sklearn
import xgboost


ROOT = Path(__file__).resolve().parents[1]
REAL_PATH = ROOT / "data/processed/default_credit/train.csv"
SYNTHETIC_PATH = ROOT / "data/synthetic/default_credit/tabpc_main_best_24300.csv"
SCHEMA_PATH = ROOT / "data/processed/default_credit/tabpc_schema.json"
OUT = ROOT / "results/fidelity/default_credit/tabpc_main"
SEED = 42


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def digest(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def cramer_v(x: pd.Series, y: pd.Series) -> float:
    table = pd.crosstab(x, y)
    if min(table.shape) < 2:
        return 0.0
    statistic = chi2_contingency(table, correction=False)[0]
    return float(np.sqrt((statistic / table.values.sum()) / min(table.shape[0] - 1, table.shape[1] - 1)))


def run_marginal(real: pd.DataFrame, syn: pd.DataFrame, num: list[str], cat: list[str], target: str) -> dict:
    numeric_rows = []
    for col in num:
        a, b = real[col].to_numpy(float), syn[col].to_numpy(float)
        numeric_rows.append({"column": col, "real_mean": a.mean(), "synthetic_mean": b.mean(),
                             "real_std": a.std(ddof=1), "synthetic_std": b.std(ddof=1),
                             "ks_statistic": ks_2samp(a, b).statistic,
                             "ks_complement": 1 - ks_2samp(a, b).statistic,
                             "wasserstein": wasserstein_distance(a, b)})
    numeric = pd.DataFrame(numeric_rows)
    numeric.to_csv(OUT / "numerical_marginal.csv", index=False)
    categorical_rows, frequency_rows = [], []
    for col in cat + [target]:
        a, b = real[col].astype(str), syn[col].astype(str)
        categories = sorted(set(a) | set(b))
        p = a.value_counts(normalize=True).reindex(categories, fill_value=0)
        q = b.value_counts(normalize=True).reindex(categories, fill_value=0)
        categorical_rows.append({"column": col, "jsd_bits": float(jensenshannon(p, q, base=2) ** 2),
                                 "max_absolute_proportion_difference": float((p - q).abs().max())})
        for category in categories:
            frequency_rows.append({"column": col, "category": category,
                                   "real_count": int((a == category).sum()),
                                   "synthetic_count": int((b == category).sum()),
                                   "real_proportion": float(p[category]),
                                   "synthetic_proportion": float(q[category])})
    categorical = pd.DataFrame(categorical_rows)
    categorical.to_csv(OUT / "categorical_marginal.csv", index=False)
    pd.DataFrame(frequency_rows).to_csv(OUT / "categorical_frequencies.csv", index=False)
    return {"ks_complement_mean": float(numeric.ks_complement.mean()),
            "ks_complement_min": float(numeric.ks_complement.min()),
            "ks_worst_column": str(numeric.loc[numeric.ks_complement.idxmin(), "column"]),
            "categorical_jsd_mean": float(categorical.jsd_bits.mean()),
            "categorical_jsd_max": float(categorical.jsd_bits.max()),
            "categorical_jsd_worst_column": str(categorical.loc[categorical.jsd_bits.idxmax(), "column"]),
            "target_real_proportion": float(real[target].mean()),
            "target_synthetic_proportion": float(syn[target].mean()),
            "target_absolute_difference": float(abs(real[target].mean() - syn[target].mean()))}


def run_dependency(real: pd.DataFrame, syn: pd.DataFrame, num: list[str], cat: list[str], target: str) -> dict:
    summary = {}
    for method in ("pearson", "spearman"):
        a, b = real[num].corr(method=method), syn[num].corr(method=method)
        rows = [{"column_a": x, "column_b": y, "real": a.loc[x, y], "synthetic": b.loc[x, y],
                 "absolute_difference": abs(a.loc[x, y] - b.loc[x, y])} for x, y in combinations(num, 2)]
        frame = pd.DataFrame(rows)
        frame.to_csv(OUT / f"{method}_pairs.csv", index=False)
        summary[f"{method}_mean_absolute_difference"] = float(frame.absolute_difference.mean())
        summary[f"{method}_max_absolute_difference"] = float(frame.absolute_difference.max())
        summary[f"{method}_worst_pair"] = frame.loc[frame.absolute_difference.idxmax(), ["column_a", "column_b"]].tolist()
    rows = []
    for x, y in combinations(cat + [target], 2):
        a, b = cramer_v(real[x], real[y]), cramer_v(syn[x], syn[y])
        rows.append({"column_a": x, "column_b": y, "real": a, "synthetic": b, "absolute_difference": abs(a - b)})
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "cramers_v_pairs.csv", index=False)
    summary["cramers_v_mean_absolute_difference"] = float(frame.absolute_difference.mean())
    summary["cramers_v_max_absolute_difference"] = float(frame.absolute_difference.max())
    summary["cramers_v_worst_pair"] = frame.loc[frame.absolute_difference.idxmax(), ["column_a", "column_b"]].tolist()
    return summary


def discretize(real: pd.DataFrame, syn: pd.DataFrame, columns: list[str], num: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    a, b = real[columns].copy(), syn[columns].copy()
    for col in columns:
        if col in num:
            edges = np.histogram_bin_edges(real[col], bins=10)
            if len(np.unique(edges)) < 2:
                a[col], b[col] = "constant", "constant"
            else:
                a[col] = pd.cut(real[col], bins=edges, include_lowest=True).astype(str)
                b[col] = pd.cut(syn[col], bins=edges, include_lowest=True).astype(str)
        else:
            a[col] = real[col].astype(str)
            b[col] = syn[col].astype(str)
    return a, b


def run_wnmis(real: pd.DataFrame, syn: pd.DataFrame, columns: list[str], num: list[str]) -> dict:
    a, b = discretize(real, syn, columns, num)
    ent_a = {c: mutual_info_score(a[c], a[c]) for c in columns}
    ent_b = {c: mutual_info_score(b[c], b[c]) for c in columns}
    rows = []
    for x, y in combinations(columns, 2):
        mi_a, mi_b = mutual_info_score(a[x], a[y]), mutual_info_score(b[x], b[y])
        nmi_a = 2 * mi_a / (ent_a[x] + ent_a[y]) if ent_a[x] + ent_a[y] else 0.0
        nmi_b = 2 * mi_b / (ent_b[x] + ent_b[y]) if ent_b[x] + ent_b[y] else 0.0
        rows.append({"column_a": x, "column_b": y, "real_nmi": nmi_a, "synthetic_nmi": nmi_b,
                     "absolute_difference": abs(nmi_a - nmi_b), "weight": nmi_a + nmi_b})
    frame = pd.DataFrame(rows)
    total_weight = frame.weight.sum()
    if total_weight <= 0:
        raise ValueError("wNMIS is undefined: all pair weights are zero")
    frame["weighted_contribution"] = frame.weight * frame.absolute_difference / total_weight
    frame.to_csv(OUT / "wnmis_pairs.csv", index=False)
    return {"wnmis": float(1 - frame.weighted_contribution.sum()), "pairs": len(frame),
            "largest_contribution_pair": frame.loc[frame.weighted_contribution.idxmax(), ["column_a", "column_b"]].tolist(),
            "largest_contribution": float(frame.weighted_contribution.max()),
            "definition": "1 - sum((NMI_real+NMI_synthetic)*abs(delta NMI))/sum(NMI_real+NMI_synthetic); 10 equal-width Real bins"}


def run_quality(real: pd.DataFrame, syn: pd.DataFrame, columns: list[str], num: list[str]) -> dict:
    name = "default_credit"
    metadata = {"tables": {name: {"columns": {c: {"sdtype": "numerical" if c in num else "categorical"} for c in columns}}}}
    report = QualityReport()
    report.generate({name: real}, {name: syn}, metadata, verbose=False)
    properties = report.get_properties()
    properties.to_csv(OUT / "sdmetrics_properties.csv", index=False)
    report.get_details("Column Shapes").to_csv(OUT / "sdmetrics_column_shapes.csv", index=False)
    report.get_details("Column Pair Trends").to_csv(OUT / "sdmetrics_column_pair_trends.csv", index=False)
    score_by_name = dict(zip(properties.Property, properties.Score))
    def finite_or_none(value):
        return float(value) if pd.notna(value) else None
    return {"overall": finite_or_none(report.get_score()),
            "column_shapes": finite_or_none(score_by_name.get("Column Shapes")),
            "column_pair_trends": finite_or_none(score_by_name.get("Column Pair Trends")),
            "version": sdmetrics.__version__}


def run_c2st(real: pd.DataFrame, syn: pd.DataFrame, columns: list[str], num: list[str]) -> dict:
    source = np.r_[np.zeros(len(real), dtype=int), np.ones(len(syn), dtype=int)]
    all_data = pd.concat([real[columns], syn[columns]], ignore_index=True)
    cat = [c for c in columns if c not in num]
    rows = []
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for fold, (train_idx, val_idx) in enumerate(cv.split(all_data, source), start=1):
        processor = ColumnTransformer([("num", "passthrough", num),
                                       ("cat", OneHotEncoder(handle_unknown="ignore"), cat)])
        model = Pipeline([("processor", processor), ("classifier", XGBClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.9,
            colsample_bytree=0.9, tree_method="hist", random_state=SEED,
            n_jobs=1, eval_metric="logloss"))])
        model.fit(all_data.iloc[train_idx], source[train_idx])
        auc = roc_auc_score(source[val_idx], model.predict_proba(all_data.iloc[val_idx])[:, 1])
        rows.append({"fold": fold, "roc_auc": float(auc), "target_included": columns[-1] == "default payment next month"})
        print(f"C2ST target_included={columns[-1] == 'default payment next month'} fold={fold}/5 AUC={auc:.6f}", flush=True)
    frame = pd.DataFrame(rows)
    suffix = "with_target" if columns[-1] == "default payment next month" else "without_target"
    frame.to_csv(OUT / f"c2st_{suffix}_folds.csv", index=False)
    return {"mean_auc": float(frame.roc_auc.mean()), "std_auc": float(frame.roc_auc.std(ddof=1)),
            "fold_auc": frame.roc_auc.tolist(), "balanced_rows_per_source": len(real)}


def main() -> None:
    started = time.perf_counter()
    schema = json.loads(SCHEMA_PATH.read_text())
    columns = schema["column_order"]
    num = schema["numerical_columns"]
    cat = schema["categorical_columns"]
    target = schema["target_column"]
    real, syn = pd.read_csv(REAL_PATH), pd.read_csv(SYNTHETIC_PATH)
    for name, frame in (("real", real), ("synthetic", syn)):
        if len(frame) != 24_300 or list(frame.columns) != columns or frame.isna().any().any():
            raise ValueError(f"Invalid {name} input shape, columns, or missing values")
        if not np.isfinite(frame[num].to_numpy(float)).all():
            raise ValueError(f"Invalid {name} numerical values")
    OUT.mkdir(parents=True, exist_ok=True)
    print("Marginal...", flush=True)
    marginal = run_marginal(real, syn, num, cat, target)
    print("Dependency...", flush=True)
    dependency = run_dependency(real, syn, num, cat, target)
    print("wNMIS...", flush=True)
    wnmis = run_wnmis(real, syn, columns, num)
    print("SDMetrics...", flush=True)
    quality = run_quality(real, syn, columns, num)
    print("C2ST with target...", flush=True)
    c2st_with = run_c2st(real, syn, columns, num)
    print("C2ST without target...", flush=True)
    c2st_without = run_c2st(real, syn, [c for c in columns if c != target], num)
    summary = {"real_path": str(REAL_PATH), "synthetic_path": str(SYNTHETIC_PATH),
               "real_sha256": digest(REAL_PATH), "synthetic_sha256": digest(SYNTHETIC_PATH),
               "real_rows": len(real), "synthetic_rows": len(syn), "seed": SEED,
               "versions": {"pandas": pd.__version__, "scipy": scipy.__version__,
                            "sklearn": sklearn.__version__, "xgboost": xgboost.__version__},
               "marginal": marginal, "dependency": dependency, "wnmis": wnmis,
               "sdmetrics": quality, "c2st_with_target": c2st_with,
               "c2st_without_target": c2st_without, "seconds": time.perf_counter() - started,
               "excluded_data": ["Validation", "Test", "Privacy Holdout"],
               "note": "Fidelity only; no Utility or Privacy evaluation"}
    write_json(OUT / "summary.json", summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
