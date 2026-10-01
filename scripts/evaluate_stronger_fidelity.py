#!/usr/bin/env python3
"""wNMIS and XGB-C2ST (Scassola et al., UAI 2026) on full data and per class (EXP-007).

Run in the ``tabpc`` conda env: the metric internals are imported from the
official TabPC code (``TabPC/src``), not re-implemented.

* wNMIS: numerical columns cut into 10 equal-width bins from reference-Real
  edges (``np.histogram_bin_edges``), then ``bin_dataframe`` +
  ``df_mutual_information`` from TabPC; wNMIS = 1 − Σ w|ΔNMI| / Σ w with
  w = NMI_R + NMI_S over column pairs (as ``MI_l1``).  Pair contributions are saved.
* XGB-C2ST: the SDMetrics ``DetectionMetric`` loop (sdmetrics HyperTransformer,
  StratifiedKFold(3, shuffle), imputer, RobustScaler, TabPC's XGBoost detector),
  copied here only to also keep the unclipped fold AUCs.  The fold split is
  seeded with ``np.random.seed`` before every call.

Class-conditional (matched-n) versions are this project's extension, not part of the paper.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "TabPC"))

from sdmetrics.utils import HyperTransformer  # noqa: E402  (the one DetectionMetric uses)
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import RobustScaler  # noqa: E402
from src.metrics.metrics import XGBoostDetection  # noqa: E402
from src.util import bin_dataframe, df_mutual_information  # noqa: E402


NUMERICAL = ["amt", "lat", "long", "city_pop", "merch_lat", "merch_long", "age"]
CATEGORICAL = ["transaction_hour", "transaction_weekday", "transaction_month", "category", "gender",
               "state", "merchant", "city", "job"]
TARGET = "is_fraud"
HIGH_CARDINALITY = ["city", "job", "merchant", "state"]
N_BINS = 10
BINNING = "equal_width"  # paper definition; "quantile" is a sensitivity analysis (EXP-007 §9)
FOCUS_PAIRS = [("amt", "category"), ("amt", "is_fraud"), ("category", "is_fraud")]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--real-path", type=Path, required=True)
    parser.add_argument("--synthetic-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--matched-n", type=int, default=6099)
    parser.add_argument("--floor-n", type=int, default=3049)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--numerical", nargs="+", default=NUMERICAL)
    parser.add_argument("--categorical", nargs="+", default=CATEGORICAL)
    parser.add_argument("--target", default=TARGET)
    parser.add_argument("--high-cardinality", nargs="*", default=HIGH_CARDINALITY,
                        help="Columns dropped in the noHC diagnostics; empty = no noHC analyses.")
    parser.add_argument("--focus-pairs", nargs="*", default=[f"{a}:{b}" for a, b in FOCUS_PAIRS],
                        help="Column pairs 'a:b' reported separately in the README.")
    parser.add_argument("--binning", choices=("equal_width", "quantile"), default=BINNING,
                        help="Numerical binning for wNMIS. equal_width = paper definition.")
    parser.add_argument("--n-bins", type=int, default=N_BINS)
    parser.add_argument("--wnmis-only", action="store_true",
                        help="Skip every C2ST (the same draws are still made, so wNMIS rows match a full run).")
    parser.add_argument("--c2st-decomposition", action="store_true",
                        help="EXP-007 §10: per C2 draw also compute Zhang (2026) marg / cross / FF C2STs. "
                             "Skips wNMIS, C1 and noHC; the draws are unchanged so C2 equals a full run.")
    parser.add_argument("--column-attribution", action="store_true",
                        help="With --c2st-decomposition: also permute each feature column alone (EXP-012), "
                             "dep_c = full - c2st(Π_c Real, Π_c Syn).")
    parser.add_argument("--skip-full-c2st", action="store_true", help="For smoke tests only.")
    parser.add_argument("--full-c2st-device", default="cpu", help="XGBoost device for C1 only (e.g. cuda).")
    parser.add_argument("--full-c2st-n", type=int, default=0,
                        help="C1 on a random draw of this many rows per source (0 = all rows). The dense one-hot "
                             "matrix of all rows exceeds a 64 GiB memory limit.")
    return parser.parse_args()


def log(message: str) -> None:
    print(f"[{datetime.now(timezone.utc):%Y-%m-%d %H:%M:%S}Z] {message}", flush=True)


# ---------------------------------------------------------------------------
# wNMIS
# ---------------------------------------------------------------------------

def bin_edges(reference: pd.DataFrame, columns: list[str]) -> dict[str, np.ndarray]:
    """Reference-Real edges per numerical column: equal-width (paper) or quantile (tied edges merged)."""
    if BINNING == "equal_width":
        return {c: np.histogram_bin_edges(reference[c], bins=N_BINS) for c in NUMERICAL if c in columns}
    levels = np.linspace(0, 1, N_BINS + 1)
    return {c: np.unique(np.quantile(reference[c], levels)) for c in NUMERICAL if c in columns}


def wnmis(real: pd.DataFrame, synthetic: pd.DataFrame, edges: dict[str, np.ndarray]) -> tuple[dict, pd.DataFrame]:
    """TabPC binning + NMI; returns the MI_l1 aggregates and the per-pair table."""
    nmi_real = df_mutual_information(bin_dataframe(real, bins=edges, encode=True), encode=False)["nmi"]
    nmi_syn = df_mutual_information(bin_dataframe(synthetic, bins=edges, encode=True), encode=False)["nmi"]
    rows, cols = np.tril_indices(len(real.columns), k=-1)
    names = list(real.columns)
    error = np.abs(nmi_real - nmi_syn)[rows, cols]
    weight = (nmi_real + nmi_syn)[rows, cols]
    pairs = pd.DataFrame({
        "column_a": [names[j] for j in cols], "column_b": [names[i] for i in rows],
        "nmi_real": nmi_real[rows, cols], "nmi_synthetic": nmi_syn[rows, cols],
        "abs_diff": error, "weight": weight, "contribution": weight * error / weight.sum(),
    })
    summary = {"wnmis": 1 - float((weight * error).sum() / weight.sum()), "nmis": 1 - float(error.mean()),
               "n_pairs": len(pairs)}
    return summary, pairs


# ---------------------------------------------------------------------------
# XGB-C2ST (SDMetrics DetectionMetric loop with TabPC's XGBoost detector)
# ---------------------------------------------------------------------------

def detection_metadata(columns: list[str]) -> dict:
    return {"columns": {c: {"sdtype": "numerical" if c in NUMERICAL else "categorical"} for c in columns}}


def c2st(real: pd.DataFrame, synthetic: pd.DataFrame, seed: int, ht: HyperTransformer | None = None,
         device: str = "cpu") -> dict:
    """ht=None fits the transformer on ``real`` (paper protocol); otherwise uses a transformer
    fitted on the full Real data so that categories absent from a small Real draw stay encodable."""
    np.random.seed(seed)
    if ht is None:
        ht = HyperTransformer()
        real_x = ht.fit_transform(real).to_numpy()
    else:
        real_x = ht.transform(real.copy()).to_numpy()
    synthetic_x = ht.transform(synthetic.copy()).to_numpy()
    X = np.concatenate([real_x, synthetic_x])
    y = np.hstack([np.ones(len(real_x)), np.zeros(len(synthetic_x))])
    X[np.isin(X, [np.inf, -np.inf])] = np.nan
    fold_auc = []
    for train_index, test_index in StratifiedKFold(n_splits=3, shuffle=True).split(X, y):
        classifier = XGBoostDetection._get_classifier()
        if device != "cpu":
            classifier.set_params(device=device)
        model = Pipeline([("imputer", SimpleImputer()), ("scalar", RobustScaler()), ("classifier", classifier)])
        model.fit(X[train_index], y[train_index])
        fold_auc.append(roc_auc_score(y[test_index], model.predict_proba(X[test_index])[:, 1]))
    fold_auc = np.array(fold_auc)
    return {"auc_paper": float(np.mean(np.maximum(0.5, fold_auc))), "auc_raw": float(fold_auc.mean()),
            **{f"fold{i}_auc": float(value) for i, value in enumerate(fold_auc)}}


def permute_columns(frame: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Zhang (2026) Π: shuffle the rows of every column independently (keeps marginals, kills dependency)."""
    return pd.DataFrame({c: frame[c].to_numpy()[rng.permutation(len(frame))] for c in frame.columns},
                        index=frame.index)


def permute_block(frame: pd.DataFrame, block: list[str], rng: np.random.Generator) -> pd.DataFrame:
    """Zhang (2026) Π_block: re-pair the whole ``block`` with other rows (keeps within-block dependency)."""
    order = rng.permutation(len(frame))
    out = frame.copy()
    for column in block:
        out[column] = frame[column].to_numpy()[order]
    return out


def as_detection_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Categorical columns as strings so RDT encodes them as categorical (our schema)."""
    out = frame.copy()
    for column in out.columns:
        if column not in NUMERICAL:
            out[column] = out[column].astype(str)
    return out


def write_decomposition(c2st_table: pd.DataFrame, output_dir: Path, args: argparse.Namespace) -> None:
    """Zhang (2026) components per (group, repeat) from raw (unclipped) fold-mean AUCs."""
    c2st_table.to_csv(output_dir / "c2st_runs.csv", index=False)
    attribution = c2st_table[c2st_table["analysis"].str.startswith("C2-perm:")]
    if len(attribution):
        # dep_c = full - c2st with only column c shuffled (EXP-012).
        full_auc = c2st_table[c2st_table["analysis"] == "C2"].set_index(["group", "repeat"])["auc_raw"]
        attribution = attribution.assign(column=attribution["analysis"].str.slice(len("C2-perm:")))
        attribution = attribution.assign(
            full=[full_auc[(g, r)] for g, r in zip(attribution["group"], attribution["repeat"])])
        attribution = attribution.assign(dep_c=attribution["full"] - attribution["auc_raw"])
        attribution[["group", "repeat", "column", "full", "auc_raw", "dep_c"]].to_csv(
            output_dir / "column_attribution_runs.csv", index=False)
        column_summary = attribution.groupby(["group", "column"], sort=False)["dep_c"].agg(
            mean="mean", p2_5=lambda v: v.quantile(0.025), p97_5=lambda v: v.quantile(0.975)).reset_index()
        column_summary["rank"] = column_summary.groupby("group")["mean"].rank(ascending=False, method="min").astype(int)
        column_summary.sort_values(["group", "rank"]).to_csv(output_dir / "column_attribution_summary.csv", index=False)
        c2st_table = c2st_table[~c2st_table["analysis"].str.startswith("C2-perm:")]
    wide = c2st_table.pivot_table(index=["group", "repeat"], columns="analysis", values="auc_raw").reset_index()
    wide = wide.rename(columns={"C2": "full", "C2-marg": "marg", "C2-cross": "cross", "C2-ff": "ff_reference"})
    wide["dep"] = wide["full"] - wide["marg"]
    wide["dep_cross"] = wide["full"] - wide["cross"]
    wide.to_csv(output_dir / "c2st_decomposition_runs.csv", index=False)
    quantities = ["full", "marg", "dep", "cross", "dep_cross", "ff_reference"]
    summary = wide.melt(id_vars=["group", "repeat"], value_vars=quantities, var_name="quantity").groupby(
        ["group", "quantity"], sort=False)["value"].agg(
        mean="mean", p2_5=lambda v: v.quantile(0.025), p97_5=lambda v: v.quantile(0.975), runs="size").reset_index()
    summary.to_csv(output_dir / "c2st_decomposition_summary.csv", index=False)
    (output_dir / "README.md").write_text(f"""# XGB-C2ST decomposition (Zhang 2026) — EXP-007 §10

Same draws as EXP-007 C2 (matched n = {args.matched_n}, {args.repeats} draws). Components from raw fold-mean AUC.
full = c2st(Real, Syn); marg = c2st(Π Real, Π Syn) with every column shuffled independently;
dep = full − marg; cross = c2st(Π_block Real, Π_block Syn) with the categorical block re-paired;
dep_cross = full − cross; ff_reference = c2st(Real, Π Real).

```
{summary.to_string(index=False, float_format=lambda v: f'{v:.4f}')}
```
""", encoding="utf-8")
    metadata = {
        "experiment": "EXP-007 §10", "method": "Zhang (2026) arXiv 2607.21636 v5 §3, controlled permutation",
        "real_path": str(args.real_path.resolve()), "synthetic_path": str(args.synthetic_path.resolve()),
        "matched_n": args.matched_n, "repeats": args.repeats, "seed": args.seed,
        "permutation_seed": "SeedSequence([seed, 3, target, repeat])", "numerical_block": NUMERICAL,
        "categorical_block": CATEGORICAL, "classifier": "EXP-007 C2ST (SDMetrics loop, default XGBoost, 3-fold)",
        "components_from": "auc_raw (not clipped at 0.5)",
        "column_attribution": bool(args.column_attribution),
        "column_permutation_seed": "SeedSequence([seed, 4, target, repeat, column index])",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (output_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    log(f"done: {output_dir}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    global NUMERICAL, CATEGORICAL, TARGET, HIGH_CARDINALITY, FOCUS_PAIRS, BINNING, N_BINS
    args = parse_args()
    BINNING, N_BINS = args.binning, args.n_bins
    # Defaults reproduce EXP-007 (Sparkov); other datasets pass their own column lists.
    NUMERICAL, CATEGORICAL, TARGET = list(args.numerical), list(args.categorical), args.target
    HIGH_CARDINALITY = list(args.high_cardinality)
    FOCUS_PAIRS = [tuple(pair.split(":", 1)) for pair in args.focus_pairs]
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    columns = NUMERICAL + CATEGORICAL + [TARGET]
    real = pd.read_csv(args.real_path, usecols=columns)[columns]
    synthetic = pd.read_csv(args.synthetic_path, usecols=columns)[columns]
    no_hc = [c for c in columns if c not in HIGH_CARDINALITY]
    full_edges = bin_edges(real, columns)

    wnmis_rows, pair_frames, c2st_rows = [], [], []

    def record_wnmis(analysis, group, repeat, real_part, syn_part, edges):
        if args.c2st_decomposition:
            return
        summary, pairs = wnmis(real_part, syn_part, edges)
        wnmis_rows.append({"analysis": analysis, "group": group, "repeat": repeat,
                           "n_real": len(real_part), "n_synthetic": len(syn_part), **summary})
        pair_frames.append(pairs.assign(analysis=analysis, group=group, repeat=repeat))

    # Vocabulary fitted once on all Real rows; used for the per-class draws (C2), not for C1.
    full_real_ht = None
    if not args.wnmis_only:
        full_real_ht = HyperTransformer()
        full_real_ht.fit(as_detection_frame(real))

    def record_c2st(analysis, group, repeat, real_part, syn_part, seed, ht=None, device="cpu"):
        result = c2st(as_detection_frame(real_part), as_detection_frame(syn_part), seed, ht, device)
        c2st_rows.append({"analysis": analysis, "group": group, "repeat": repeat,
                          "n_real": len(real_part), "n_synthetic": len(syn_part), "n_columns": real_part.shape[1],
                          **result})

    # W1 / C1: full data, paper definition.
    log("W1 wNMIS full (17 columns) and noHC")
    record_wnmis("W1", "all", 0, real, synthetic, full_edges)
    if HIGH_CARDINALITY:
        record_wnmis("W1-noHC", "all", 0, real[no_hc], synthetic[no_hc], bin_edges(real, no_hc))
    def checkpoint() -> None:
        pd.DataFrame(wnmis_rows).to_csv(output_dir / "wnmis_runs.csv", index=False)
        pd.DataFrame(c2st_rows).to_csv(output_dir / "c2st_runs.csv", index=False)

    checkpoint()
    if not args.skip_full_c2st and not args.wnmis_only and not args.c2st_decomposition:
        c1_real, c1_syn, c1_ht = real, synthetic, None
        if args.full_c2st_n:
            draw = np.random.default_rng(np.random.SeedSequence([args.seed, 1]))
            c1_real = real.iloc[draw.choice(len(real), args.full_c2st_n, replace=False)]
            c1_syn = synthetic.iloc[draw.choice(len(synthetic), args.full_c2st_n, replace=False)]
            c1_ht = full_real_ht  # a Real draw may miss categories present in the Synthetic draw
        c1_sets = (("C1", columns), ("C1-noHC", no_hc)) if HIGH_CARDINALITY else (("C1", columns),)
        for analysis, cols in c1_sets:
            log(f"{analysis} XGB-C2ST full data ({len(cols)} columns)")
            record_c2st(analysis, "all", 0, c1_real[cols], c1_syn[cols], args.seed, c1_ht, args.full_c2st_device)
            checkpoint()

    # W2 / C2 / floor: per class, matched n; the same draw is shared by wNMIS and C2ST.
    features = NUMERICAL + CATEGORICAL
    features_no_hc = [c for c in features if c not in HIGH_CARDINALITY]
    rng = np.random.default_rng(np.random.SeedSequence(args.seed))
    for target, group in ((1, "fraud"), (0, "normal")):
        real_class = real[real[TARGET] == target][features].reset_index(drop=True)
        syn_class = synthetic[synthetic[TARGET] == target][features].reset_index(drop=True)
        class_edges = bin_edges(real_class, features)
        for repeat in range(args.repeats):
            real_index = (np.arange(len(real_class)) if len(real_class) == args.matched_n
                          else rng.choice(len(real_class), args.matched_n, replace=False))
            syn_index = rng.choice(len(syn_class), args.matched_n, replace=False)
            real_part, syn_part = real_class.iloc[real_index], syn_class.iloc[syn_index]
            record_wnmis("W2", group, repeat, real_part, syn_part, full_edges)
            if HIGH_CARDINALITY:
                record_wnmis("W2-noHC", group, repeat, real_part[features_no_hc], syn_part[features_no_hc], full_edges)
            record_wnmis("W2-classbin", group, repeat, real_part, syn_part, class_edges)
            if not args.wnmis_only:
                record_c2st("C2", group, repeat, real_part, syn_part, args.seed + repeat, full_real_ht)
                if HIGH_CARDINALITY and not args.c2st_decomposition:
                    record_c2st("C2-noHC", group, repeat, real_part[features_no_hc], syn_part[features_no_hc],
                                args.seed + repeat, full_real_ht)
            if args.c2st_decomposition:
                # Zhang (2026) §3; permutation seeds are separate from the draw stream.
                perm = np.random.default_rng(np.random.SeedSequence([args.seed, 3, target, repeat]))
                record_c2st("C2-marg", group, repeat, permute_columns(real_part, perm),
                            permute_columns(syn_part, perm), args.seed + repeat, full_real_ht)
                record_c2st("C2-cross", group, repeat, permute_block(real_part, CATEGORICAL, perm),
                            permute_block(syn_part, CATEGORICAL, perm), args.seed + repeat, full_real_ht)
                record_c2st("C2-ff", group, repeat, real_part, permute_columns(real_part, perm),
                            args.seed + repeat, full_real_ht)
                if args.column_attribution:
                    for index, column in enumerate(features):
                        single = np.random.default_rng(np.random.SeedSequence([args.seed, 4, target, repeat, index]))
                        record_c2st(f"C2-perm:{column}", group, repeat, permute_block(real_part, [column], single),
                                    permute_block(syn_part, [column], single), args.seed + repeat, full_real_ht)
            # Noise floor at half size: disjoint Real halves vs Real half against Synthetic.
            halves = rng.choice(len(real_class), 2 * args.floor_n, replace=False)
            real_a, real_b = real_class.iloc[halves[:args.floor_n]], real_class.iloc[halves[args.floor_n:]]
            syn_floor = syn_class.iloc[rng.choice(len(syn_class), args.floor_n, replace=False)]
            record_wnmis("W2-floor-real-real", group, repeat, real_a, real_b, full_edges)
            record_wnmis("W2-floor-real-syn", group, repeat, real_a, syn_floor, full_edges)
            if repeat % 10 == 9:
                log(f"{group}: {repeat + 1}/{args.repeats} repeats done")
                checkpoint()

    if args.c2st_decomposition:
        write_decomposition(pd.DataFrame(c2st_rows), output_dir, args)
        return

    wnmis_table, c2st_table = pd.DataFrame(wnmis_rows), pd.DataFrame(c2st_rows)
    pairs = pd.concat(pair_frames, ignore_index=True)
    wnmis_table.to_csv(output_dir / "wnmis_runs.csv", index=False)
    c2st_table.to_csv(output_dir / "c2st_runs.csv", index=False)
    pairs.to_csv(output_dir / "wnmis_pairs_all_runs.csv", index=False)

    def spread(frame, value):
        return frame.groupby(["analysis", "group"], sort=False)[value].agg(
            mean="mean", p2_5=lambda v: v.quantile(0.025), p97_5=lambda v: v.quantile(0.975), runs="size").reset_index()

    wnmis_summary = spread(wnmis_table, "wnmis")
    c2st_summary = (spread(c2st_table, "auc_paper").merge(
        spread(c2st_table, "auc_raw")[["analysis", "group", "mean"]].rename(columns={"mean": "raw_auc_mean"}),
        on=["analysis", "group"]) if len(c2st_table) else pd.DataFrame())
    pair_summary = pairs.groupby(["analysis", "group", "column_a", "column_b"], sort=False)[
        ["nmi_real", "nmi_synthetic", "abs_diff", "weight", "contribution"]].mean().reset_index()
    pair_summary["contribution_rank"] = pair_summary.groupby(["analysis", "group"])["contribution"].rank(
        ascending=False, method="min").astype(int)
    floor = wnmis_table[wnmis_table["analysis"].str.startswith("W2-floor")].pivot_table(
        index=["group", "repeat"], columns="analysis", values="wnmis").reset_index()
    floor["floor_gap"] = floor["W2-floor-real-real"] - floor["W2-floor-real-syn"]
    floor_summary = floor.groupby("group")["floor_gap"].agg(
        mean="mean", p2_5=lambda v: v.quantile(0.025), p97_5=lambda v: v.quantile(0.975)).reset_index()

    wnmis_summary.to_csv(output_dir / "wnmis_summary.csv", index=False)
    c2st_summary.to_csv(output_dir / "c2st_summary.csv", index=False)
    pair_summary.to_csv(output_dir / "wnmis_pair_contributions.csv", index=False)
    floor_summary.to_csv(output_dir / "wnmis_floor_gap.csv", index=False)

    focus = pair_summary[pair_summary.apply(
        lambda r: (r["column_a"], r["column_b"]) in FOCUS_PAIRS or (r["column_b"], r["column_a"]) in FOCUS_PAIRS,
        axis=1)]
    top = pair_summary[pair_summary["analysis"].isin(["W1", "W2"])].sort_values("contribution_rank").groupby(
        ["analysis", "group"]).head(10)
    (output_dir / "README.md").write_text(f"""# Stronger fidelity metrics (EXP-007)

wNMIS / XGB-C2ST as in Scassola et al. (TabPC code). W1/C1 = paper definition on full data.
W2/C2 = per-class extension with matched n = {args.matched_n} ({args.repeats} draws; mean and 2.5/97.5 percentiles over draws).
W2-floor: n = {args.floor_n}, Real-vs-Real (disjoint) and Real-vs-Synthetic; floor gap = wNMIS(Real,Real) − wNMIS(Real,Syn).

## wNMIS

```
{wnmis_summary.to_string(index=False, float_format=lambda v: f'{v:.4f}')}
```

### Floor gap

```
{floor_summary.to_string(index=False, float_format=lambda v: f'{v:.4f}')}
```

## XGB-C2ST (auc_paper = mean of max(0.5, fold AUC))

```
{c2st_summary.to_string(index=False, float_format=lambda v: f'{v:.4f}')}
```

## Focus pairs

```
{focus.to_string(index=False, float_format=lambda v: f'{v:.4f}')}
```

## Top-10 pair contributions (W1, W2)

```
{top.to_string(index=False, float_format=lambda v: f'{v:.4f}')}
```
""", encoding="utf-8")
    metadata = {
        "experiment": "EXP-007", "real_path": str(args.real_path.resolve()),
        "synthetic_path": str(args.synthetic_path.resolve()), "matched_n": args.matched_n, "floor_n": args.floor_n,
        "repeats": args.repeats, "seed": args.seed, "numerical": NUMERICAL, "categorical": CATEGORICAL,
        "target": TARGET, "focus_pairs": [list(pair) for pair in FOCUS_PAIRS],
        "high_cardinality": HIGH_CARDINALITY, "n_bins": N_BINS, "binning": BINNING,
        "wnmis_only": args.wnmis_only,
        "full_edges_bins_per_column": {c: len(e) - 1 for c, e in full_edges.items()},
        "wnmis_source": "TabPC src.util.bin_dataframe / df_mutual_information; aggregate as src.metrics.metrics.MI_l1",
        "c2st_source": "sdmetrics 0.24.0 DetectionMetric.compute loop with TabPC XGBoostDetection classifier; "
                       "np.random.seed(seed) before each call; categorical columns cast to str",
        "c2st_c2": "transformer (one-hot vocabulary) fitted once on all Real rows, then applied to each draw",
        "full_c2st_device": args.full_c2st_device,
        "full_c2st_n": args.full_c2st_n or "all rows",
        "c2st_c1_draw": "SeedSequence([seed, 1]) draw without replacement per source; transformer fitted on all Real rows"
                        if args.full_c2st_n else "all rows; transformer fitted on the Real input (paper protocol)",
        "sklearn_note": "sklearn 1.7.2 is loaded from the user site (~/.local); the tabpc env has none",
        "full_edges": "equal-width 10 bins from all Real rows (used by W1, W2, W2-noHC, W2-floor)",
        "class_edges": "equal-width 10 bins from the Real rows of the class (W2-classbin)",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (output_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    log(f"done: {output_dir}")


if __name__ == "__main__":
    main()
