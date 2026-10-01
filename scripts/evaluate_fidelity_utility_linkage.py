#!/usr/bin/env python3
"""Cell-level association between conditional-fidelity loss and TSTR miss increase (EXP-006).

Cells are Z × Real-quantile Amount bins from an EXP-003 run
(``evaluate_amount_fraud_structure.py --z-column``); the External Test rows are
binned with the same Real edges.  Per cell:

* LiftLoss  = Lift_Real − Lift_Syn           (EXP-003 ``z_bin_fraud_rates_global.csv``)
* ShareLoss = P_Real(cell | fraud) − P_Syn(cell | fraud)  (``z_bin_class_shares_global.csv``)
* ΔFNR      = FNR_TSTR − FNR_TRTR on the cell's External Test fraud rows

Association: Spearman ρ over eligible cells, cell-label permutation p-values,
and a paired bootstrap CI.  The bootstrap resamples each cell's fraud rows with
their TRTR and TSTR predictions kept together, done exactly as multinomial
draws over the four (TRTR miss, TSTR miss) pair types.  Fidelity values are
held fixed.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))

from evaluate_amount_fraud_structure import amount_bin_labels, ci_bounds  # noqa: E402


# (name, fidelity column, utility column, expected sign or None for two-sided only)
ANALYSES = (
    ("primary", "lift_loss", "delta_fnr", 1),
    ("secondary_abs", "abs_lift_loss", "abs_delta_fnr", 1),
    ("secondary_share", "share_loss", "delta_fnr", 1),
)
# Post-hoc robustness (--utility score): threshold-free per-cell scores, same cells and fidelity.
SCORE_ANALYSES = (
    ("robust_primary", "lift_loss", "delta_auc", 1),
    ("robust_secondary_prob", "lift_loss", "delta_mean_prob", 1),
)
PAIR_TYPES = ("both_miss", "trtr_only_miss", "tstr_only_miss", "neither_miss")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--test-path", type=Path, required=True)
    parser.add_argument("--trtr-predictions", type=Path, required=True)
    parser.add_argument("--tstr-predictions", type=Path, required=True)
    parser.add_argument("--fidelity-dir", type=Path, required=True, help="EXP-003 output directory.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--amount-column", default="amt")
    parser.add_argument("--z-column", default="category")
    parser.add_argument("--target-column", default="is_fraud")
    parser.add_argument("--min-test-fraud", type=int, default=30)
    parser.add_argument("--n-permutations", type=int, default=10000)
    parser.add_argument("--n-bootstrap", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--utility", choices=("fnr", "score"), default="fnr",
                        help="fnr: ΔFNR at the prediction threshold (EXP-006 primary). score: post-hoc robustness "
                             "with ΔAUC (cell fraud vs all test normals, Mann-Whitney) and Δ mean probability.")
    parser.add_argument("--min-eligible-cells", type=int, default=3,
                        help="Below this many eligible cells only the cell table is written (no association test).")
    parser.add_argument("--tstr-fpr-matched", action="store_true",
                        help="Post-hoc: re-threshold TSTR so that, on a calibration half of the test normals, its "
                             "false-positive count does not exceed TRTR's at the prediction-file threshold.")
    parser.add_argument("--exclude-both-fnr-one", action="store_true",
                        help="Sensitivity: drop eligible cells where TRTR and TSTR both miss every fraud row.")
    return parser.parse_args()


def load_test(args: argparse.Namespace) -> pd.DataFrame:
    test = pd.read_csv(args.test_path, usecols=[args.amount_column, args.z_column, args.target_column])
    trtr, tstr = pd.read_csv(args.trtr_predictions), pd.read_csv(args.tstr_predictions)
    for name, predictions in (("TRTR", trtr), ("TSTR", tstr)):
        if len(predictions) != len(test) or not np.array_equal(predictions["test_row"], np.arange(len(test))):
            raise ValueError(f"{name} predictions are not aligned with the test file rows")
        if not np.array_equal(predictions[args.target_column].to_numpy(), test[args.target_column].to_numpy()):
            raise ValueError(f"{name} prediction labels differ from the test file labels")
    test["trtr_prediction"] = trtr["prediction"].to_numpy()
    test["tstr_prediction"] = tstr["prediction"].to_numpy()
    test["trtr_probability"] = trtr["probability"].to_numpy()
    test["tstr_probability"] = tstr["probability"].to_numpy()
    edges_table = pd.read_csv(args.fidelity_dir / "real_amount_bin_definitions.csv")
    edges = np.r_[edges_table["lower_bound"].iloc[0], edges_table["upper_bound"].to_numpy()]
    test["amount_bin"] = amount_bin_labels(test[args.amount_column].to_numpy(dtype=float), edges)
    return test


def match_tstr_fpr(test: pd.DataFrame, args: argparse.Namespace) -> dict:
    """Re-threshold TSTR at TRTR's false-positive count on a calibration half of the test normals.

    Only normal rows are split (fixed seed); fraud rows are never used to choose the threshold.
    The achieved FPR is then reported on the other (evaluation) half of the normals.
    """
    y = args.target_column
    normal_rows = np.flatnonzero(test[y].to_numpy() == 0)
    order = np.random.default_rng(np.random.SeedSequence([args.seed, 7])).permutation(len(normal_rows))
    half = len(normal_rows) // 2
    calibration, evaluation = normal_rows[order[:half]], normal_rows[order[half:]]
    allowed = int(test["trtr_prediction"].to_numpy()[calibration].sum())
    scores = np.sort(test["tstr_probability"].to_numpy()[calibration])[::-1]
    # Lowest threshold whose calibration false positives (probability >= t) number at most `allowed`.
    threshold = float(np.nextafter(scores[allowed], np.inf))
    test["tstr_prediction"] = (test["tstr_probability"].to_numpy() >= threshold).astype(np.int8)
    fpr = lambda column, rows: float(test[column].to_numpy()[rows].mean())
    return {
        "tstr_matched_threshold": threshold, "calibration_normals": len(calibration),
        "evaluation_normals": len(evaluation), "calibration_fp_trtr": allowed,
        "calibration_fp_tstr_matched": int(test["tstr_prediction"].to_numpy()[calibration].sum()),
        "evaluation_fpr_trtr": fpr("trtr_prediction", evaluation),
        "evaluation_fpr_tstr_matched": fpr("tstr_prediction", evaluation),
        "split_seed": f"SeedSequence([{args.seed}, 7])",
    }


def mann_whitney_scores(fraud_scores: np.ndarray, normal_scores: np.ndarray) -> np.ndarray:
    """Per fraud row: P(normal < score) + 0.5·P(normal == score); its mean over rows is the AUC."""
    ordered = np.sort(normal_scores)
    below = np.searchsorted(ordered, fraud_scores, side="left")
    at_or_below = np.searchsorted(ordered, fraud_scores, side="right")
    return (below + 0.5 * (at_or_below - below)) / len(ordered)


def add_row_scores(test: pd.DataFrame, args: argparse.Namespace) -> None:
    """Row-level paired differences for fraud rows (TRTR − TSTR), against the shared normal pool."""
    y = args.target_column
    fraud, normal = test[y] == 1, test[y] == 0
    for model in ("trtr", "tstr"):
        test.loc[fraud, f"u_{model}"] = mann_whitney_scores(
            test.loc[fraud, f"{model}_probability"].to_numpy(), test.loc[normal, f"{model}_probability"].to_numpy())
    test["delta_auc_row"] = test["u_trtr"] - test["u_tstr"]
    test["delta_mean_prob_row"] = test["trtr_probability"] - test["tstr_probability"]


def cell_table(test: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    z, y = args.z_column, args.target_column
    fraud = test[test[y] == 1]
    miss_trtr, miss_tstr = fraud["trtr_prediction"] == 0, fraud["tstr_prediction"] == 0
    pairs = pd.DataFrame({
        z: fraud[z], "amount_bin": fraud["amount_bin"],
        "both_miss": miss_trtr & miss_tstr, "trtr_only_miss": miss_trtr & ~miss_tstr,
        "tstr_only_miss": ~miss_trtr & miss_tstr, "neither_miss": ~miss_trtr & ~miss_tstr,
    }).groupby([z, "amount_bin"]).sum().astype(int)
    normal = test[test[y] == 0].groupby([z, "amount_bin"]).agg(
        test_normal_n=(y, "size"),
        fpr_trtr=("trtr_prediction", "mean"), fpr_tstr=("tstr_prediction", "mean"))

    rates = pd.read_csv(args.fidelity_dir / "z_bin_fraud_rates_global.csv")
    shares = pd.read_csv(args.fidelity_dir / "z_bin_class_shares_global.csv")
    shares = shares[shares["group"] == "fraud"][[z, "amount_bin", "real_share", "synthetic_share"]]
    cells = rates[~rates["amount_bin"].isin(["ALL", "UNDERFLOW", "OVERFLOW"])][
        [z, "amount_bin", "amount_lower", "amount_upper", "cell_status", "real_total", "real_fraud",
         "synthetic_total", "synthetic_fraud", "real_lift", "synthetic_lift"]].merge(shares, on=[z, "amount_bin"])
    cells = cells.merge(pairs, on=[z, "amount_bin"], how="left").merge(normal, on=[z, "amount_bin"], how="left")
    if args.utility == "score":
        scores = fraud.groupby([z, "amount_bin"]).agg(
            auc_trtr=("u_trtr", "mean"), auc_tstr=("u_tstr", "mean"), delta_auc=("delta_auc_row", "mean"),
            mean_prob_trtr=("trtr_probability", "mean"), mean_prob_tstr=("tstr_probability", "mean"),
            delta_mean_prob=("delta_mean_prob_row", "mean"))
        cells = cells.merge(scores, on=[z, "amount_bin"], how="left")
    cells[list(PAIR_TYPES)] = cells[list(PAIR_TYPES)].fillna(0).astype(int)
    cells["test_normal_n"] = cells["test_normal_n"].fillna(0).astype(int)
    cells["test_fraud_n"] = cells[list(PAIR_TYPES)].sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        cells["fnr_trtr"] = (cells["both_miss"] + cells["trtr_only_miss"]) / cells["test_fraud_n"]
        cells["fnr_tstr"] = (cells["both_miss"] + cells["tstr_only_miss"]) / cells["test_fraud_n"]
    cells["delta_fnr"] = cells["fnr_tstr"] - cells["fnr_trtr"]
    cells["lift_loss"] = cells["real_lift"] - cells["synthetic_lift"]
    cells["share_loss"] = cells["real_share"] - cells["synthetic_share"]
    cells["abs_lift_loss"], cells["abs_delta_fnr"] = cells["lift_loss"].abs(), cells["delta_fnr"].abs()
    cells["eligible"] = (cells["test_fraud_n"] >= args.min_test_fraud) & (cells["cell_status"] == "ok")
    cells["both_fnr_one"] = cells["both_miss"] == cells["test_fraud_n"]
    if args.exclude_both_fnr_one:
        cells["eligible"] &= ~cells["both_fnr_one"]
    return cells


def bootstrap_delta_fnr(eligible: pd.DataFrame, replicates: int, rng: np.random.Generator) -> np.ndarray:
    """Paired bootstrap ΔFNR, shape (replicates, cells): each fraud row keeps both predictions."""
    draws = np.empty((replicates, len(eligible)))
    for index, row in enumerate(eligible.itertuples()):
        counts = np.array([getattr(row, name) for name in PAIR_TYPES], dtype=float)
        sample = rng.multinomial(int(counts.sum()), counts / counts.sum(), size=replicates)
        draws[:, index] = (sample[:, 2] - sample[:, 1]) / counts.sum()  # (tstr_only − trtr_only) / n
    return draws


def bootstrap_row_means(test: pd.DataFrame, eligible: pd.DataFrame, columns: list[str], replicates: int,
                        rng: np.random.Generator, args: argparse.Namespace) -> dict[str, np.ndarray]:
    """Paired bootstrap of per-cell means of row-level TRTR − TSTR differences (same rows for every column)."""
    z, y = args.z_column, args.target_column
    fraud = test[test[y] == 1]
    draws = {column: np.empty((replicates, len(eligible))) for column in columns}
    for index, row in enumerate(eligible.itertuples()):
        cell = fraud[(fraud[z] == getattr(row, z)) & (fraud["amount_bin"] == row.amount_bin)]
        picks = rng.integers(0, len(cell), size=(replicates, len(cell)))
        for column in columns:
            draws[column][:, index] = cell[f"{column}_row"].to_numpy()[picks].mean(axis=1)
    return draws


def rowwise_spearman(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Spearman ρ of a fixed x against each row of y (average ranks for ties)."""
    rx = rankdata(x)
    ry = rankdata(y, axis=1)
    rx, ry = rx - rx.mean(), ry - ry.mean(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (ry @ rx) / (np.sqrt((ry ** 2).sum(axis=1)) * np.sqrt((rx ** 2).sum()))


def association(eligible: pd.DataFrame, boot_draws: dict[str, np.ndarray], analyses: tuple,
                args: argparse.Namespace, rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    for name, x_col, y_col, sign in analyses:
        x, y = eligible[x_col].to_numpy(dtype=float), eligible[y_col].to_numpy(dtype=float)
        rho = float(spearmanr(x, y).statistic)
        permuted = rowwise_spearman(x, np.array([rng.permutation(y) for _ in range(args.n_permutations)]))
        boot_rho = rowwise_spearman(x, boot_draws[y_col])
        lower, upper = ci_bounds(boot_rho)
        rows.append({
            "analysis": name, "fidelity": x_col, "utility": y_col, "n_cells": len(x), "spearman_rho": rho,
            "expected_sign": "+" if sign > 0 else "",
            "p_perm_one_sided": (1 + int(np.sum(sign * permuted >= sign * rho - 1e-12))) / (1 + args.n_permutations),
            "p_perm_two_sided": (1 + int(np.sum(np.abs(permuted) >= abs(rho) - 1e-12))) / (1 + args.n_permutations),
            "bootstrap_ci_lower": float(lower), "bootstrap_ci_upper": float(upper),
            "bootstrap_valid_replicates": int(np.isfinite(boot_rho).sum()),
        })
    return pd.DataFrame(rows)


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(np.random.SeedSequence(args.seed))
    test = load_test(args)
    matching = match_tstr_fpr(test, args) if args.tstr_fpr_matched else {}
    if args.utility == "score":
        add_row_scores(test, args)
    cells = cell_table(test, args)
    eligible = cells[cells["eligible"]].reset_index(drop=True)
    if len(eligible) < max(3, args.min_eligible_cells):
        output_dir = args.output_dir.resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        cells.to_csv(output_dir / "cells_all.csv", index=False)
        print(f"only {len(eligible)} eligible cells (< {args.min_eligible_cells}): cell table written, "
              "association test skipped")
        return

    if args.utility == "fnr":
        boot_delta = bootstrap_delta_fnr(eligible, args.n_bootstrap, rng)
        boot_draws, analyses = {"delta_fnr": boot_delta, "abs_delta_fnr": np.abs(boot_delta)}, ANALYSES
        ci_columns = ["delta_fnr"]
    else:
        ci_columns = ["delta_auc", "delta_mean_prob"]
        boot_draws = bootstrap_row_means(test, eligible, ci_columns, args.n_bootstrap, rng, args)
        analyses = SCORE_ANALYSES
    for column in ci_columns:
        lower, upper = ci_bounds(boot_draws[column])
        cells[f"{column}_ci_lower"], cells[f"{column}_ci_upper"] = np.nan, np.nan
        cells.loc[cells["eligible"], f"{column}_ci_lower"] = lower
        cells.loc[cells["eligible"], f"{column}_ci_upper"] = upper
    results = association(eligible, boot_draws, analyses, args, rng)

    y = args.target_column
    out_of_range = test["amount_bin"].isin(["UNDERFLOW", "OVERFLOW"])
    coverage = {
        "test_rows": len(test), "test_fraud": int(test[y].sum()),
        "test_rows_outside_real_amount_range": int(out_of_range.sum()),
        "test_fraud_outside_real_amount_range": int((out_of_range & (test[y] == 1)).sum()),
        "test_fraud_in_eligible_cells": int(eligible["test_fraud_n"].sum()),
        "n_cells": len(cells), "n_eligible_cells": len(eligible),
        "overall_fnr_trtr": float((test.loc[test[y] == 1, "trtr_prediction"] == 0).mean()),
        "overall_fnr_tstr": float((test.loc[test[y] == 1, "tstr_prediction"] == 0).mean()),
        **matching,
    }

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    cells.to_csv(output_dir / "cells_all.csv", index=False)
    results.to_csv(output_dir / "linkage_results.csv", index=False)
    utility_columns = (["fnr_trtr", "fnr_tstr", "delta_fnr", "delta_fnr_ci_lower", "delta_fnr_ci_upper"]
                       if args.utility == "fnr" else
                       ["fnr_trtr", "fnr_tstr", "auc_trtr", "auc_tstr", "delta_auc", "delta_auc_ci_lower",
                        "delta_auc_ci_upper", "mean_prob_trtr", "mean_prob_tstr", "delta_mean_prob"])
    view = cells[cells["eligible"]].sort_values("lift_loss", ascending=False)[
        [args.z_column, "amount_bin", "amount_lower", "amount_upper", "test_fraud_n", "real_lift", "synthetic_lift",
         "lift_loss", "share_loss", *utility_columns]]
    (output_dir / "README.md").write_text(f"""# Fidelity–utility linkage (cell level)

Eligible cells: External Test fraud n ≥ {args.min_test_fraud} and EXP-003 cell_status == ok. ΔFNR = FNR_TSTR − FNR_TRTR (threshold as in the prediction files).
Permutation: {args.n_permutations} cell-label shuffles. Paired bootstrap: {args.n_bootstrap} replicates, 95% percentile CI. Seed {args.seed}.

## Association

{results.to_markdown(index=False, floatfmt='.4f')}

## Coverage

{pd.Series(coverage).to_frame('value').to_markdown(floatfmt='.4f')}

## Eligible cells (sorted by LiftLoss)

{view.to_markdown(index=False, floatfmt='.4f')}
""", encoding="utf-8")
    metadata = {
        "experiment": "EXP-006", **{key: str(value) for key, value in vars(args).items()}, **coverage,
        "cells": "Z x Real global Amount bins B01..B05 from the EXP-003 run; test rows binned with the same edges",
        "lift_loss": "real_lift - synthetic_lift", "share_loss": "P_real(cell|fraud) - P_syn(cell|fraud)",
        "delta_fnr": "FNR_TSTR - FNR_TRTR on the cell's test fraud rows",
        "permutation": "shuffle the utility variable across eligible cells; one-sided p in the expected direction",
        "bootstrap": "paired: multinomial over (both miss, TRTR-only miss, TSTR-only miss, neither) per cell; fidelity fixed",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (output_dir / "run_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(results.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(json.dumps(coverage, indent=2))


if __name__ == "__main__":
    main()
