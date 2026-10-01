#!/usr/bin/env python3
"""Decompose Synthetic P(X | class, Z) into a mixture of three Real distributions (EXP-005).

For each Z value c and class y (ȳ = the other class):

    F_Syn(x | y, c) ≈ w1·F_Real(x | y, c) + w2·F_Real(x | y, Z≠c) + w3·F_Real(x | ȳ, c)

with w ≥ 0 and sum(w) = 1.  Empirical CDFs are compared on a fixed grid (the
0.005..0.995 quantiles of each of the four distributions) and w minimises the
sum of squared CDF differences; the simplex-constrained optimum is found
exactly by solving the equality-constrained problem on every support subset.

Reported per (c, y): weights with bootstrap CIs (all four samples resampled
independently), reconstruction error of the fitted mixture versus the
"same class, same Z" Real baseline, and a parametric-bootstrap goodness-of-fit
p-value (BH-adjusted per class).  Every empirical CDF is represented by counts
in the grid intervals, so row resampling is done exactly as multinomial draws.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from evaluate_amount_fraud_structure import (  # noqa: E402
    AMOUNT, GROUPS, TARGET, Z, bh_adjust, ci_bounds, log, normalise_z, read_frame, run_parallel, validate,
)


COMPONENTS = ("same_class_same_z", "same_class_other_z", "other_class_same_z")
SUBSETS = [subset for size in (1, 2, 3) for subset in combinations(range(len(COMPONENTS)), size)]
GRID_LEVELS = np.round(np.arange(0.005, 0.9951, 0.005), 3)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--real-path", type=Path, required=True)
    parser.add_argument("--synthetic-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--amount-column", default="amt")
    parser.add_argument("--target-column", default="is_fraud")
    parser.add_argument("--z-column", default="category")
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--n-gof", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=1)
    return parser.parse_args()


def simplex_least_squares(A: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, float]:
    """Exact argmin ||A w - b||² over the probability simplex (small number of columns)."""
    best_w, best_sse = None, np.inf
    for subset in SUBSETS:
        columns = A[:, subset]
        size = len(subset)
        kkt = np.zeros((size + 1, size + 1))
        kkt[:size, :size] = 2 * columns.T @ columns
        kkt[:size, size] = kkt[size, :size] = 1
        solution = np.linalg.lstsq(kkt, np.r_[2 * columns.T @ b, 1.0], rcond=None)[0][:size]
        if (solution < -1e-10).any():
            continue
        w = np.zeros(A.shape[1])
        w[list(subset)] = np.clip(solution, 0, None)
        w /= w.sum()
        sse = float(np.sum((A @ w - b) ** 2))
        if sse < best_sse - 1e-15:
            best_w, best_sse = w, sse
    return best_w, best_sse


def interval_counts(values: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Counts per interval (-inf, g0], (g0, g1], ..., (g_last, inf); cumsum gives the ECDF at the grid."""
    return np.bincount(np.searchsorted(grid, values, side="left"), minlength=len(grid) + 1)


def ecdf_from_counts(counts: np.ndarray) -> np.ndarray:
    return np.cumsum(counts)[:-1] / counts.sum()


def fit(synthetic_counts: np.ndarray, component_counts: list[np.ndarray]) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    A = np.column_stack([ecdf_from_counts(counts) for counts in component_counts])
    b = ecdf_from_counts(synthetic_counts)
    w, sse = simplex_least_squares(A, b)
    return w, sse, A, b


def decompose(key: tuple, synthetic_counts: np.ndarray, component_counts: list[np.ndarray],
              n_bootstrap: int, n_gof: int, seed: np.random.SeedSequence) -> dict:
    """Observed fit, bootstrap weight draws and parametric-bootstrap GOF for one (Z, class)."""
    bootstrap_seed, gof_seed = seed.spawn(2)
    w, sse, A, b = fit(synthetic_counts, component_counts)
    sse_same = float(np.sum((A[:, 0] - b) ** 2))
    sizes = [int(counts.sum()) for counts in [synthetic_counts, *component_counts]]
    probabilities = [counts / counts.sum() for counts in [synthetic_counts, *component_counts]]

    rng = np.random.default_rng(bootstrap_seed)
    weight_draws = np.empty((n_bootstrap, len(COMPONENTS)))
    for index in range(n_bootstrap):
        draws = [rng.multinomial(size, p) for size, p in zip(sizes, probabilities)]
        weight_draws[index] = fit(draws[0], draws[1:])[0]

    # Under H0 the Synthetic sample is the fitted mixture of the (resampled) Real components.
    rng = np.random.default_rng(gof_seed)
    mixture_p = np.sum([weight * p for weight, p in zip(w, probabilities[1:])], axis=0)
    gof_sse = np.empty(n_gof)
    for index in range(n_gof):
        components = [rng.multinomial(size, p) for size, p in zip(sizes[1:], probabilities[1:])]
        gof_sse[index] = fit(rng.multinomial(sizes[0], mixture_p), components)[1]

    fitted = A @ w
    return {
        "key": key, "w": w, "weight_draws": weight_draws, "sse_fit": sse, "sse_same": sse_same,
        "maxdiff_fit": float(np.max(np.abs(fitted - b))), "maxdiff_same": float(np.max(np.abs(A[:, 0] - b))),
        "rmse_fit": float(np.sqrt(sse / len(b))), "gof_p": (1 + int(np.sum(gof_sse >= sse - 1e-15))) / (1 + n_gof),
        "gof_sse_median": float(np.median(gof_sse)), "curves": (A, b, fitted),
    }


def build_tasks(real: pd.DataFrame, synthetic: pd.DataFrame, z_values: list, args: argparse.Namespace):
    tasks, meta = [], []
    seeds = np.random.SeedSequence(args.seed).spawn(len(z_values) * len(GROUPS))
    seed_iter = iter(seeds)
    for z_value in z_values:
        for target, group in GROUPS:
            other = 1 - target
            samples = [
                synthetic.loc[(synthetic[Z] == z_value) & (synthetic[TARGET] == target), AMOUNT],
                real.loc[(real[Z] == z_value) & (real[TARGET] == target), AMOUNT],
                real.loc[(real[Z] != z_value) & (real[TARGET] == target), AMOUNT],
                real.loc[(real[Z] == z_value) & (real[TARGET] == other), AMOUNT],
            ]
            samples = [sample.to_numpy(dtype=float) for sample in samples]
            seed = next(seed_iter)
            if min(len(sample) for sample in samples) == 0:
                log(f"skip {z_value}/{group}: an empty sample")
                continue
            grid = np.unique(np.concatenate([np.quantile(sample, GRID_LEVELS) for sample in samples]))
            counts = [interval_counts(sample, grid) for sample in samples]
            tasks.append(((z_value, group), counts[0], counts[1:], args.n_bootstrap, args.n_gof, seed))
            meta.append({"grid": grid, "sizes": [len(sample) for sample in samples]})
    return tasks, meta


def weights_table(results: list[dict], meta: list[dict], z_label: str) -> pd.DataFrame:
    rows = []
    for result, info in zip(results, meta):
        z_value, group = result["key"]
        row = {z_label: z_value, "group": group, "n_synthetic": info["sizes"][0]}
        row.update({f"n_{name}": size for name, size in zip(COMPONENTS, info["sizes"][1:])})
        row["grid_points"] = len(info["grid"])
        lower, upper = ci_bounds(result["weight_draws"])
        for index, name in enumerate(COMPONENTS):
            row[f"w_{name}"] = result["w"][index]
            row[f"w_{name}_ci_lower"] = lower[index]
            row[f"w_{name}_ci_upper"] = upper[index]
            row[f"w_{name}_bootstrap_mean"] = result["weight_draws"][:, index].mean()
        row.update({key: result[key] for key in ("sse_fit", "rmse_fit", "maxdiff_fit", "sse_same", "maxdiff_same",
                                                 "gof_p", "gof_sse_median")})
        row["explained_fraction"] = 1 - result["sse_fit"] / result["sse_same"] if result["sse_same"] > 0 else np.nan
        rows.append(row)
    table = pd.DataFrame(rows)
    table["gof_p_bh"] = table.groupby("group", group_keys=False)["gof_p"].apply(bh_adjust)
    return table


def curves_table(results: list[dict], meta: list[dict], z_label: str) -> pd.DataFrame:
    frames = []
    for result, info in zip(results, meta):
        A, b, fitted = result["curves"]
        frame = pd.DataFrame({"grid_value": info["grid"], "synthetic_cdf": b, "fitted_mixture_cdf": fitted})
        for index, name in enumerate(COMPONENTS):
            frame[f"real_{name}_cdf"] = A[:, index]
        frame.insert(0, "group", result["key"][1])
        frame.insert(0, z_label, result["key"][0])
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def summary_table(weights: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for group, frame in weights.groupby("group", sort=False):
        row = {"group": group, "n_z_values": len(frame)}
        for name in COMPONENTS:
            row[f"median_w_{name}"] = frame[f"w_{name}"].median()
            row[f"weighted_mean_w_{name}"] = np.average(frame[f"w_{name}"], weights=frame[f"n_{COMPONENTS[0]}"])
        row.update({
            "median_explained_fraction": frame["explained_fraction"].median(),
            "median_maxdiff_fit": frame["maxdiff_fit"].median(), "median_maxdiff_same": frame["maxdiff_same"].median(),
            "n_gof_bh_significant": int((frame["gof_p_bh"] < 0.05).sum()),
        })
        rows.append(row)
    return pd.DataFrame(rows)


def write_report(output_dir: Path, weights: pd.DataFrame, summary: pd.DataFrame, z_label: str, args) -> None:
    def view(group: str) -> str:
        frame = weights[weights["group"] == group].sort_values(f"w_{COMPONENTS[0]}")
        columns = [z_label, "n_synthetic", f"n_{COMPONENTS[0]}"]
        out = frame[columns].copy()
        for name in COMPONENTS:
            out[f"w_{name}"] = [f"{w:.3f} [{lo:.3f}, {hi:.3f}]" for w, lo, hi in
                                zip(frame[f"w_{name}"], frame[f"w_{name}_ci_lower"], frame[f"w_{name}_ci_upper"])]
        for column in ("explained_fraction", "maxdiff_fit", "maxdiff_same", "gof_p", "gof_p_bh"):
            out[column] = frame[column]
        return out.to_markdown(index=False, floatfmt=".4f")

    report = f"""# Synthetic P({args.amount_column} | class, {z_label}) as a mixture of Real distributions

w1 `same_class_same_z` = Real same class, same {z_label}; w2 `same_class_other_z` = Real same class, all other {z_label} values;
w3 `other_class_same_z` = Real other class, same {z_label}. Weights on the simplex; 95% percentile bootstrap CI ({args.n_bootstrap} reps).
explained_fraction = 1 − SSE(fit) / SSE(w = (1, 0, 0)). GOF: parametric bootstrap ({args.n_gof} reps), BH within group.

## Summary

{summary.to_markdown(index=False, floatfmt='.4f')}

## Fraud (target)

{view('fraud')}

## Normal (control — expected w1 ≈ 1)

{view('normal')}
"""
    (output_dir / "README.md").write_text(report, encoding="utf-8")


def main() -> None:
    args = parse_args()
    real = read_frame(args.real_path, args.amount_column, args.target_column, args.z_column)
    synthetic = read_frame(args.synthetic_path, args.amount_column, args.target_column, args.z_column)
    for frame, name in ((real, "Real"), (synthetic, "Synthetic")):
        validate(frame, name)
        frame[AMOUNT] = frame[AMOUNT].astype(float)
        frame[TARGET] = frame[TARGET].astype(int)
        normalise_z(frame)
    z_values = sorted(set(real[Z]) & set(synthetic[Z]))
    tasks, meta = build_tasks(real, synthetic, z_values, args)
    log(f"Decomposing {len(tasks)} ({args.z_column}, class) cells: bootstrap {args.n_bootstrap}, GOF {args.n_gof}, n_jobs={args.n_jobs}")
    results = run_parallel(decompose, tasks, args.n_jobs)

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    weights = weights_table(results, meta, args.z_column)
    summary = summary_table(weights)
    weights.to_csv(output_dir / "mixture_weights.csv", index=False)
    summary.to_csv(output_dir / "mixture_summary.csv", index=False)
    curves_table(results, meta, args.z_column).to_csv(output_dir / "mixture_cdf_curves.csv", index=False)
    write_report(output_dir, weights, summary, args.z_column, args)
    metadata = {
        "experiment": "EXP-005", "real_path": str(args.real_path.resolve()), "synthetic_path": str(args.synthetic_path.resolve()),
        "amount_column": args.amount_column, "target_column": args.target_column, "z_column": args.z_column,
        "components": {
            "same_class_same_z": "Real, same class, same Z value",
            "same_class_other_z": "Real, same class, all other Z values (Z value itself excluded)",
            "other_class_same_z": "Real, other class, same Z value",
        },
        "constraint": "w >= 0, sum(w) = 1; exact simplex least squares over support subsets",
        "objective": "sum of squared ECDF differences on the grid",
        "grid": "unique union of the 0.005..0.995 (step 0.005) quantiles of the four distributions per (Z, class)",
        "n_bootstrap": args.n_bootstrap, "bootstrap": "all four samples resampled independently (multinomial on grid intervals)",
        "n_gof": args.n_gof, "gof": "parametric bootstrap from the fitted mixture with components resampled; statistic SSE",
        "gof_bh": "Benjamini-Hochberg within group over Z values", "ci": "95% percentile",
        "seed": args.seed, "seed_derivation": "SeedSequence(seed).spawn per (Z, class), then bootstrap / GOF",
        "external_test_or_holdout_loaded": False,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (output_dir / "run_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"OUTPUT_DIR: {output_dir}")


if __name__ == "__main__":
    main()
