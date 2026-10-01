#!/usr/bin/env python3
"""Compare Real and Synthetic Amount--Fraud structure using Real Amount bins.

The bin boundaries are quantiles of the Real Amount marginal distribution and
are reused unchanged for Synthetic.  This makes every reported difference a
joint-structure difference rather than a binning artefact.

With ``--z-column`` the comparison is extended to a third variable Z:

* P(Amount | Z) and P(Amount | Fraud, Z): KS complement, Wasserstein and
  quantile gaps per (Z, group), flagged by a minimum subgroup size, with
  bootstrap CIs (Real and Synthetic resampled independently within subgroup).
* P(Fraud | Amount bin, Z): fraud rate, fraud-rate lift (cell rate / overall
  rate of the same source) and P(Z, Amount bin | class).  Lift and class
  shares do not depend on overall fraud prevalence, so they are used instead
  of downsampling Synthetic fraud rows.  Cells are flagged by their total row
  count.  Bootstrap CIs resample each full dataset (multinomial cell counts).
* Amount bins for the Z analysis come from Real quantiles, both globally
  (main) and within each Z value (auxiliary).
* ``--n-permutations`` adds a permutation null per (Z, group) that keeps the
  Real/Synthetic sizes: excess D = observed KS D - mean null D, the tail
  probability p_perm, and BH-FDR adjusted p-values within each group.
* ``--conditional-only`` runs only P(Amount | Z) / P(Amount | Fraud, Z), so
  any numerical column can be analysed as "Amount" (EXP-004 screening).
"""

from __future__ import annotations

import argparse
import json
import warnings
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.stats import false_discovery_control, ks_2samp, wasserstein_distance


AMOUNT = "amount"
TARGET = "is_fraud"
Z = "z"
GROUPS = ((0, "normal"), (1, "fraud"))
TOP_PCTS = (1, 5, 10, 25)
Z_GROUPS = (("all", None), ("normal", 0), ("fraud", 1))
GAP_QUANTILES = (0.50, 0.75, 0.90, 0.95)
GAP_METRICS = ("ks_complement", "wasserstein_distance", "mean_gap") + tuple(
    f"q{round(q * 100):02d}_gap" for q in GAP_QUANTILES
)
RATE_METRICS = (
    "real_fraud_rate", "synthetic_fraud_rate", "fraud_rate_gap",
    "real_lift", "synthetic_lift", "lift_gap",
)
SHARE_METRICS = ("real_share", "synthetic_share", "share_gap")
CI_LEVEL = 0.95
PERMUTATION_CHUNK = 1000  # fixed so results do not depend on --n-jobs


def parse_levels(text: str) -> list[float]:
    return [float(value) for value in text.split(",") if value.strip()]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--real-path", type=Path, required=True,
                        help="Real reference: the rows the generator was trained on.")
    parser.add_argument("--synthetic-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--amount-column", default="amount")
    parser.add_argument("--target-column", default="is_fraud")
    parser.add_argument("--allow-negative-amount", action="store_true",
                        help="Accept negative values in the analysed column (e.g. bill amounts).")
    bins = parser.add_mutually_exclusive_group()
    bins.add_argument("--num-bins", type=int, default=10,
                      help="Equal-frequency Real-Amount quantile bins (default: 10).")
    bins.add_argument("--bin-quantiles", type=parse_levels,
                      help="Comma-separated interior Real quantile levels, e.g. "
                           "0.5,0.75,0.9,0.95. Overrides --num-bins.")
    z_options = parser.add_argument_group("Z-conditional analysis")
    z_options.add_argument("--z-column", help="Third conditioning column Z (e.g. category).")
    z_options.add_argument("--min-subgroup-n", type=int, default=50,
                           help="P(Amount | [Fraud,] Z): minimum Real and Synthetic rows "
                                "per subgroup for status 'ok' (default: 50).")
    z_options.add_argument("--min-cell-n", type=int, default=100,
                           help="P(Fraud | bin, Z): minimum Real and Synthetic total rows "
                                "per cell for status 'ok' (default: 100).")
    z_options.add_argument("--n-bootstrap", type=int, default=1000)
    z_options.add_argument("--seed", type=int, default=42)
    z_options.add_argument("--n-permutations", type=int, default=0,
                           help="Permutation-null replicates per (Z, group); 0 disables it (default).")
    z_options.add_argument("--conditional-only", action="store_true",
                           help="Only run P(Amount | Z) and P(Amount | Fraud, Z); skip all Amount-bin analyses.")
    z_options.add_argument("--n-jobs", type=int, default=1,
                           help="Worker processes for subgroup bootstraps. Results do "
                                "not depend on this value.")
    return parser.parse_args(argv)


def log(message: str) -> None:
    print(f"[{datetime.now(timezone.utc):%Y-%m-%d %H:%M:%S}Z] {message}", flush=True)


# ---------------------------------------------------------------------------
# Input handling
# ---------------------------------------------------------------------------

def read_frame(path: Path, amount_column: str, target_column: str, z_column: str | None) -> pd.DataFrame:
    """Read only the analysed columns and rename them to AMOUNT / TARGET / Z."""
    columns = {amount_column: AMOUNT, target_column: TARGET}
    if z_column:
        columns[z_column] = Z
    header = pd.read_csv(path, nrows=0).columns
    missing = sorted(set(columns) - set(header))
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")
    return pd.read_csv(path, usecols=list(columns), low_memory=False).rename(columns=columns)


def validate(frame: pd.DataFrame, name: str, allow_negative: bool = False) -> None:
    missing = {column for column in (AMOUNT, TARGET) if column not in frame}
    if missing:
        raise ValueError(f"{name} is missing required columns: {sorted(missing)}")
    amount = pd.to_numeric(frame[AMOUNT], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(amount).all() or (not allow_negative and (amount < 0).any()):
        raise ValueError(f"{name}.{AMOUNT} must be finite" + ("" if allow_negative else " and non-negative"))
    target = pd.to_numeric(frame[TARGET], errors="coerce").to_numpy(dtype=float)
    if not np.isin(target, [0, 1]).all():
        raise ValueError(f"{name}.{TARGET} must contain only 0 and 1")
    if Z in frame and frame[Z].isna().any():
        raise ValueError(f"{name}: Z column contains missing values")


def normalise_z(frame: pd.DataFrame) -> None:
    """Give Z one comparable dtype in both sources (int if integer-valued, else str)."""
    values = frame[Z]
    if pd.api.types.is_numeric_dtype(values) and np.all(np.mod(values, 1) == 0):
        frame[Z] = values.astype(np.int64)
    else:
        frame[Z] = values.astype(str)


# ---------------------------------------------------------------------------
# Real-quantile Amount bins
# ---------------------------------------------------------------------------

def quantile_levels(num_bins: int, interior: list[float] | None) -> np.ndarray:
    if interior is None:
        if num_bins < 2:
            raise ValueError("--num-bins must be at least 2")
        return np.linspace(0, 1, num_bins + 1)
    levels = np.array([0.0, *interior, 1.0])
    if not (np.diff(levels) > 0).all():
        raise ValueError("--bin-quantiles must be strictly increasing values in (0, 1)")
    return levels


def real_quantile_edges(real_amount: pd.Series, levels: np.ndarray) -> np.ndarray:
    edges = np.quantile(real_amount.astype(float), levels)
    if len(np.unique(edges)) != len(edges):
        raise ValueError("Real Amount quantiles are not unique; use fewer bins")
    return edges


def bin_labels(num_bins: int) -> list[str]:
    return [f"B{i + 1:02d}" for i in range(num_bins)]


def amount_bin_labels(amount: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Label Amount with bins [e0, e1], (e1, e2], ...; outside the Real range is explicit."""
    labels = np.array(bin_labels(len(edges) - 1), dtype=object)
    position = np.clip(np.searchsorted(edges, amount, side="left"), 1, len(edges) - 1) - 1
    result = labels[position]
    result[amount < edges[0]] = "UNDERFLOW"
    result[amount > edges[-1]] = "OVERFLOW"
    return result


def bin_frame(frame: pd.DataFrame, edges: np.ndarray) -> pd.DataFrame:
    result = frame[[AMOUNT, TARGET]].copy()
    # Values outside the Real observed range remain explicit rather than being
    # silently dropped from the joint distribution.
    result["amount_bin"] = amount_bin_labels(result[AMOUNT].to_numpy(dtype=float), edges)
    return result


def bin_metadata(edges: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "amount_bin": bin_labels(len(edges) - 1),
            "lower_bound": edges[:-1],
            "upper_bound": edges[1:],
            "interval": [
                f"[{lower:.6f}, {upper:.6f}]" for lower, upper in zip(edges[:-1], edges[1:])
            ],
            "binning_reference": "Real Amount quantiles",
        }
    )


def bin_order(edges: np.ndarray) -> list[str]:
    return ["UNDERFLOW"] + bin_labels(len(edges) - 1) + ["OVERFLOW"]


# ---------------------------------------------------------------------------
# P(Amount bin, Fraud) analysis without Z (EXP-001 outputs)
# ---------------------------------------------------------------------------

def counts_and_rates(binned: pd.DataFrame, source: str, ordered_bins: list[str]) -> pd.DataFrame:
    count = pd.crosstab(binned["amount_bin"], binned[TARGET]).reindex(
        index=ordered_bins, columns=[0, 1], fill_value=0
    )
    result = count.rename(columns={0: "normal_count", 1: "fraud_count"}).reset_index()
    result.insert(0, "source", source)
    result["total_count"] = result["normal_count"] + result["fraud_count"]
    result["fraud_rate"] = np.divide(
        result["fraud_count"], result["total_count"],
        out=np.zeros(len(result), dtype=float), where=result["total_count"].to_numpy() > 0,
    )
    return result


def amount_sums(binned: pd.DataFrame, source: str, ordered_bins: list[str]) -> pd.DataFrame:
    sums = binned.pivot_table(
        index="amount_bin", columns=TARGET, values=AMOUNT, aggfunc="sum", observed=False
    ).reindex(index=ordered_bins, columns=[0, 1], fill_value=0.0).fillna(0.0)
    result = sums.rename(columns={0: "normal_amount_sum", 1: "fraud_amount_sum"}).reset_index()
    result.insert(0, "source", source)
    result["total_amount_sum"] = result["normal_amount_sum"] + result["fraud_amount_sum"]
    return result


def class_bin_distribution(binned: pd.DataFrame, source: str, ordered_bins: list[str]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for target, group in GROUPS:
        subset = binned[binned[TARGET] == target]
        counts = subset["amount_bin"].value_counts().reindex(ordered_bins, fill_value=0)
        total = len(subset)
        for amount_bin, count in counts.items():
            rows.append({
                "source": source, "group": group, "is_fraud": target,
                "amount_bin": amount_bin, "count": int(count),
                "proportion_within_group": count / total if total else 0.0,
            })
    return pd.DataFrame(rows)


def amount_distribution_summary(real: pd.DataFrame, synthetic: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    quantiles = (0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99)
    for target, group in GROUPS:
        real_values = real.loc[real[TARGET] == target, AMOUNT].astype(float).to_numpy()
        synthetic_values = synthetic.loc[synthetic[TARGET] == target, AMOUNT].astype(float).to_numpy()
        values = {"group": group, "is_fraud": target, "real_count": len(real_values), "synthetic_count": len(synthetic_values)}
        for prefix, array in (("real", real_values), ("synthetic", synthetic_values)):
            values.update({
                f"{prefix}_mean": float(np.mean(array)), f"{prefix}_std": float(np.std(array, ddof=1)),
                f"{prefix}_min": float(np.min(array)), f"{prefix}_max": float(np.max(array)),
            })
            values.update({f"{prefix}_q{int(q * 100):02d}": float(np.quantile(array, q)) for q in quantiles})
        values["ks_statistic"] = float(ks_2samp(real_values, synthetic_values).statistic)
        values["wasserstein_distance"] = float(wasserstein_distance(real_values, synthetic_values))
        rows.append(values)
    return pd.DataFrame(rows)


def top_concentration(frame: pd.DataFrame, source: str) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for target, group in GROUPS:
        amounts = np.sort(frame.loc[frame[TARGET] == target, AMOUNT].astype(float).to_numpy())[::-1]
        total = float(amounts.sum())
        for pct in TOP_PCTS:
            top_rows = int(np.ceil(len(amounts) * pct / 100))
            top_sum = float(amounts[:top_rows].sum())
            rows.append({
                "source": source, "group": group, "is_fraud": target,
                "top_percent": pct, "group_rows": len(amounts), "top_rows_ceil": top_rows,
                "group_amount_sum": total, "top_amount_sum": top_sum,
                "amount_concentration": top_sum / total if total else 0.0,
            })
    return pd.DataFrame(rows)


def joint_distances(real_binned: pd.DataFrame, synthetic_binned: pd.DataFrame, ordered_bins: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    cells = pd.MultiIndex.from_product([ordered_bins, [0, 1]], names=["amount_bin", TARGET])
    def probabilities(frame: pd.DataFrame) -> np.ndarray:
        return frame.groupby(["amount_bin", TARGET], observed=False).size().reindex(cells, fill_value=0).to_numpy(dtype=float) / len(frame)
    real_p, synthetic_p = probabilities(real_binned), probabilities(synthetic_binned)
    js_distance = float(jensenshannon(real_p, synthetic_p, base=2))
    joint = pd.DataFrame({
        "amount_bin": [index[0] for index in cells], TARGET: [index[1] for index in cells],
        "real_probability": real_p, "synthetic_probability": synthetic_p,
        "absolute_difference": np.abs(real_p - synthetic_p),
    })
    metrics = pd.DataFrame([{
        "metric": "Jensen-Shannon divergence (base 2)", "value": js_distance ** 2,
        "definition": "Squared Jensen-Shannon distance between P(Amount bin, is_fraud)",
    }, {
        "metric": "Jensen-Shannon distance (base 2)", "value": js_distance,
        "definition": "sqrt(JSD); 0 indicates identical joint distributions",
    }, {
        "metric": "Total variation distance", "value": float(0.5 * np.abs(real_p - synthetic_p).sum()),
        "definition": "0.5 × L1 distance between P(Amount bin, is_fraud)",
    }])
    return metrics, joint


def base_report(amount_label: str, edges: np.ndarray, distributions: pd.DataFrame, concentration: pd.DataFrame, distances: pd.DataFrame) -> str:
    fraud = distributions.loc[distributions["group"] == "fraud"].iloc[0]
    normal = distributions.loc[distributions["group"] == "normal"].iloc[0]
    concentration_wide = concentration.pivot(index=["group", "top_percent"], columns="source", values="amount_concentration").reset_index()
    concentration_wide["absolute_difference"] = abs(concentration_wide["Real"] - concentration_wide["Synthetic"])
    largest = concentration_wide.loc[concentration_wide["absolute_difference"].idxmax()]
    return f"""# Amount--Fraud Structure Fidelity

Real `{amount_label}` quantiles define {len(edges) - 1} fixed bins.  The exact edges are in `real_amount_bin_definitions.csv`; the same edges are applied to Synthetic. `UNDERFLOW` and `OVERFLOW` rows are retained if Synthetic falls outside the Real observed range.

## Conditional Amount distributions

- Normal: KS={normal['ks_statistic']:.4f}, Wasserstein={normal['wasserstein_distance']:.4f}
- Fraud: KS={fraud['ks_statistic']:.4f}, Wasserstein={fraud['wasserstein_distance']:.4f}

Fraud has substantially fewer observations, so bin-level Fraud differences should be interpreted together with the raw counts in `bin_counts_and_fraud_rates.csv`.

## Amount concentration

The largest Real-vs-Synthetic difference is `{largest['group']}` top {int(largest['top_percent'])}%: {largest['absolute_difference']:.2%} percentage points. Concentration is the share of that group's total Amount contributed by its highest-Amount transactions; ties are handled by taking `ceil(group rows × percentile)` rows.

## Joint distribution

{distances.to_markdown(index=False, floatfmt='.6f')}

`amount_bin_is_fraud_joint_distribution.csv` contains the cell-level probabilities used by these distances. A distance of zero would mean that both Amount-bin allocation and overall fraud prevalence match exactly.
"""


# ---------------------------------------------------------------------------
# Shared helpers for the Z analysis
# ---------------------------------------------------------------------------

def ci_bounds(draws: np.ndarray, axis: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Percentile CI ignoring replicates where the statistic is undefined (NaN)."""
    alpha = (1 - CI_LEVEL) / 2 * 100
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN cells stay NaN
        return (np.nanpercentile(draws, alpha, axis=axis),
                np.nanpercentile(draws, 100 - alpha, axis=axis))


def sample_status(real_n: int, synthetic_n: int, minimum: int) -> str:
    if min(real_n, synthetic_n) == 0:
        return "empty"
    return "ok" if min(real_n, synthetic_n) >= minimum else "insufficient_sample"


def run_parallel(function, argument_list: list[tuple], n_jobs: int) -> list:
    if n_jobs <= 1:
        return [function(*arguments) for arguments in argument_list]
    with ProcessPoolExecutor(max_workers=n_jobs) as pool:
        return list(pool.map(function, *zip(*argument_list)))


# ---------------------------------------------------------------------------
# Stages C/D: P(Amount | Z) and P(Amount | Fraud, Z)
# ---------------------------------------------------------------------------

def ks_statistic(real_sorted: np.ndarray, synthetic_sorted: np.ndarray) -> float:
    """Two-sample KS statistic of sorted arrays (same value as scipy's ks_2samp)."""
    grid = np.concatenate([real_sorted, synthetic_sorted])
    real_cdf = np.searchsorted(real_sorted, grid, side="right") / len(real_sorted)
    synthetic_cdf = np.searchsorted(synthetic_sorted, grid, side="right") / len(synthetic_sorted)
    return float(np.max(np.abs(real_cdf - synthetic_cdf)))


def amount_gap_metrics(real_values: np.ndarray, synthetic_values: np.ndarray) -> dict[str, float]:
    """Real-vs-Synthetic Amount distribution metrics; gaps are Synthetic − Real."""
    real_sorted, synthetic_sorted = np.sort(real_values), np.sort(synthetic_values)
    metrics = {
        "ks_complement": 1.0 - ks_statistic(real_sorted, synthetic_sorted),
        "wasserstein_distance": float(wasserstein_distance(real_sorted, synthetic_sorted)),
        "mean_gap": float(synthetic_sorted.mean() - real_sorted.mean()),
    }
    for q in GAP_QUANTILES:
        metrics[f"q{round(q * 100):02d}_gap"] = float(
            np.quantile(synthetic_sorted, q) - np.quantile(real_sorted, q)
        )
    return metrics


def bootstrap_amount_gap_metrics(
    real_values: np.ndarray, synthetic_values: np.ndarray, replicates: int, seed: np.random.SeedSequence
) -> dict[str, np.ndarray]:
    """Resample Real and Synthetic independently within one subgroup."""
    rng = np.random.default_rng(seed)
    draws = {metric: np.empty(replicates) for metric in GAP_METRICS}
    for index in range(replicates):
        metrics = amount_gap_metrics(
            real_values[rng.integers(0, len(real_values), size=len(real_values))],
            synthetic_values[rng.integers(0, len(synthetic_values), size=len(synthetic_values))],
        )
        for metric, value in metrics.items():
            draws[metric][index] = value
    return draws


def ks_from_sorted_labels(is_real: np.ndarray, tie_end: np.ndarray, real_n: int, synthetic_n: int) -> float:
    """KS D from Real/Synthetic labels laid out in pooled sorted order (ECDFs compared at tie ends)."""
    real_cumulative = np.cumsum(is_real)[tie_end]
    synthetic_cumulative = tie_end + 1 - real_cumulative
    return float(np.max(np.abs(real_cumulative / real_n - synthetic_cumulative / synthetic_n)))


def pooled_layout(real_values: np.ndarray, synthetic_values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Observed labels in pooled sorted order and the last index of every tie group."""
    pooled = np.concatenate([real_values, synthetic_values])
    order = np.argsort(pooled, kind="stable")
    sorted_pooled = pooled[order]
    tie_end = np.flatnonzero(np.r_[sorted_pooled[1:] != sorted_pooled[:-1], True])
    return (order < len(real_values)).astype(np.int64), tie_end


def permutation_null_chunk(
    real_values: np.ndarray, synthetic_values: np.ndarray, permutations: int, seed: np.random.SeedSequence
) -> np.ndarray:
    """Null KS D values: random Real/Synthetic relabelling of the pooled rows, sizes kept fixed."""
    labels, tie_end = pooled_layout(real_values, synthetic_values)
    rng = np.random.default_rng(seed)
    real_n, synthetic_n = len(real_values), len(synthetic_values)
    return np.array([ks_from_sorted_labels(rng.permutation(labels), tie_end, real_n, synthetic_n)
                     for _ in range(permutations)])


def permutation_summary(real_values: np.ndarray, synthetic_values: np.ndarray, null: np.ndarray) -> dict[str, float]:
    labels, tie_end = pooled_layout(real_values, synthetic_values)
    observed = ks_from_sorted_labels(labels, tie_end, len(real_values), len(synthetic_values))
    # Tolerance guards against float noise when a null D equals the observed D.
    exceed = int(np.sum(null >= observed - 1e-12))
    return {
        "ks_distance": observed, "null_d_mean": float(null.mean()), "null_d_sd": float(null.std(ddof=1)),
        "null_d_q95": float(np.quantile(null, 0.95)), "excess_d": observed - float(null.mean()),
        "p_perm": (1 + exceed) / (1 + len(null)), "n_permutations": len(null),
    }


def bh_adjust(p_values: pd.Series) -> pd.Series:
    """Benjamini-Hochberg adjusted p-values; NaN entries are left out of the family."""
    result = pd.Series(np.nan, index=p_values.index)
    valid = p_values.notna()
    if valid.any():
        result[valid] = false_discovery_control(p_values[valid].to_numpy(), method="bh")
    return result


def amount_by_subgroup(frame: pd.DataFrame) -> dict[tuple[object, str], np.ndarray]:
    groups: dict[tuple[object, str], np.ndarray] = {}
    for z_value, subset in frame.groupby(Z):
        groups[(z_value, "all")] = subset[AMOUNT].to_numpy(dtype=float)
    for (z_value, target), subset in frame.groupby([Z, TARGET]):
        groups[(z_value, dict(GROUPS)[target])] = subset[AMOUNT].to_numpy(dtype=float)
    return groups


def amount_conditional_by_z(
    real: pd.DataFrame, synthetic: pd.DataFrame, z_values: list, min_n: int,
    replicates: int, seed: np.random.SeedSequence, n_jobs: int,
    permutations: int = 0, permutation_seed: np.random.SeedSequence | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    real_groups, synthetic_groups = amount_by_subgroup(real), amount_by_subgroup(synthetic)
    empty = np.empty(0, dtype=float)
    keys = [(z_value, group, target) for z_value in z_values for group, target in Z_GROUPS]
    seeds = seed.spawn(len(keys))
    rows, bootstrap_keys, bootstrap_args = [], [], []
    for (z_value, group, target), child_seed in zip(keys, seeds):
        real_values = real_groups.get((z_value, group), empty)
        synthetic_values = synthetic_groups.get((z_value, group), empty)
        row: dict[str, object] = {
            "stage": "C: P(Amount | Z)" if target is None else "D: P(Amount | Fraud, Z)",
            Z: z_value, "group": group, "is_fraud": "" if target is None else target,
            "real_n": len(real_values), "synthetic_n": len(synthetic_values),
            "sample_status": sample_status(len(real_values), len(synthetic_values), min_n),
        }
        for prefix, values in (("real", real_values), ("synthetic", synthetic_values)):
            row[f"{prefix}_mean"] = float(values.mean()) if len(values) else np.nan
            for q in GAP_QUANTILES:
                row[f"{prefix}_q{round(q * 100):02d}"] = float(np.quantile(values, q)) if len(values) else np.nan
        if len(real_values) and len(synthetic_values):
            row.update(amount_gap_metrics(real_values, synthetic_values))
        else:
            row.update({metric: np.nan for metric in GAP_METRICS})
        rows.append(row)
        if min(len(real_values), len(synthetic_values)) >= 2:
            bootstrap_keys.append(len(rows) - 1)
            bootstrap_args.append((real_values, synthetic_values, replicates, child_seed))

    log(f"C/D bootstrap: {len(bootstrap_args)} subgroups × {replicates} replicates, n_jobs={n_jobs}")
    draws_list = run_parallel(bootstrap_amount_gap_metrics, bootstrap_args, n_jobs)

    if permutations > 0:
        # One task per (subgroup, fixed-size chunk); each chunk has its own spawned seed.
        subgroup_seeds = permutation_seed.spawn(len(bootstrap_keys))
        tasks, owners = [], []
        for row_index, (real_values, synthetic_values, _, _), subgroup_seed in zip(
                bootstrap_keys, bootstrap_args, subgroup_seeds):
            sizes = [PERMUTATION_CHUNK] * (permutations // PERMUTATION_CHUNK)
            if permutations % PERMUTATION_CHUNK:
                sizes.append(permutations % PERMUTATION_CHUNK)
            for size, chunk_seed in zip(sizes, subgroup_seed.spawn(len(sizes))):
                tasks.append((real_values, synthetic_values, size, chunk_seed))
                owners.append(row_index)
        log(f"C/D permutation null: {len(bootstrap_keys)} subgroups × {permutations} permutations "
            f"({len(tasks)} chunks), n_jobs={n_jobs}")
        chunks = run_parallel(permutation_null_chunk, tasks, n_jobs)
        for row_index, (real_values, synthetic_values, _, _) in zip(bootstrap_keys, bootstrap_args):
            null = np.concatenate([chunk for owner, chunk in zip(owners, chunks) if owner == row_index])
            rows[row_index].update(permutation_summary(real_values, synthetic_values, null))

    observed = pd.DataFrame(rows)
    if permutations > 0:
        observed["p_perm_bh_within_group"] = observed.groupby("group", group_keys=False)["p_perm"].apply(bh_adjust)
    ci_rows = []
    for row_index, draws in zip(bootstrap_keys, draws_list):
        row = rows[row_index]
        for metric in GAP_METRICS:
            values = draws[metric]
            lower, upper = ci_bounds(values)
            ci_rows.append({
                "stage": row["stage"], Z: row[Z], "group": row["group"],
                "sample_status": row["sample_status"], "metric": metric,
                "observed_value": row[metric], "ci_lower": float(lower), "ci_upper": float(upper),
                "bootstrap_mean": float(np.mean(values)), "bootstrap_std": float(np.std(values, ddof=1)),
                "bootstrap_replicates": replicates,
            })
    return observed, pd.DataFrame(ci_rows)


# ---------------------------------------------------------------------------
# Stage E: P(Fraud | Amount bin, Z), lift and P(Z, Amount bin | class)
# ---------------------------------------------------------------------------

def z_bin_edges(real: pd.DataFrame, z_values: list, levels: np.ndarray, mode: str,
                global_edges: np.ndarray) -> tuple[dict, pd.DataFrame]:
    """Real-quantile edges per Z value: shared global edges or computed within each Z."""
    edges_by_z, rows = {}, []
    for z_value in z_values:
        if mode == "global":
            edges, used_levels, source_rows = global_edges, levels, len(real)
        else:
            amounts = real.loc[real[Z] == z_value, AMOUNT].to_numpy(dtype=float)
            if len(amounts) == 0:
                continue  # Synthetic-only Z value: no Real edges exist
            raw = np.quantile(amounts, levels)
            # Ties in a small Z group can collapse quantiles; keep the first level per edge.
            edges, first = np.unique(raw, return_index=True)
            if len(edges) < 2:
                continue
            used_levels, source_rows = levels[first], len(amounts)
        edges_by_z[z_value] = edges
        for index, label in enumerate(bin_labels(len(edges) - 1)):
            rows.append({
                Z: z_value, "amount_bin": label,
                "lower_quantile": used_levels[index], "upper_quantile": used_levels[index + 1],
                "lower_bound": edges[index], "upper_bound": edges[index + 1],
                "binning_reference": "Real global Amount quantiles" if mode == "global"
                else "Real Amount quantiles within Z value",
                "real_rows_used_for_edges": source_rows,
                "edges_deduplicated": len(edges) != len(levels),
            })
    return edges_by_z, pd.DataFrame(rows)


def label_by_z(frame: pd.DataFrame, edges_by_z: dict) -> np.ndarray:
    labels = np.full(len(frame), "UNSEEN_Z", dtype=object)
    z_array = frame[Z].to_numpy()
    amount = frame[AMOUNT].to_numpy(dtype=float)
    for z_value, edges in edges_by_z.items():
        mask = z_array == z_value
        labels[mask] = amount_bin_labels(amount[mask], edges)
    return labels


def cell_counts(frame: pd.DataFrame, labels: np.ndarray, z_values: list, ordered_bins: list[str]) -> np.ndarray:
    """Counts with shape (Z, bin, class)."""
    index = pd.MultiIndex.from_product([z_values, ordered_bins, [0, 1]])
    counts = (pd.DataFrame({"z": frame[Z].to_numpy(), "bin": labels, "y": frame[TARGET].to_numpy()})
              .value_counts().reindex(index, fill_value=0))
    return counts.to_numpy(dtype=np.int64).reshape(len(z_values), len(ordered_bins), 2)


def structure_statistics(counts: np.ndarray) -> dict[str, np.ndarray]:
    """counts[..., Z, bin, class] → per-cell stats; an extra last bin column holds 'ALL' (Z total)."""
    counts = counts.astype(float)
    with_all = np.concatenate([counts, counts.sum(axis=-2, keepdims=True)], axis=-2)
    with np.errstate(divide="ignore", invalid="ignore"):
        total = with_all.sum(axis=-1)
        rate = with_all[..., 1] / total
        overall = counts[..., 1].sum(axis=(-2, -1)) / counts.sum(axis=(-3, -2, -1))
        class_total = counts.sum(axis=(-3, -2))
        return {
            "total": total, "fraud": with_all[..., 1], "fraud_rate": rate,
            "lift": rate / overall[..., None, None], "overall_rate": overall,
            "share": with_all / class_total[..., None, None, :],
        }


def js_divergence(p: np.ndarray, q: np.ndarray, axis: int = -1) -> np.ndarray:
    m = (p + q) / 2
    with np.errstate(divide="ignore", invalid="ignore"):
        kl_p = np.where(p > 0, p * np.log2(p / m), 0.0).sum(axis=axis)
        kl_q = np.where(q > 0, q * np.log2(q / m), 0.0).sum(axis=axis)
    return (kl_p + kl_q) / 2


def share_distances(real_share: np.ndarray, synthetic_share: np.ndarray, class_index: int) -> dict[str, np.ndarray]:
    """Distances between P(Z, bin | class) and between P(Z | class); leading axes are kept."""
    real_cells = real_share[..., :-1, class_index].reshape(*real_share.shape[:-3], -1)
    synthetic_cells = synthetic_share[..., :-1, class_index].reshape(*synthetic_share.shape[:-3], -1)
    real_z, synthetic_z = real_share[..., -1, class_index], synthetic_share[..., -1, class_index]
    return {
        "tvd_z_bin_share": 0.5 * np.abs(real_cells - synthetic_cells).sum(axis=-1),
        "jsd_z_bin_share": js_divergence(real_cells, synthetic_cells),
        "tvd_z_share": 0.5 * np.abs(real_z - synthetic_z).sum(axis=-1),
    }


def bootstrap_counts(counts: np.ndarray, replicates: int, seed: np.random.SeedSequence) -> np.ndarray:
    """Row bootstrap of a full dataset, done exactly as multinomial resampling of its cell counts."""
    flat = counts.ravel().astype(float)
    draws = np.random.default_rng(seed).multinomial(int(flat.sum()), flat / flat.sum(), size=replicates)
    return draws.reshape(replicates, *counts.shape)


def risk_structure_by_z(
    real: pd.DataFrame, synthetic: pd.DataFrame, z_values: list, edges_by_z: dict,
    definitions: pd.DataFrame, min_cell_n: int, replicates: int, seed: np.random.SeedSequence,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    real_labels, synthetic_labels = label_by_z(real, edges_by_z), label_by_z(synthetic, edges_by_z)
    max_bins = max(len(edges) - 1 for edges in edges_by_z.values())
    ordered_bins = ["UNDERFLOW"] + bin_labels(max_bins) + ["OVERFLOW"]
    if (real_labels == "UNSEEN_Z").any() or (synthetic_labels == "UNSEEN_Z").any():
        ordered_bins.append("UNSEEN_Z")
    real_counts = cell_counts(real, real_labels, z_values, ordered_bins)
    synthetic_counts = cell_counts(synthetic, synthetic_labels, z_values, ordered_bins)

    real_seed, synthetic_seed = seed.spawn(2)
    real_stats = structure_statistics(real_counts)
    synthetic_stats = structure_statistics(synthetic_counts)
    real_boot = structure_statistics(bootstrap_counts(real_counts, replicates, real_seed))
    synthetic_boot = structure_statistics(bootstrap_counts(synthetic_counts, replicates, synthetic_seed))

    def derived(real_part: dict, synthetic_part: dict) -> dict[str, np.ndarray]:
        return {
            "real_fraud_rate": real_part["fraud_rate"], "synthetic_fraud_rate": synthetic_part["fraud_rate"],
            "fraud_rate_gap": synthetic_part["fraud_rate"] - real_part["fraud_rate"],
            "real_lift": real_part["lift"], "synthetic_lift": synthetic_part["lift"],
            "lift_gap": synthetic_part["lift"] - real_part["lift"],
            "real_share": real_part["share"], "synthetic_share": synthetic_part["share"],
            "share_gap": synthetic_part["share"] - real_part["share"],
        }
    observed, boot = derived(real_stats, synthetic_stats), derived(real_boot, synthetic_boot)
    bounds = {metric: ci_bounds(boot[metric]) for metric in observed}

    range_lookup = definitions.set_index([Z, "amount_bin"])[["lower_bound", "upper_bound"]]
    all_bins = ordered_bins + ["ALL"]
    rate_rows, share_rows = [], []
    for zi, z_value in enumerate(z_values):
        for bi, amount_bin in enumerate(all_bins):
            lower, upper = (range_lookup.loc[(z_value, amount_bin)]
                            if (z_value, amount_bin) in range_lookup.index else (np.nan, np.nan))
            real_total, synthetic_total = int(real_stats["total"][zi, bi]), int(synthetic_stats["total"][zi, bi])
            common = {Z: z_value, "amount_bin": amount_bin, "amount_lower": lower, "amount_upper": upper,
                      "cell_status": sample_status(real_total, synthetic_total, min_cell_n)}
            rate_row = {**common, "real_total": real_total, "real_fraud": int(real_stats["fraud"][zi, bi]),
                        "synthetic_total": synthetic_total, "synthetic_fraud": int(synthetic_stats["fraud"][zi, bi])}
            for metric in RATE_METRICS:
                rate_row[metric] = observed[metric][zi, bi]
                rate_row[f"{metric}_ci_lower"] = bounds[metric][0][zi, bi]
                rate_row[f"{metric}_ci_upper"] = bounds[metric][1][zi, bi]
            rate_rows.append(rate_row)
            for class_index, group in GROUPS:
                share_row = {**common, "group": group,
                             "real_count": int(real_counts.sum(axis=1)[zi, class_index]) if amount_bin == "ALL"
                             else int(real_counts[zi, bi, class_index]),
                             "synthetic_count": int(synthetic_counts.sum(axis=1)[zi, class_index]) if amount_bin == "ALL"
                             else int(synthetic_counts[zi, bi, class_index])}
                for metric in SHARE_METRICS:
                    share_row[metric] = observed[metric][zi, bi, class_index]
                    share_row[f"{metric}_ci_lower"] = bounds[metric][0][zi, bi, class_index]
                    share_row[f"{metric}_ci_upper"] = bounds[metric][1][zi, bi, class_index]
                share_rows.append(share_row)

    distance_rows = []
    for name, stats, boot_stats in (("real_overall_fraud_rate", real_stats, real_boot),
                                    ("synthetic_overall_fraud_rate", synthetic_stats, synthetic_boot)):
        lower, upper = ci_bounds(boot_stats["overall_rate"])
        distance_rows.append({"quantity": name, "group": "all", "observed_value": float(stats["overall_rate"]),
                              "ci_lower": float(lower), "ci_upper": float(upper)})
    for class_index, group in GROUPS:
        point = share_distances(real_stats["share"], synthetic_stats["share"], class_index)
        draws = share_distances(real_boot["share"], synthetic_boot["share"], class_index)
        for name, value in point.items():
            lower, upper = ci_bounds(draws[name])
            distance_rows.append({"quantity": name, "group": group, "observed_value": float(value),
                                  "ci_lower": float(lower), "ci_upper": float(upper)})
    return pd.DataFrame(rate_rows), pd.DataFrame(share_rows), pd.DataFrame(distance_rows)


def z_report(z_label: str, conditional: pd.DataFrame, conditional_ci: pd.DataFrame,
             results: dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]], args: argparse.Namespace) -> str:
    ks_ci = conditional_ci[conditional_ci["metric"] == "ks_complement"].set_index([Z, "group"])
    fraud = conditional[conditional["group"] == "fraud"].copy()
    fraud["ks_complement_95ci"] = [
        f"[{ks_ci.loc[(z, 'fraud'), 'ci_lower']:.4f}, {ks_ci.loc[(z, 'fraud'), 'ci_upper']:.4f}]"
        if (z, "fraud") in ks_ci.index else "" for z in fraud[Z]
    ]
    permutation_columns = [column for column in ("excess_d", "p_perm", "p_perm_bh_within_group") if column in fraud]
    fraud = fraud.sort_values("ks_complement")[[Z, "real_n", "synthetic_n", "sample_status", "ks_complement",
                                                "ks_complement_95ci", *permutation_columns,
                                                "wasserstein_distance", "q50_gap", "q90_gap"]]
    normal = conditional[conditional["group"] == "normal"]
    sections = [f"""
---

# Z-conditional analysis (Z = `{z_label}`)

Bootstrap: {args.n_bootstrap} replicates, percentile {CI_LEVEL:.0%} CI, seed {args.seed}. Gaps are Synthetic − Real.

## D: P(Amount | Fraud, {z_label}) — fraud group, sorted by KS complement

Subgroups need Real n ≥ {args.min_subgroup_n} and Synthetic n ≥ {args.min_subgroup_n} for `ok`. All subgroups are kept.
Normal group KS complement: min {normal['ks_complement'].min():.4f}, median {normal['ks_complement'].median():.4f}.
Full tables: `z_amount_conditional.csv`, `z_amount_conditional_bootstrap_ci.csv`.

{fraud.rename(columns={Z: z_label}).to_markdown(index=False, floatfmt='.4f')}
"""]
    for mode, (rates, _, distances) in results.items():
        ok = rates[(rates["cell_status"] == "ok") & (rates["amount_bin"] != "ALL")].copy()
        ok["abs_lift_gap"] = ok["lift_gap"].abs()
        top = ok.nlargest(10, "abs_lift_gap")[[Z, "amount_bin", "amount_lower", "amount_upper", "real_total",
                                               "real_fraud_rate", "synthetic_fraud_rate", "real_lift",
                                               "synthetic_lift", "lift_gap"]]
        sections.append(f"""
## E ({mode} bins): P(Fraud | Amount bin, {z_label})

Cells need Real and Synthetic total rows ≥ {args.min_cell_n} for `ok`; {len(ok)} of {int((rates['amount_bin'] != 'ALL').sum())} bin cells are `ok`.
Lift = cell fraud rate / overall fraud rate of the same source. Full tables: `z_bin_fraud_rates_{mode}.csv`, `z_bin_class_shares_{mode}.csv`.

### Distances of P({z_label}, bin | class) and P({z_label} | class)

{distances.to_markdown(index=False, floatfmt='.6f')}

### Ten `ok` cells with the largest |lift gap|

{top.rename(columns={Z: z_label}).to_markdown(index=False, floatfmt='.4f')}
""")
    return "".join(sections)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def base_analysis(real: pd.DataFrame, synthetic: pd.DataFrame, output_dir: Path,
                  args: argparse.Namespace, metadata: dict) -> tuple[str, np.ndarray, np.ndarray]:
    """P(Amount bin, Fraud) outputs without Z (the original EXP-001 analysis)."""
    levels = quantile_levels(args.num_bins, args.bin_quantiles)
    edges = real_quantile_edges(real[AMOUNT], levels)
    ordered_bins = bin_order(edges)
    real_binned, synthetic_binned = bin_frame(real, edges), bin_frame(synthetic, edges)

    bin_metadata(edges).to_csv(output_dir / "real_amount_bin_definitions.csv", index=False)
    pd.concat([counts_and_rates(real_binned, "Real", ordered_bins), counts_and_rates(synthetic_binned, "Synthetic", ordered_bins)]).to_csv(output_dir / "bin_counts_and_fraud_rates.csv", index=False)
    pd.concat([amount_sums(real_binned, "Real", ordered_bins), amount_sums(synthetic_binned, "Synthetic", ordered_bins)]).to_csv(output_dir / "bin_amount_sums.csv", index=False)
    pd.concat([class_bin_distribution(real_binned, "Real", ordered_bins), class_bin_distribution(synthetic_binned, "Synthetic", ordered_bins)]).to_csv(output_dir / "class_amount_bin_distribution.csv", index=False)
    distributions = amount_distribution_summary(real, synthetic)
    distributions.to_csv(output_dir / "class_amount_distribution_summary.csv", index=False)
    concentration = pd.concat([top_concentration(real, "Real"), top_concentration(synthetic, "Synthetic")])
    concentration.to_csv(output_dir / "top_amount_concentration.csv", index=False)
    distances, joint = joint_distances(real_binned, synthetic_binned, ordered_bins)
    distances.to_csv(output_dir / "amount_bin_is_fraud_joint_distances.csv", index=False)
    joint.to_csv(output_dir / "amount_bin_is_fraud_joint_distribution.csv", index=False)
    log("Base P(Amount bin, Fraud) outputs written")

    metadata.update({
        "amount_bins": len(edges) - 1,
        "binning": "Real Amount quantiles; same fixed edges applied to Synthetic", "top_percentages": list(TOP_PCTS),
        "joint_distribution": "P(Amount bin, is_fraud)",
        "bin_quantile_levels": [round(float(level), 10) for level in levels],
    })
    print("\nConditional Amount distribution summary")
    print(distributions.to_string(index=False, float_format=lambda value: f"{value:.6f}"))
    print("\nJoint distances")
    print(distances.to_string(index=False, float_format=lambda value: f"{value:.6f}"))
    return base_report(args.amount_column, edges, distributions, concentration, distances), edges, levels


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.conditional_only and not args.z_column:
        raise ValueError("--conditional-only requires --z-column")
    real_path, synthetic_path, output_dir = (args.real_path.resolve(), args.synthetic_path.resolve(), args.output_dir.resolve())
    log(f"Reading Real {real_path} and Synthetic {synthetic_path}")
    real = read_frame(real_path, args.amount_column, args.target_column, args.z_column)
    synthetic = read_frame(synthetic_path, args.amount_column, args.target_column, args.z_column)
    validate(real, "Real", args.allow_negative_amount)
    validate(synthetic, "Synthetic", args.allow_negative_amount)
    real[AMOUNT], synthetic[AMOUNT] = real[AMOUNT].astype(float), synthetic[AMOUNT].astype(float)
    real[TARGET], synthetic[TARGET] = real[TARGET].astype(int), synthetic[TARGET].astype(int)
    output_dir.mkdir(parents=True, exist_ok=True)

    metadata = {
        "comparison": "TabDiff train Real vs final synthetic", "real_path": str(real_path), "synthetic_path": str(synthetic_path),
        "real_rows": len(real), "synthetic_rows": len(synthetic), "external_test_or_holdout_loaded": False,
        "amount_column": args.amount_column, "target_column": args.target_column,
    }
    if args.conditional_only:
        report = f"# Conditional distribution fidelity of `{args.amount_column}`\n"
        metadata["conditional_only"] = True
    else:
        report, edges, levels = base_analysis(real, synthetic, output_dir, args, metadata)

    if args.z_column:
        def z_named(frame: pd.DataFrame) -> pd.DataFrame:
            return frame.rename(columns={Z: args.z_column})

        normalise_z(real)
        normalise_z(synthetic)
        z_values = sorted(set(real[Z]) | set(synthetic[Z]))
        root_seed = np.random.SeedSequence(args.seed)
        # Spawned children are indexed, so adding the 4th keeps the first three (EXP-003) unchanged.
        conditional_seed, global_seed, within_seed, permutation_seed = root_seed.spawn(4)

        log(f"Z = {args.z_column}: {len(z_values)} values")
        conditional, conditional_ci = amount_conditional_by_z(
            real, synthetic, z_values, args.min_subgroup_n, args.n_bootstrap, conditional_seed, args.n_jobs,
            args.n_permutations, permutation_seed)
        z_named(conditional).to_csv(output_dir / "z_amount_conditional.csv", index=False)
        z_named(conditional_ci).to_csv(output_dir / "z_amount_conditional_bootstrap_ci.csv", index=False)
        log("C/D outputs written")

        results = {}
        bin_modes = () if args.conditional_only else (("global", global_seed), ("within_z", within_seed))
        for mode, mode_seed in bin_modes:
            edges_by_z, definitions = z_bin_edges(real, z_values, levels, mode, edges)
            rates, shares, share_dist = risk_structure_by_z(
                real, synthetic, z_values, edges_by_z, definitions, args.min_cell_n, args.n_bootstrap, mode_seed)
            z_named(definitions).to_csv(output_dir / f"z_bin_definitions_{mode}.csv", index=False)
            z_named(rates).to_csv(output_dir / f"z_bin_fraud_rates_{mode}.csv", index=False)
            z_named(shares).to_csv(output_dir / f"z_bin_class_shares_{mode}.csv", index=False)
            share_dist.to_csv(output_dir / f"z_bin_distances_{mode}.csv", index=False)
            results[mode] = (rates, shares, share_dist)
            log(f"E outputs written ({mode} bins)")

        report += z_report(args.z_column, conditional, conditional_ci, results, args)
        metadata.update({
            "z_column": args.z_column, "z_values": [str(value) for value in z_values],
            "min_subgroup_n": args.min_subgroup_n, "min_cell_n": args.min_cell_n,
            "n_bootstrap": args.n_bootstrap, "ci_level": CI_LEVEL, "ci_method": "percentile",
            "seed": args.seed,
            "seed_derivation": "numpy SeedSequence(seed).spawn(4): C/D subgroups, global-bin E, within-Z E, permutation null",
            "subgroup_bootstrap": "Real and Synthetic resampled independently within each (Z, group)",
            "cell_bootstrap": "Real and Synthetic resampled independently as whole datasets (multinomial cell counts)",
            "gap_direction": "Synthetic - Real",
            "prevalence_adjustment": "fraud-rate lift and P(Z, bin | class); no downsampling",
        })
        if args.n_permutations > 0:
            metadata.update({
                "n_permutations": args.n_permutations, "permutation_chunk": PERMUTATION_CHUNK,
                "permutation_null": "pooled Real+Synthetic subgroup rows randomly relabelled; Real/Synthetic sizes kept",
                "excess_d": "observed KS D - mean null KS D",
                "p_perm": "(1 + #{null D >= observed D}) / (1 + n_permutations)",
                "p_perm_bh_within_group": "Benjamini-Hochberg within this run, separately per group (all / normal / fraud)",
            })

    metadata["created_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    (output_dir / "README.md").write_text(report, encoding="utf-8")
    (output_dir / "run_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"OUTPUT_DIR: {output_dir}")


if __name__ == "__main__":
    main()
