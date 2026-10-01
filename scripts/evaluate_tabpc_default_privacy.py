"""DCR Overfitting and DCR-based MIA for main TabPC / Default.

The existing External Real Test is reused as a *non-dedicated* non-member
control with user approval. Rows exactly equal to any record exposed in the
official Train+Validation pool are excluded from the non-member control.
No model selection, threshold selection, retraining, or resampling is done.
"""

from __future__ import annotations

import hashlib
import json
import random
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import sdmetrics
from sdmetrics.single_table import DCROverfittingProtection
from sdmetrics.single_table.privacy.dcr_utils import calculate_dcr
from sklearn.metrics import roc_auc_score


ROOT = Path(__file__).resolve().parents[1]
SCHEMA = ROOT / "data/processed/default_credit/tabpc_schema.json"
TRAIN = ROOT / "data/processed/default_credit/train.csv"
VALIDATION = ROOT / "data/processed/default_credit/validation.csv"
TEST = ROOT / "data/processed/default_credit/test.csv"
SYNTHETIC = ROOT / "data/synthetic/default_credit/tabpc_main_best_24300.csv"
EXACT = ROOT / "results/privacy/default_credit/tabpc_main/exact_match_summary.json"
OUT = ROOT / "results/privacy/default_credit/tabpc_main"
TABLE = "default_credit"
SEED = 42
SUBSAMPLE = 1000
ITERATIONS = 20
BOOTSTRAPS = 1000
QUERY_BATCH = 64
REFERENCE_BATCH = 1024


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def check(frame: pd.DataFrame, name: str, expected: int, columns: list[str], numerical: list[str], target: str) -> None:
    if frame.shape != (expected, len(columns)) or frame.columns.tolist() != columns:
        raise ValueError(f"{name} shape/columns differ from fixed schema")
    if frame.isna().any().any() or not np.isfinite(frame[numerical].to_numpy(float)).all():
        raise ValueError(f"{name} contains missing/nonfinite numerical values")
    if set(frame[target].unique().tolist()) != {0, 1}:
        raise ValueError(f"{name} target is not binary 0/1")


def exclude_seen_value_rows(train: pd.DataFrame, validation: pd.DataFrame,
                            test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    # A transaction's source row identity is unavailable. Exclusion therefore
    # uses exact observed feature+target equality, not an assumed person ID.
    seen = pd.concat([train, validation], ignore_index=True)
    seen_keys = set(map(tuple, seen.to_numpy(dtype=np.float64)))
    exposed = np.array([tuple(row) in seen_keys for row in test.to_numpy(dtype=np.float64)], dtype=bool)
    control = test.loc[~exposed].copy().reset_index(drop=True)
    excluded = test.loc[exposed].copy()
    return control, excluded


def min_mixed_dcr(queries: pd.DataFrame, reference: pd.DataFrame,
                  numerical: list[str], categorical: list[str], k: int = 1) -> np.ndarray:
    """Exact SDMetrics DCR formula, vectorized in bounded chunks.

    Each numerical difference is divided by the *reference* range and clipped
    to 1; zero-range columns use unequal=1. Each categorical mismatch is 1.
    The per-pair distance is the mean over all columns, followed by min over
    the reference rows. Inputs have no missing/datetime columns.
    With k > 1 the k smallest distances per query are returned, shape (n, k),
    sorted ascending; k = 1 keeps the original 1-D output.
    """
    if not len(reference):
        raise ValueError("The synthetic reference is empty")
    count = len(numerical) + len(categorical)
    if count != queries.shape[1] or count != reference.shape[1]:
        raise ValueError("DCR columns do not cover the entire row schema")
    q_num = queries[numerical].to_numpy(dtype=np.float64)
    r_num = reference[numerical].to_numpy(dtype=np.float64)
    q_cat = queries[categorical].to_numpy()
    r_cat = reference[categorical].to_numpy()
    ranges = r_num.max(axis=0) - r_num.min(axis=0)
    shape = (len(queries),) if k == 1 else (len(queries), k)
    result = np.empty(shape, dtype=np.float64)
    for q_start in range(0, len(queries), QUERY_BATCH):
        q_end = min(q_start + QUERY_BATCH, len(queries))
        best = np.full((q_end - q_start,) + shape[1:], np.inf)
        for r_start in range(0, len(reference), REFERENCE_BATCH):
            r_end = min(r_start + REFERENCE_BATCH, len(reference))
            distances = np.zeros((q_end - q_start, r_end - r_start), dtype=np.float64)
            for index in range(len(numerical)):
                difference = np.abs(q_num[q_start:q_end, index, None] - r_num[None, r_start:r_end, index])
                if ranges[index] == 0:
                    distances += (difference > 0)
                else:
                    distances += np.minimum(difference / ranges[index], 1.0)
            for index in range(len(categorical)):
                distances += (q_cat[q_start:q_end, index, None] != r_cat[None, r_start:r_end, index])
            if k == 1:
                best = np.minimum(best, (distances / count).min(axis=1))
            else:
                merged = np.concatenate([best, distances / count], axis=1)
                best = np.sort(np.partition(merged, k - 1, axis=1)[:, :k], axis=1)
        result[q_start:q_end] = best
        if q_start % 512 == 0 or q_end == len(queries):
            print(f"MIA DCR {q_end}/{len(queries)}", flush=True)
    return result


def check_against_official(queries: pd.DataFrame, reference: pd.DataFrame,
                           numerical: list[str], categorical: list[str], metadata: dict) -> float:
    a, b = queries.iloc[:12], reference.iloc[:15]
    official = calculate_dcr(dataset=a, reference_dataset=b,
                             metadata=metadata["tables"][TABLE], chunk_size=8).to_numpy(dtype=float)
    vectorized = min_mixed_dcr(a, b, numerical, categorical)
    maximum_error = float(np.max(np.abs(official - vectorized)))
    if not np.allclose(official, vectorized, rtol=0, atol=1e-12):
        raise RuntimeError(f"Custom batched DCR differs from official SDMetrics distance: {maximum_error}")
    return maximum_error


def evaluate_dcr(train: pd.DataFrame, synthetic: pd.DataFrame,
                 control: pd.DataFrame, metadata: dict) -> dict:
    random.seed(SEED)
    np.random.seed(SEED)
    start = time.perf_counter()
    result = DCROverfittingProtection.compute_breakdown(
        real_training_data=train, synthetic_data=synthetic,
        real_validation_data=control, metadata=metadata, table_name=TABLE,
        num_rows_subsample=SUBSAMPLE, num_iterations=ITERATIONS,
    )
    output = {
        "metric": "SDMetrics DCROverfittingProtection",
        "score": float(result["score"]),
        "closer_to_training": float(result["synthetic_data_percentages"]["closer_to_training"]),
        "closer_to_holdout": float(result["synthetic_data_percentages"]["closer_to_holdout"]),
        "num_rows_subsample": SUBSAMPLE,
        "num_iterations": ITERATIONS,
        "seed": SEED,
        "control_role": "External Real Test reused as non-dedicated privacy control, after exact exposed-value exclusion",
        "seconds": time.perf_counter() - start,
    }
    write_json(OUT / "dcr_overfitting.json", output)
    return output


def balanced_member_sample(train: pd.DataFrame, control: pd.DataFrame, target: str) -> pd.DataFrame:
    parts = []
    for value, count in control[target].value_counts().sort_index().items():
        matching = train.loc[train[target] == value]
        if len(matching) < count:
            raise ValueError("Too few Train rows to class-match the control")
        parts.append(matching.sample(n=int(count), random_state=SEED + int(value)))
    return pd.concat(parts, ignore_index=True)


def bootstrap_auc(member_scores: np.ndarray, control_scores: np.ndarray) -> tuple[float, float]:
    rng = np.random.default_rng(SEED)
    samples = np.empty(BOOTSTRAPS, dtype=float)
    for index in range(BOOTSTRAPS):
        a = rng.choice(member_scores, size=len(member_scores), replace=True)
        b = rng.choice(control_scores, size=len(control_scores), replace=True)
        samples[index] = roc_auc_score(np.r_[np.ones(len(a)), np.zeros(len(b))], np.r_[a, b])
    return tuple(float(x) for x in np.quantile(samples, [0.025, 0.975]))


def evaluate_mia(train: pd.DataFrame, synthetic: pd.DataFrame, control: pd.DataFrame,
                 numerical: list[str], categorical: list[str], target: str, metadata: dict) -> dict:
    member = balanced_member_sample(train, control, target)
    if member[target].value_counts().sort_index().to_dict() != control[target].value_counts().sort_index().to_dict():
        raise RuntimeError("Member/control target prevalence differs")
    official_check_error = check_against_official(member, synthetic, numerical, categorical, metadata)
    queries = pd.concat([member, control], ignore_index=True)
    print(f"MIA distance: {len(member)} members, {len(control)} nonmembers, {len(synthetic)} synthetic references", flush=True)
    start = time.perf_counter()
    distances = min_mixed_dcr(queries, synthetic, numerical, categorical)
    member_distances = distances[:len(member)]
    control_distances = distances[len(member):]
    labels = np.r_[np.ones(len(member), dtype=int), np.zeros(len(control), dtype=int)]
    attack_scores = -distances
    auc = float(roc_auc_score(labels, attack_scores))
    ci_low, ci_high = bootstrap_auc(-member_distances, -control_distances)
    pd.DataFrame({"membership_label": labels, "target_value": queries[target].to_numpy(dtype=int),
                  "nearest_synthetic_dcr": distances, "attack_score_negative_dcr": attack_scores}).to_csv(
        OUT / "mia_distance_scores.csv", index=False)
    output = {
        "attack": "nearest-synthetic-record mixed-type DCR; higher score means closer to synthetic",
        "primary_metric": "ROC-AUC",
        "roc_auc": auc,
        "bootstrap_95pct_ci": [ci_low, ci_high],
        "bootstrap_replicates": BOOTSTRAPS,
        "member_rows": len(member),
        "nonmember_rows": len(control),
        "synthetic_reference_rows": len(synthetic),
        "member_target_counts": {str(k): int(v) for k, v in member[target].value_counts().sort_index().items()},
        "nonmember_target_counts": {str(k): int(v) for k, v in control[target].value_counts().sort_index().items()},
        "member_dcr_median": float(np.median(member_distances)),
        "nonmember_dcr_median": float(np.median(control_distances)),
        "member_dcr_mean": float(member_distances.mean()),
        "nonmember_dcr_mean": float(control_distances.mean()),
        "distance_formula": "SDMetrics mean per-column clipped numerical range-normalized distance plus categorical mismatch, minimum over synthetic rows",
        "distance_uses_target_column": True,
        "custom_distance_max_abs_error_against_official_small_case": official_check_error,
        "member_sampling": "seed 42, target-stratified without replacement to match control class counts",
        "threshold_tuning": False,
        "seconds": time.perf_counter() - start,
    }
    write_json(OUT / "mia_summary.json", output)
    return output


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    status = OUT / "status.json"
    try:
        write_json(status, {"stage": "checking_inputs"})
        schema = json.loads(SCHEMA.read_text())
        columns = schema["column_order"]
        numerical = schema["numerical_columns"]
        categorical = schema["categorical_columns"] + [schema["target_column"]]
        target = schema["target_column"]
        frames = {"train": pd.read_csv(TRAIN), "validation": pd.read_csv(VALIDATION),
                  "test": pd.read_csv(TEST), "synthetic": pd.read_csv(SYNTHETIC)}
        for name, count in (("train", 24300), ("validation", 2700), ("test", 3000), ("synthetic", 24300)):
            check(frames[name], name, count, columns, numerical, target)
        control, excluded = exclude_seen_value_rows(frames["train"], frames["validation"], frames["test"])
        metadata = {"tables": {TABLE: {"columns": {column: {"sdtype": "numerical" if column in numerical else "categorical"}
                                                 for column in columns}}}}
        exact = json.loads(EXACT.read_text())
        print(f"Privacy control: {len(control)} External Test rows; excluded {len(excluded)} exact exposed-value matches", flush=True)
        write_json(status, {"stage": "dcr", "control_rows": len(control), "excluded_control_rows": len(excluded)})
        dcr = evaluate_dcr(frames["train"], frames["synthetic"], control, metadata)
        print("DCR", json.dumps(dcr), flush=True)
        write_json(status, {"stage": "mia", "dcr_score": dcr["score"]})
        mia = evaluate_mia(frames["train"], frames["synthetic"], control, numerical, categorical, target, metadata)
        print("MIA", json.dumps(mia), flush=True)
        summary = {
            "protocol": "EVALUATION_PROTOCOL.md Privacy: Exact Match + DCR Overfitting + nearest-synthetic-record MIA",
            "exact_match": exact,
            "dcr": dcr,
            "mia": mia,
            "control_rows_original": len(frames["test"]),
            "control_rows_after_exclusion": len(control),
            "excluded_control_exact_seen_value_rows": len(excluded),
            "excluded_control_target_counts": {str(k): int(v) for k, v in excluded[target].value_counts().sort_index().items()},
            "control_reuse_disclosure": "External Real Test was already used for Utility final evaluation; not a dedicated Privacy Holdout",
            "generator_exposure_caveat": "Official TabPC fits preprocessing and builds structure on 27000 Train+Validation rows, although gradient training uses 24300 Train rows. Validation is never used as non-member control.",
            "privacy_guarantee": "Neither DCR nor this MIA provides differential privacy or a formal privacy guarantee.",
            "input_sha256": {name: sha256(path) for name, path in (("train", TRAIN), ("validation", VALIDATION), ("test", TEST), ("synthetic", SYNTHETIC))},
            "sdmetrics_version": sdmetrics.__version__,
            "seed": SEED,
        }
        write_json(OUT / "summary.json", summary)
        write_json(status, {"stage": "complete", "summary": str(OUT / "summary.json")})
    except Exception as error:
        write_json(status, {"stage": "failed", "error": str(error), "traceback": traceback.format_exc()})
        raise


if __name__ == "__main__":
    main()
