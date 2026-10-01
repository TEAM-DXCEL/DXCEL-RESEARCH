"""Run the Default distance-based MIA on the fixed fraud split for one generator.

The score is negative nearest-synthetic mixed-type DCR over all 17 columns.
The held-out control and class-matched member sample are identical across models.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sdmetrics.single_table.privacy.dcr_utils import calculate_dcr
from sklearn.metrics import roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "TabDiff/data/fraud_detection/train.csv"
VALIDATION = ROOT / "TabDiff/data/fraud_detection/test.csv"
HOLDOUT = ROOT / "data/processed/fraud_detection/privacy_holdout.csv"
SYNTHETIC = {
    "tabdiff": ROOT / "data/synthetic/fraud_detection/tabdiff_final_1167007.csv",
    "tabpc": ROOT / "data/synthetic/fraud_detection/tabpc_main_best_1167007.csv",
    "tabsyn": ROOT / "data/synthetic/fraud_detection/tabsyn_main_1167007.csv",
    "tabdiff_best_ema": ROOT / "data/synthetic/fraud_detection/tabdiff_best_ema_1167007.csv",
    "tabpc_train_only": ROOT / "data/synthetic/fraud_detection/tabpc_train_only_best_1167007.csv",
    "tabsyn_diffusion_selected": ROOT / "data/synthetic/fraud_detection/tabsyn_diffusion_selected_1167007.csv",
}
NUM = ["amt", "lat", "long", "city_pop", "merch_lat", "merch_long", "age"]
CAT = ["transaction_hour", "transaction_weekday", "transaction_month", "merchant",
       "category", "gender", "city", "state", "job", "is_fraud"]
COLUMNS = NUM + CAT
SEED = 42
CONTROL_N = 3000
BOOTSTRAPS = 1000
Q_BATCH = 128
R_BATCH = 16384


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def save(path: Path, value: dict) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def check(frame: pd.DataFrame, name: str, rows: int | None = None) -> None:
    if frame.columns.tolist() != COLUMNS or (rows is not None and len(frame) != rows):
        raise ValueError(f"{name}: unexpected schema or row count")
    if frame.isna().any().any() or not np.isfinite(frame[NUM].to_numpy(float)).all():
        raise ValueError(f"{name}: nonfinite values")
    if set(frame["is_fraud"].unique()) != {0, 1}:
        raise ValueError(f"{name}: invalid target")


def prepare_queries() -> tuple[pd.DataFrame, np.ndarray, dict]:
    train = pd.read_csv(TRAIN)[COLUMNS]
    validation = pd.read_csv(VALIDATION)[COLUMNS]
    holdout = pd.read_csv(HOLDOUT)[COLUMNS]
    for name, frame, rows in (("train", train, 1050306), ("validation", validation, 116701),
                               ("holdout", holdout, 129668)):
        check(frame, name, rows)
    # The Default protocol excludes control rows with values exposed to a generator.
    seen = pd.concat([train, validation], ignore_index=True)
    for frame in (seen, holdout):
        frame[NUM] = frame[NUM].astype(np.float32)
    seen_hashes = set(pd.util.hash_pandas_object(seen, index=False).to_numpy())
    exposed = pd.util.hash_pandas_object(holdout, index=False).isin(seen_hashes).to_numpy()
    pool = holdout.loc[~exposed]
    if len(pool) < CONTROL_N:
        raise ValueError("Too few unexposed holdout rows")
    control = pool.sample(n=CONTROL_N, random_state=SEED)
    # The same control row indices and class counts are used for every generator.
    member_parts = []
    for target, count in control["is_fraud"].value_counts().sort_index().items():
        part = train.loc[train["is_fraud"] == target]
        member_parts.append(part.sample(n=int(count), random_state=SEED + int(target)))
    member = pd.concat(member_parts)
    assert member["is_fraud"].value_counts().sort_index().to_dict() == control["is_fraud"].value_counts().sort_index().to_dict()
    indices = {"member_source_indices": member.index.tolist(), "control_source_indices": control.index.tolist()}
    query_hash = hashlib.sha256(json.dumps(indices, sort_keys=True).encode()).hexdigest()
    info = {
        "control_pool_rows": len(pool), "excluded_exposed_control_rows": int(exposed.sum()),
        "query_rows_per_class": {str(k): int(v) for k, v in control["is_fraud"].value_counts().sort_index().items()},
        "query_indices_sha256": query_hash,
    }
    queries = pd.concat([member, control], ignore_index=True)[COLUMNS]
    labels = np.r_[np.ones(len(member), dtype=int), np.zeros(len(control), dtype=int)]
    return queries, labels, info


def encode(queries: pd.DataFrame, reference: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    q_num = queries[NUM].to_numpy(dtype=np.float32)
    r_num = reference[NUM].to_numpy(dtype=np.float32)
    q_cat = np.empty((len(queries), len(CAT)), dtype=np.int32)
    r_cat = np.empty((len(reference), len(CAT)), dtype=np.int32)
    for j, column in enumerate(CAT):
        combined = pd.concat([queries[column], reference[column]], ignore_index=True).astype(str)
        codes, _ = pd.factorize(combined, sort=False)
        q_cat[:, j] = codes[:len(queries)]
        r_cat[:, j] = codes[len(queries):]
    ranges = (reference[NUM].max().to_numpy(dtype=np.float64) -
              reference[NUM].min().to_numpy(dtype=np.float64)).astype(np.float32)
    return q_num, r_num, q_cat, r_cat, ranges


def gpu_min_dcr(q_num: np.ndarray, r_num: np.ndarray, q_cat: np.ndarray,
                r_cat: np.ndarray, ranges: np.ndarray, device: str,
                progress: bool = False) -> np.ndarray:
    dev = torch.device(device)
    qn = torch.from_numpy(q_num).to(dev)
    rn = torch.from_numpy(r_num).to(dev)
    qc = torch.from_numpy(q_cat).to(dev)
    rc = torch.from_numpy(r_cat).to(dev)
    rg = torch.from_numpy(ranges).to(dev)
    positive = rg > 0
    safe_rg = torch.where(positive, rg, torch.ones_like(rg))
    result = np.empty(len(q_num), dtype=np.float32)
    with torch.inference_mode():
        for qs in range(0, len(q_num), Q_BATCH):
            qe = min(qs + Q_BATCH, len(q_num))
            best = torch.full((qe - qs,), float("inf"), device=dev)
            for rs in range(0, len(r_num), R_BATCH):
                re = min(rs + R_BATCH, len(r_num))
                diff = (qn[qs:qe, None, :] - rn[None, rs:re, :]).abs()
                numeric = torch.where(positive, torch.clamp(diff / safe_rg, max=1.0),
                                      (diff > 0).float()).sum(dim=2)
                categorical = (qc[qs:qe, None, :] != rc[None, rs:re, :]).sum(dim=2)
                best = torch.minimum(best, ((numeric + categorical) / len(COLUMNS)).amin(dim=1))
            result[qs:qe] = best.cpu().numpy()
            if progress and (qe % 512 == 0 or qe == len(q_num)):
                print(f"MIA full-reference DCR {qe}/{len(q_num)}", flush=True)
    return result


def tpr_at_fpr(labels: np.ndarray, scores: np.ndarray, ceiling: float) -> float:
    fpr, tpr, _ = roc_curve(labels, scores, drop_intermediate=False)
    return float(tpr[fpr <= ceiling].max())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=sorted(SYNTHETIC), required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    out = ROOT / "results/privacy/fraud_detection" / args.model / "mia"
    out.mkdir(parents=True, exist_ok=True)
    status_path = out / "status.json"
    if status_path.exists() or (out / "summary.json").exists():
        raise FileExistsError(f"MIA output already exists: {out}")
    save(status_path, {"stage": "loading", "started_at_utc": now(), "model": args.model})
    try:
        queries, labels, query_info = prepare_queries()
        reference = pd.read_csv(SYNTHETIC[args.model])[COLUMNS]
        check(reference, "synthetic", 1167007)
        metadata = {"columns": {c: {"sdtype": "numerical" if c in NUM else "categorical"} for c in COLUMNS}}
        q_num, r_num, q_cat, r_cat, ranges = encode(queries, reference)
        # Validate the full-column score against the official SDMetrics implementation.
        official = calculate_dcr(dataset=queries.iloc[:12], reference_dataset=reference.iloc[:15],
                                 metadata=metadata, chunk_size=8).to_numpy(dtype=float)
        small = gpu_min_dcr(q_num[:12], r_num[:15], q_cat[:12], r_cat[:15],
                            (reference.iloc[:15][NUM].max() - reference.iloc[:15][NUM].min()).to_numpy(dtype=np.float32),
                            args.device)
        error = float(np.max(np.abs(official - small)))
        if error > 1e-6:
            raise RuntimeError(f"GPU DCR differs from official small-case result: {error}")
        save(status_path, {"stage": "scoring", "started_at_utc": now(), "model": args.model,
                           "query_indices_sha256": query_info["query_indices_sha256"],
                           "official_small_case_max_abs_error": error})
        start = time.perf_counter()
        distances = gpu_min_dcr(q_num, r_num, q_cat, r_cat, ranges, args.device, progress=True)
        elapsed = time.perf_counter() - start
        if not np.isfinite(distances).all():
            raise ValueError("Nonfinite MIA distances")
        scores = -distances.astype(np.float64)
        auc = float(roc_auc_score(labels, scores))
        member = scores[labels == 1]
        control = scores[labels == 0]
        rng = np.random.default_rng(SEED)
        boot = np.empty(BOOTSTRAPS)
        for i in range(BOOTSTRAPS):
            a = rng.choice(member, len(member), replace=True)
            b = rng.choice(control, len(control), replace=True)
            boot[i] = roc_auc_score(np.r_[np.ones(len(a)), np.zeros(len(b))], np.r_[a, b])
        ci = np.quantile(boot, [0.025, 0.975])
        pd.DataFrame({"membership_label": labels, "target_value": queries["is_fraud"].to_numpy(dtype=int),
                      "nearest_synthetic_dcr": distances, "attack_score_negative_dcr": scores}).to_csv(out / "mia_distance_scores.csv", index=False)
        summary = {
            "model": args.model, "attack": "negative nearest-synthetic full-reference mixed-type DCR",
            "roc_auc": auc, "bootstrap_95pct_ci": [float(ci[0]), float(ci[1])],
            "tpr_at_fpr_le_1pct": tpr_at_fpr(labels, scores, 0.01),
            "tpr_at_fpr_le_5pct": tpr_at_fpr(labels, scores, 0.05),
            "member_rows": int((labels == 1).sum()), "nonmember_rows": int((labels == 0).sum()),
            "synthetic_reference_rows": len(reference), "member_control_class_counts": query_info["query_rows_per_class"],
            "excluded_exposed_control_rows": query_info["excluded_exposed_control_rows"],
            "query_indices_sha256": query_info["query_indices_sha256"],
            "distance_uses_target_column": True, "seed": SEED, "bootstrap_replicates": BOOTSTRAPS,
            "official_small_case_max_abs_error": error, "gpu_float32_distance": True,
            "full_reference": True, "threshold_tuning": False, "seconds": elapsed,
            "input_sha256": {"train": digest(TRAIN), "validation": digest(VALIDATION),
                             "holdout": digest(HOLDOUT), "synthetic": digest(SYNTHETIC[args.model])},
            "completed_at_utc": now(),
        }
        save(out / "summary.json", summary)
        save(status_path, {"stage": "complete", "model": args.model, "summary": str(out / "summary.json")})
        print(json.dumps({k: summary[k] for k in ("model", "roc_auc", "bootstrap_95pct_ci",
                    "tpr_at_fpr_le_1pct", "tpr_at_fpr_le_5pct", "seconds")}, ensure_ascii=False), flush=True)
    except BaseException as exc:
        save(status_path, {"stage": "failed", "model": args.model, "error": str(exc),
                           "traceback": traceback.format_exc()})
        raise


if __name__ == "__main__":
    main()
