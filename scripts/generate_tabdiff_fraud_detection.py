#!/usr/bin/env python3
"""Generate and validate the final fraud_detection TabDiff synthetic train.

This wrapper intentionally calls the official TabDiff ``Trainer.sample_synthetic``
method and does not run the official density/fidelity evaluation path.  It uses
only the official model data directory and the actual TabDiff training split;
Privacy Holdout, External Real Test, and TabDiff internal test data are not
loaded.
"""

from __future__ import annotations

import json
import os
import pickle
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TABDIFF_ROOT = PROJECT_ROOT / "TabDiff"
sys.path.insert(0, str(TABDIFF_ROOT))

from tabdiff.modules.main_modules import Model, UniModMLP  # noqa: E402
from tabdiff.models.unified_ctime_diffusion import UnifiedCtimeDiffusion  # noqa: E402
from tabdiff.trainer import Trainer  # noqa: E402
from utils_train import TabDiffDataset  # noqa: E402


DATANAME = "fraud_detection"
EXP_NAME = "fraud_detection_baseline"
DATA_DIR = TABDIFF_ROOT / "data" / DATANAME
INFO_PATH = DATA_DIR / "info.json"
CONFIG_PATH = TABDIFF_ROOT / "tabdiff" / "ckpt" / DATANAME / EXP_NAME / "config.pkl"
MODEL_CKPT = TABDIFF_ROOT / "tabdiff" / "ckpt" / DATANAME / EXP_NAME / "model_8000.pt"
EMA_CKPT = TABDIFF_ROOT / "tabdiff" / "ckpt" / DATANAME / EXP_NAME / "ema_model_8000.pt"
ACTUAL_TRAIN_CSV = DATA_DIR / "train.csv"
OUTPUT_PATH = PROJECT_ROOT / "data" / "synthetic" / DATANAME / "tabdiff_final_1167007.csv"
OUTPUT_DIR = PROJECT_ROOT / "results" / "tabdiff" / DATANAME / "sampling"

REQUESTED_ROWS = 1_167_007
EXPECTED_COLUMNS = [
    "amt",
    "lat",
    "long",
    "city_pop",
    "merch_lat",
    "merch_long",
    "age",
    "transaction_hour",
    "transaction_weekday",
    "transaction_month",
    "merchant",
    "category",
    "gender",
    "city",
    "state",
    "job",
    "is_fraud",
]
NUMERICAL_COLUMNS = [
    "amt",
    "lat",
    "long",
    "city_pop",
    "merch_lat",
    "merch_long",
    "age",
]
CATEGORICAL_COLUMNS = [
    "transaction_hour",
    "transaction_weekday",
    "transaction_month",
    "merchant",
    "category",
    "gender",
    "city",
    "state",
    "job",
]
TARGET = "is_fraud"


class NullLogger:
    def log(self, payload):
        print(f"Logger payload: {payload}")


def json_value(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def write_key_value_csv(path: Path, rows: list[dict[str, object]]) -> None:
    pd.DataFrame(rows).to_csv(path, index=False)


def canonical_frame_for_hash(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalize values enough for an efficient exact-row hash comparison."""
    normalized = pd.DataFrame(index=frame.index)
    for column in EXPECTED_COLUMNS:
        if column in NUMERICAL_COLUMNS:
            values = pd.to_numeric(frame[column], errors="coerce").to_numpy()
            normalized[column] = [
                "nan" if pd.isna(value) else format(float(value), ".17g")
                for value in values
            ]
        elif column == TARGET:
            values = pd.to_numeric(frame[column], errors="coerce").to_numpy()
            normalized[column] = [
                "nan" if pd.isna(value) else str(int(value)) for value in values
            ]
        else:
            normalized[column] = frame[column].astype("string").fillna("<NA>").to_numpy()
    return normalized


def hash_rows(frame: pd.DataFrame) -> pd.Series:
    return pd.util.hash_pandas_object(canonical_frame_for_hash(frame), index=False)


def validate_output(
    synthetic: pd.DataFrame,
    actual_train: pd.DataFrame,
    sampling_batch_size: int,
    checkpoint_info: dict[str, object],
    runtime_info: dict[str, object],
) -> dict[str, object]:
    if list(synthetic.columns) != EXPECTED_COLUMNS:
        raise AssertionError(
            f"Synthetic column order mismatch: {list(synthetic.columns)}"
        )
    if len(synthetic) != REQUESTED_ROWS:
        raise AssertionError(
            f"Synthetic row count mismatch: expected {REQUESTED_ROWS}, got {len(synthetic)}"
        )

    numeric_frame = synthetic[NUMERICAL_COLUMNS].apply(pd.to_numeric, errors="coerce")
    nan_counts = synthetic.isna().sum()
    inf_counts = pd.Series(
        np.isinf(numeric_frame.to_numpy(dtype=np.float64)).sum(axis=0),
        index=NUMERICAL_COLUMNS,
    )
    total_nan = int(nan_counts.sum())
    total_inf = int(inf_counts.sum())

    target_values = pd.to_numeric(synthetic[TARGET], errors="coerce")
    target_unique = sorted(
        {int(value) for value in target_values.dropna().unique()}
    )
    invalid_target_count = int((~target_values.isin([0, 1])).sum())

    numerical_rows: list[dict[str, object]] = []
    physical_rules = {
        "age": (numeric_frame["age"] < 0, "age < 0"),
        "city_pop": (numeric_frame["city_pop"] < 0, "city_pop < 0"),
        "lat": (~numeric_frame["lat"].between(-90, 90), "lat outside [-90, 90]"),
        "merch_lat": (
            ~numeric_frame["merch_lat"].between(-90, 90),
            "merch_lat outside [-90, 90]",
        ),
        "long": (
            ~numeric_frame["long"].between(-180, 180),
            "long outside [-180, 180]",
        ),
        "merch_long": (
            ~numeric_frame["merch_long"].between(-180, 180),
            "merch_long outside [-180, 180]",
        ),
    }
    for column in NUMERICAL_COLUMNS:
        invalid_mask, rule = physical_rules.get(
            column, (pd.Series(False, index=synthetic.index), "none")
        )
        numerical_rows.append(
            {
                "column": column,
                "min": float(numeric_frame[column].min()),
                "max": float(numeric_frame[column].max()),
                "mean": float(numeric_frame[column].mean()),
                "nan_count": int(numeric_frame[column].isna().sum()),
                "inf_count": int(inf_counts[column]),
                "physical_invalid_count": int(invalid_mask.fillna(True).sum()),
                "physical_rule": rule,
            }
        )

    categorical_rows: list[dict[str, object]] = []
    for column in CATEGORICAL_COLUMNS:
        actual_values = set(actual_train[column].astype("string").dropna().unique())
        synthetic_values = set(synthetic[column].astype("string").dropna().unique())
        unseen = sorted(synthetic_values - actual_values)
        categorical_rows.append(
            {
                "column": column,
                "actual_train_unique_count": len(actual_values),
                "synthetic_unique_count": len(synthetic_values),
                "unseen_category_count": len(unseen),
                "unseen_categories": json.dumps(unseen, ensure_ascii=False),
            }
        )

    synthetic_duplicate_rows = int(synthetic.duplicated(keep="first").sum())
    synthetic_unique_rows = int(len(synthetic) - synthetic_duplicate_rows)
    actual_hashes = set(hash_rows(actual_train).tolist())
    synthetic_hashes = hash_rows(synthetic)
    exact_matches_with_actual = int(synthetic_hashes.isin(actual_hashes).sum())

    target_rows = []
    for source_name, frame in (
        ("TabDiff Actual Train", actual_train),
        ("Final Synthetic", synthetic),
    ):
        values = pd.to_numeric(frame[TARGET], errors="coerce")
        fraud_count = int((values == 1).sum())
        target_rows.append(
            {
                "dataset": source_name,
                "rows": len(frame),
                "normal_count": int((values == 0).sum()),
                "fraud_count": fraud_count,
                "fraud_proportion": fraud_count / len(frame),
            }
        )

    schema_rows = []
    for column in EXPECTED_COLUMNS:
        schema_rows.append(
            {
                "column_index": EXPECTED_COLUMNS.index(column),
                "column": column,
                "role": (
                    "numerical"
                    if column in NUMERICAL_COLUMNS
                    else "target"
                    if column == TARGET
                    else "categorical"
                ),
                "synthetic_dtype": str(synthetic[column].dtype),
                "actual_train_dtype": str(actual_train[column].dtype),
            }
        )

    duplicate_rows = [
        {
            "check": "synthetic_exact_duplicate_rows_after_first",
            "count": synthetic_duplicate_rows,
            "denominator": len(synthetic),
            "interpretation": "sanity check only; not a privacy metric",
        },
        {
            "check": "synthetic_unique_rows",
            "count": synthetic_unique_rows,
            "denominator": len(synthetic),
            "interpretation": "sanity check only",
        },
        {
            "check": "synthetic_rows_exactly_matching_actual_train_hash",
            "count": exact_matches_with_actual,
            "denominator": len(synthetic),
            "interpretation": "hash-based exact-row sanity check only; not DCR/privacy evaluation",
        },
    ]

    output_size = OUTPUT_PATH.stat().st_size
    summary_rows = [
        {"field": "requested_rows", "value": REQUESTED_ROWS},
        {"field": "generated_rows", "value": len(synthetic)},
        {"field": "generated_columns", "value": len(synthetic.columns)},
        {"field": "nan_total", "value": total_nan},
        {"field": "inf_total", "value": total_inf},
        {"field": "invalid_target_count", "value": invalid_target_count},
        {"field": "target_unique_values", "value": json.dumps(target_unique)},
        {"field": "sampling_batch_size", "value": sampling_batch_size},
        {"field": "output_file_size_bytes", "value": output_size},
        {"field": "output_file_size_mib", "value": output_size / (1024**2)},
        *runtime_info.items(),
        *checkpoint_info.items(),
    ]

    write_key_value_csv(OUTPUT_DIR / "sampling_summary.csv", summary_rows)
    pd.DataFrame(target_rows).to_csv(OUTPUT_DIR / "target_distribution.csv", index=False)
    pd.DataFrame(numerical_rows).to_csv(OUTPUT_DIR / "numerical_validity.csv", index=False)
    pd.DataFrame(categorical_rows).to_csv(OUTPUT_DIR / "categorical_validity.csv", index=False)
    pd.DataFrame(duplicate_rows).to_csv(OUTPUT_DIR / "duplicate_check.csv", index=False)
    pd.DataFrame(schema_rows).to_csv(OUTPUT_DIR / "schema_summary.csv", index=False)

    return {
        "shape": [int(len(synthetic)), int(len(synthetic.columns))],
        "columns": list(synthetic.columns),
        "dtypes": {column: str(synthetic[column].dtype) for column in synthetic.columns},
        "nan_total": total_nan,
        "inf_total": total_inf,
        "target_unique_values": target_unique,
        "invalid_target_count": invalid_target_count,
        "invalid_numerical_value_count": int(sum(row["physical_invalid_count"] for row in numerical_rows)),
        "invalid_categorical_value_count": int(sum(row["unseen_category_count"] for row in categorical_rows)),
        "synthetic_exact_duplicate_rows_after_first": synthetic_duplicate_rows,
        "synthetic_rows_exactly_matching_actual_train": exact_matches_with_actual,
        "output_file_size_bytes": output_size,
        "target_distribution": target_rows,
        "numerical_validity": numerical_rows,
        "categorical_validity": categorical_rows,
        "schema_summary": schema_rows,
    }


def main() -> None:
    wrapper_start = time.perf_counter()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if OUTPUT_PATH.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {OUTPUT_PATH}")
    for required_path in (INFO_PATH, CONFIG_PATH, MODEL_CKPT, EMA_CKPT, ACTUAL_TRAIN_CSV):
        if not required_path.is_file():
            raise FileNotFoundError(required_path)

    with INFO_PATH.open("r", encoding="utf-8") as handle:
        info = json.load(handle)
    with CONFIG_PATH.open("rb") as handle:
        config = pickle.load(handle)

    model_state = torch.load(MODEL_CKPT, map_location="cpu")
    ema_state = torch.load(EMA_CKPT, map_location="cpu")
    ema_compatible = "denoise_fn" in ema_state
    checkpoint_info = {
        "checkpoint_used": str(MODEL_CKPT),
        "checkpoint_role": (
            "official best EMA checkpoint" if MODEL_CKPT.name.startswith("best_ema_model_")
            else "final non-EMA model_8000.pt"
        ),
        "ema_checkpoint": str(EMA_CKPT),
        "ema_load_attempted": False,
        "ema_load_compatible_with_official_trainer_loader": ema_compatible,
        "ema_issue": (
            "official Trainer expects top-level denoise_fn/num_schedule/cat_schedule; "
            "ema_model_8000.pt is a direct EMA state_dict without denoise_fn"
            if not ema_compatible
            else None
        ),
        "model_checkpoint_top_level_keys": sorted(model_state.keys()),
    }
    del model_state, ema_state

    if list(info["column_names"]) != EXPECTED_COLUMNS:
        raise AssertionError(
            f"Official info column order mismatch: {info['column_names']}"
        )

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(device)}")
    print(f"Checkpoint used: {MODEL_CKPT}")
    print(f"EMA checkpoint compatible with official loader: {ema_compatible}")
    print("Privacy Holdout / External Real Test / TabDiff internal test: not loaded")
    print("Fidelity / Utility / Privacy evaluation: not run")

    dataset = TabDiffDataset(
        DATANAME,
        str(DATA_DIR),
        info,
        isTrain=True,
        y_only=False,
        dequant_dist=config["data"]["dequant_dist"],
        int_dequant_factor=config["data"]["int_dequant_factor"],
    )
    if len(dataset) != 1_050_306:
        raise AssertionError(f"Unexpected TabDiff train rows: {len(dataset)}")
    print(f"TabDiff Actual Train rows available to sampler: {len(dataset)}")

    d_numerical = dataset.d_numerical
    categories = np.asarray(dataset.categories)
    print(f"Numerical dimension: {d_numerical}")
    print(f"Categorical sizes: {categories.tolist()}")
    sampling_batch_size = int(config["sample"]["batch_size"])
    print(f"Sampling batch size: {sampling_batch_size}")
    print(f"Requested synthetic rows: {REQUESTED_ROWS}")

    backbone = UniModMLP(**config["unimodmlp_params"])
    model = Model(backbone, **config["diffusion_params"]["edm_params"])
    diffusion = UnifiedCtimeDiffusion(
        num_classes=categories,
        num_numerical_features=d_numerical,
        denoise_fn=model,
        y_only_model=None,
        **config["diffusion_params"],
        device=device,
    )
    diffusion.to(device)
    diffusion.eval()

    sampling_metadata = SimpleNamespace(info=info, real_data_size=len(dataset))
    trainer = Trainer(
        diffusion,
        train_iter=None,
        dataset=dataset,
        test_dataset=None,
        metrics=sampling_metadata,
        logger=NullLogger(),
        **config["train"]["main"],
        sample_batch_size=sampling_batch_size,
        num_samples_to_generate=REQUESTED_ROWS,
        model_save_path=None,
        result_save_path=None,
        device=device,
        ckpt_path=str(MODEL_CKPT),
        y_only=False,
    )

    sampling_start = time.perf_counter()
    synthetic = trainer.sample_synthetic(
        REQUESTED_ROWS,
        keep_nan_samples=True,
        ema=False,
    )
    sampling_seconds = time.perf_counter() - sampling_start
    if list(synthetic.columns) != EXPECTED_COLUMNS:
        raise AssertionError(f"Sampler returned unexpected columns: {list(synthetic.columns)}")
    synthetic.to_csv(OUTPUT_PATH, index=False)
    write_seconds = time.perf_counter() - sampling_start - sampling_seconds
    print(f"Synthetic shape before reload: {synthetic.shape}")
    print(f"Saved synthetic dataset: {OUTPUT_PATH}")
    print(f"Sampling runtime: {sampling_seconds:.6f} seconds")
    print(f"CSV write runtime: {write_seconds:.6f} seconds")

    # Reload the persisted CSV so validation reflects the actual artifact.
    synthetic_persisted = pd.read_csv(OUTPUT_PATH)
    actual_train = pd.read_csv(ACTUAL_TRAIN_CSV)
    runtime_info = {
        "sampling_runtime_seconds": sampling_seconds,
        "csv_write_runtime_seconds": write_seconds,
        "total_wrapper_runtime_seconds": time.perf_counter() - wrapper_start,
        "gpu_peak_memory_allocated_mib": (
            torch.cuda.max_memory_allocated(device) / (1024**2)
            if device.type == "cuda"
            else None
        ),
        "gpu_peak_memory_reserved_mib": (
            torch.cuda.max_memory_reserved(device) / (1024**2)
            if device.type == "cuda"
            else None
        ),
    }
    validation = validate_output(
        synthetic_persisted,
        actual_train,
        sampling_batch_size,
        checkpoint_info,
        runtime_info,
    )
    metadata = {
        "dataname": DATANAME,
        "exp_name": EXP_NAME,
        "requested_rows": REQUESTED_ROWS,
        "actual_tabdiff_train_rows": len(dataset),
        "actual_train_reference_csv": str(ACTUAL_TRAIN_CSV),
        "output_path": str(OUTPUT_PATH),
        "output_dir": str(OUTPUT_DIR),
        "expected_columns": EXPECTED_COLUMNS,
        "numerical_columns": NUMERICAL_COLUMNS,
        "categorical_columns": CATEGORICAL_COLUMNS,
        "target": TARGET,
        "sampling_batch_size": sampling_batch_size,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "official_source_modified": False,
        "privacy_holdout_loaded": False,
        "external_real_test_loaded": False,
        "tabdiff_internal_test_loaded": False,
        "fidelity_evaluation_run": False,
        "utility_evaluation_run": False,
        "privacy_evaluation_run": False,
        "checkpoint": checkpoint_info,
        "runtime": runtime_info,
        "validation": validation,
    }
    (OUTPUT_DIR / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False, default=json_value),
        encoding="utf-8",
    )
    print(json.dumps({"runtime": runtime_info, "validation": validation}, ensure_ascii=False, default=json_value))


if __name__ == "__main__":
    main()
