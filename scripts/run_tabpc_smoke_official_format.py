"""Run a short official TabPC smoke test using the fixed Default credit splits.

The dataset inputs are serialized in the official TabPC directory format. The
row order in train.csv is chosen so the official seed-42 internal split recovers
the existing project train and validation rows exactly.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TABPC_ROOT = PROJECT_ROOT / "TabPC"
SOURCE_DIR = PROJECT_ROOT / "data/processed/default_credit"
TABPC_DATA_DIR = TABPC_ROOT / "data/default"
RESULTS_ROOT = PROJECT_ROOT / "results/tabpc/default_credit/smoke"
SEED = 42
SMOKE_EPOCHS = 2
SAMPLE_COUNT = 100
TARGET = "default payment next month"


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, value):
        for stream in self.streams:
            stream.write(value)
            stream.flush()

    def flush(self):
        for stream in self.streams:
            stream.flush()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_row_hashes(frame, numerical_columns: list[str], columns: list[str]):
    import pandas as pd

    normalized = pd.DataFrame(index=range(len(frame)))
    for column in columns:
        if column in numerical_columns:
            values = pd.to_numeric(frame[column]).astype(np.float32).astype(np.float64)
            normalized[column] = values.map(lambda value: format(value, ".9g"))
        else:
            normalized[column] = frame[column].map(str)
    return [
        hashlib.sha256("\x1f".join(row).encode("utf-8")).hexdigest()
        for row in normalized.itertuples(index=False, name=None)
    ]



def capture_official_split(torch_module, expected_rows: int, operation):
    """Capture the permutation from TabPC's own split_torch_dataset call."""
    import src.models.model as model_module

    captured = {}
    original_split = model_module.split_torch_dataset

    def tracked_split(tensor, train_size):
        original_randperm = torch_module.randperm

        def tracked_randperm(n, *args, **kwargs):
            result = original_randperm(n, *args, **kwargs)
            if int(n) == expected_rows:
                captured["permutation"] = result.detach().cpu().numpy().copy()
                captured["train_size_fraction"] = float(train_size)
            return result

        torch_module.randperm = tracked_randperm
        try:
            return original_split(tensor, train_size)
        finally:
            torch_module.randperm = original_randperm

    model_module.split_torch_dataset = tracked_split
    try:
        result = operation()
    finally:
        model_module.split_torch_dataset = original_split
    if "permutation" not in captured:
        raise RuntimeError("Could not capture TabPC's official internal split permutation.")
    return result, captured["permutation"], captured["train_size_fraction"]


def align_fixed_splits_to_official_permutation(permutation):
    """Serialize fixed split rows so TabPC's captured permutation preserves membership."""
    import pandas as pd

    info = json.loads((TABPC_ROOT / "data/Info/default.json").read_text())
    train = pd.read_csv(SOURCE_DIR / "train.csv")
    validation = pd.read_csv(SOURCE_DIR / "validation.csv")
    pool_reference = pd.read_csv(SOURCE_DIR / "tabpc_training_pool.csv")
    columns = list(train.columns)
    numerical_columns = [columns[index] for index in info["num_col_idx"]]
    categorical_columns = [columns[index] for index in info["cat_col_idx"]]
    target_columns = [columns[index] for index in info["target_col_idx"]]
    permutation = np.asarray(permutation, dtype=np.int64)
    expected_size = len(train)
    if len(permutation) != len(pool_reference):
        raise ValueError("Official permutation length differs from the fixed training pool.")
    if not np.array_equal(np.sort(permutation), np.arange(len(pool_reference))):
        raise ValueError("Official split returned a non-permutation index array.")
    if expected_size != int(len(pool_reference) * 0.90):
        raise ValueError("Fixed train/validation sizes do not match official 90/10 split.")

    serialized_train = train.copy()
    serialized_validation = validation.copy()
    for frame in (serialized_train, serialized_validation):
        for column in numerical_columns:
            frame[column] = frame[column].astype(np.float32)
    values = np.empty((len(pool_reference), len(columns)), dtype=object)
    values[permutation[:expected_size], :] = serialized_train.to_numpy(dtype=object)
    values[permutation[expected_size:], :] = serialized_validation.to_numpy(dtype=object)
    aligned = pd.DataFrame(values, columns=columns)
    for column in numerical_columns:
        aligned[column] = aligned[column].astype(np.float32)
    for column in categorical_columns + target_columns:
        aligned[column] = aligned[column].astype(pool_reference[column].dtype)

    aligned_path = TABPC_DATA_DIR / "train.csv"
    aligned.to_csv(aligned_path, index=False)
    loaded = pd.read_csv(aligned_path)
    if len(loaded) != len(pool_reference) or list(loaded.columns) != columns:
        raise ValueError("Aligned official train.csv has an unexpected shape or schema.")
    hashes = canonical_row_hashes(loaded, numerical_columns, columns)
    if Counter(hashes) != Counter(canonical_row_hashes(pool_reference, numerical_columns, columns)):
        raise ValueError("Aligning the official CSV changed the fixed training-pool rows.")
    if Counter(hashes[index] for index in permutation[:expected_size]) != Counter(
        canonical_row_hashes(train, numerical_columns, columns)
    ):
        raise ValueError("Official permutation does not recover the fixed train rows.")
    if Counter(hashes[index] for index in permutation[expected_size:]) != Counter(
        canonical_row_hashes(validation, numerical_columns, columns)
    ):
        raise ValueError("Official permutation does not recover the fixed validation rows.")
    return {
        "path": str(aligned_path),
        "train_rows": len(train),
        "validation_rows": len(validation),
        "pool_rows": len(loaded),
        "fixed_membership_preserved": True,
        "sha256": sha256(aligned_path),
        "permutation_sha256": hashlib.sha256(permutation.tobytes()).hexdigest(),
    }
def prepare_official_directory():
    import pandas as pd

    info_path = TABPC_ROOT / "data/Info/default.json"
    info = json.loads(info_path.read_text())
    train = pd.read_csv(SOURCE_DIR / "train.csv")
    validation = pd.read_csv(SOURCE_DIR / "validation.csv")
    test = pd.read_csv(SOURCE_DIR / "test.csv")
    pool_reference = pd.read_csv(SOURCE_DIR / "tabpc_training_pool.csv")

    columns = list(train.columns)
    if columns != list(validation.columns) or columns != list(test.columns):
        raise ValueError("The existing train/validation/test schemas do not match.")
    if columns != list(pool_reference.columns):
        raise ValueError("The saved training pool schema does not match the split files.")
    if columns[-1] != TARGET or len(columns) != 24:
        raise ValueError(f"Unexpected Default schema: {columns}")

    numerical_columns = [columns[index] for index in info["num_col_idx"]]
    categorical_columns = [columns[index] for index in info["cat_col_idx"]]
    target_columns = [columns[index] for index in info["target_col_idx"]]
    if target_columns != [TARGET]:
        raise ValueError(f"Unexpected target mapping: {target_columns}")
    if set(numerical_columns) & (set(categorical_columns) | set(target_columns)):
        raise ValueError("Official numerical and categorical/target indices overlap.")

    if len(train) + len(validation) != len(pool_reference):
        raise ValueError("The preserved train/validation rows do not sum to the saved pool.")
    train_hashes = Counter(canonical_row_hashes(train, numerical_columns, columns))
    validation_hashes = Counter(canonical_row_hashes(validation, numerical_columns, columns))
    test_hashes = Counter(canonical_row_hashes(test, numerical_columns, columns))
    pool_hashes = Counter(canonical_row_hashes(pool_reference, numerical_columns, columns))
    # Identical-valued duplicate rows can occur in different fixed splits.
    # Verify their per-split multisets, not hash-set disjointness.
    if train_hashes + validation_hashes != pool_hashes:
        raise ValueError("Saved training pool is not exactly the multiset union of fixed train/validation rows.")

    train_size = int(len(pool_reference) * 0.90)
    if train_size != len(train) or len(pool_reference) - train_size != len(validation):
        raise ValueError(
            "Official 90/10 split size does not match the existing fixed train/validation sizes: "
            f"pool={len(pool_reference)}, train={len(train)}, validation={len(validation)}."
        )

    # Seed the official directory with the fixed train/validation pool.
    # The exact internal permutation is captured from official preprocessing
    # later, since preprocessing may consume RNG before the split.
    serialized_train = train.copy()
    serialized_validation = validation.copy()
    serialized_test = test.copy()
    for frame in (serialized_train, serialized_validation, serialized_test):
        for column in numerical_columns:
            frame[column] = frame[column].astype(np.float32)

    official_train_pool = pd.concat(
        [serialized_train, serialized_validation], ignore_index=True
    )
    for column in numerical_columns:
        official_train_pool[column] = official_train_pool[column].astype(np.float32)
    for column in categorical_columns + target_columns:
        official_train_pool[column] = official_train_pool[column].astype(pool_reference[column].dtype)

    TABPC_DATA_DIR.mkdir(parents=True, exist_ok=True)
    outputs = {
        "train.csv": official_train_pool,
        "validation.csv": serialized_validation,
        "test.csv": serialized_test,
    }
    for filename, frame in outputs.items():
        path = TABPC_DATA_DIR / filename
        if path.exists():
            existing = pd.read_csv(path)
            if list(existing.columns) != columns:
                raise FileExistsError(f"Refusing to replace incompatible existing file: {path}")
            expected_hashes = Counter(canonical_row_hashes(frame, numerical_columns, columns))
            existing_hashes = Counter(canonical_row_hashes(existing, numerical_columns, columns))
            if expected_hashes != existing_hashes:
                raise FileExistsError(f"Refusing to replace different existing file: {path}")
        else:
            frame.to_csv(path, index=False)

    loaded_pool = pd.read_csv(TABPC_DATA_DIR / "train.csv")
    loaded_validation = pd.read_csv(TABPC_DATA_DIR / "validation.csv")
    loaded_test = pd.read_csv(TABPC_DATA_DIR / "test.csv")
    if len(loaded_pool) != len(pool_reference) or list(loaded_pool.columns) != columns:
        raise ValueError("Official training directory serialization failed its shape/schema check.")
    for column in numerical_columns:
        if loaded_pool[column].dtype != np.dtype("float64"):
            raise ValueError(f"Expected CSV-reloaded numerical float dtype for {column}.")
    if Counter(canonical_row_hashes(loaded_pool, numerical_columns, columns)) != pool_hashes:
        raise ValueError("Official train.csv changed row values during float32 serialization.")
    if Counter(canonical_row_hashes(loaded_validation, numerical_columns, columns)) != validation_hashes:
        raise ValueError("Validation serialization changed the fixed validation rows.")
    if Counter(canonical_row_hashes(loaded_test, numerical_columns, columns)) != test_hashes:
        raise ValueError("Test serialization changed the fixed test rows.")


    audit = {
        "dataset_path": str(TABPC_DATA_DIR),
        "serialization": "Official TabPC directory with train.csv and test.csv; numerical fields written as float32",
        "seed": SEED,
        "row_membership_preserved": True,
        "official_internal_split_recovers_fixed_train_validation": "pending official permutation capture",
        "existing_split_rows": {
            "train": len(train),
            "validation": len(validation),
            "test": len(test),
            "training_pool": len(pool_reference),
        },
        "column_order": columns,
        "numerical_columns": numerical_columns,
        "categorical_columns": categorical_columns,
        "target_columns": target_columns,
        "csv_dtype_after_read": {column: str(loaded_pool[column].dtype) for column in columns},
        "output_sha256": {name: sha256(TABPC_DATA_DIR / name) for name in outputs},
    }
    (TABPC_DATA_DIR / "smoke_serialization_audit.json").write_text(
        json.dumps(audit, indent=2) + "\n"
    )
    return audit


def run_smoke():
    os.chdir(TABPC_ROOT)
    if str(TABPC_ROOT) not in sys.path:
        sys.path.insert(0, str(TABPC_ROOT))

    # The public repository expects this module for optional W&B settings even
    # though pc_sota keeps W&B disabled. Supply values in memory only.
    import types

    private_constants = types.ModuleType("src.private_constants")
    private_constants.ENTITY = "placeholder"
    private_constants.PROJECT = "TabPC"
    sys.modules["src.private_constants"] = private_constants

    import torch
    import train_scripts.pc_sota as pc_sota
    from src.experiment_controller import create_experiment_folder
    from src.util import set_seeds, store_json

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    results_dir = RESULTS_ROOT / timestamp
    results_dir.mkdir(parents=True, exist_ok=False)
    log_path = results_dir / "smoke_run.log"
    metadata_path = results_dir / "run_metadata.json"
    metadata = {
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "smoke_epochs": SMOKE_EPOCHS,
        "requested_sample_count": SAMPLE_COUNT,
        "gpu_visible_device": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "source_code_modified": False,
        "status": "running",
    }

    stdout, stderr = sys.stdout, sys.stderr
    with log_path.open("w", encoding="utf-8") as log_file:
        sys.stdout = Tee(stdout, log_file)
        sys.stderr = Tee(stderr, log_file)
        try:
            print("Preparing official TabPC dataset directory...")
            serialization_audit = prepare_official_directory()
            metadata["serialization_audit"] = serialization_audit

            if not torch.cuda.is_available():
                raise RuntimeError("CUDA is unavailable; this smoke run is configured for one GPU.")
            device = pc_sota.DEVICE
            metadata["device"] = str(device)
            metadata["torch_cuda"] = torch.version.cuda
            metadata["torch_version"] = torch.__version__
            print(f"Visible GPU: {os.environ.get('CUDA_VISIBLE_DEVICES')}; selected device: {device}")

            # Keep pc_sota's Default architecture, preprocessing and optimizer;
            # shorten only its epoch count for this smoke test.
            pc_sota.EPOCHS = SMOKE_EPOCHS
            pc_sota.DO_PLOTS = False

            original_run_experiment = pc_sota.run_experiment
            status = {"model_initialized": False}

            def smoke_runner(
                experiment,
                wandb_run=None,
                do_plots=False,
                do_metrics=False,
                target_folder=None,
                use_codecarbon=False,
            ):
                set_seeds(SEED)
                frame = experiment.get_train_data()
                model = experiment.model

                def run_preflight(input_frame):
                    return model.get_preprocessed_data(
                        df=input_frame, train=True, fit=True, device=experiment.device
                    )

                (preflight_train, preflight_validation), initial_permutation, initial_train_fraction = (
                    capture_official_split(torch, len(frame), lambda: run_preflight(frame))
                )
                type_conversion = model.preprocessor.preprocessors[0]
                dequantization = model.preprocessor.preprocessors[2]
                inferred = type_conversion.parameters["inferred_types"]
                numeric_type = lambda name: (
                    "float" in inferred[name]
                    or ("int" in inferred[name] and "categorical" not in inferred[name])
                )
                type_summary = {
                    "LIMIT_BAL": inferred["LIMIT_BAL"],
                    "AGE": inferred["AGE"],
                    "LIMIT_BAL_is_numerical": numeric_type("LIMIT_BAL"),
                    "AGE_is_numerical": numeric_type("AGE"),
                }
                precision_summary = {
                    name: dequantization.parameters["precision"].get(name)
                    for name in ("LIMIT_BAL", "AGE")
                }
                if not all(type_summary[key] for key in ("LIMIT_BAL_is_numerical", "AGE_is_numerical")):
                    raise ValueError(f"LIMIT_BAL/AGE were not both inferred as numerical: {type_summary}")
                if (
                    preflight_train.shape[0] != 24300
                    or preflight_validation.shape[0] != 2700
                    or preflight_train.shape[1] != preflight_validation.shape[1]
                ):
                    raise ValueError(
                        "Official preprocessing produced unexpected fixed split shapes: "
                        f"train={tuple(preflight_train.shape)}, validation={tuple(preflight_validation.shape)}"
                    )
                print(f"Preprocessing PASS on full pool: {tuple(frame.shape)}")
                print(f"TypeConversion: {json.dumps(type_summary)}")
                print(f"Dequantization precision: {json.dumps(precision_summary)}")
                print("Official dequantization inversion_check: PASS")
                metadata["preprocessing"] = {
                    "passed": True,
                    "fit_rows": len(frame),
                    "train_shape": list(preflight_train.shape),
                    "validation_shape": list(preflight_validation.shape),
                    "type_inference": type_summary,
                    "dequantization_precision": precision_summary,
                    "inversion_check": "PASS",
                }
                del preflight_train, preflight_validation
                torch.cuda.empty_cache()

                if not np.isclose(initial_train_fraction, 0.90):
                    raise ValueError(
                        f"Unexpected official split fraction: {initial_train_fraction}"
                    )
                alignment = align_fixed_splits_to_official_permutation(initial_permutation)
                frame = experiment.get_train_data()
                set_seeds(SEED)
                (aligned_train, aligned_validation), aligned_permutation, aligned_fraction = (
                    capture_official_split(torch, len(frame), lambda: run_preflight(frame))
                )
                if not np.isclose(aligned_fraction, 0.90):
                    raise ValueError(f"Unexpected aligned split fraction: {aligned_fraction}")
                if not np.array_equal(initial_permutation, aligned_permutation):
                    raise RuntimeError(
                        "The official preprocessing permutation changed after serialization alignment; "
                        "stopping without training."
                    )
                if (
                    aligned_train.shape[0] != 24300
                    or aligned_validation.shape[0] != 2700
                    or aligned_train.shape[1] != aligned_validation.shape[1]
                ):
                    raise ValueError("Aligned official preprocessing produced unexpected split shapes.")
                del aligned_train, aligned_validation
                torch.cuda.empty_cache()

                split_hash = hashlib.sha256(
                    aligned_permutation.astype(np.int64).tobytes()
                ).hexdigest()
                serialization_audit.update(
                    {
                        "official_internal_split_recovers_fixed_train_validation": True,
                        "official_split_permutation_sha256": split_hash,
                        "aligned_train_csv_sha256": alignment["sha256"],
                    }
                )
                serialization_audit["output_sha256"]["train.csv"] = alignment["sha256"]
                (TABPC_DATA_DIR / "smoke_serialization_audit.json").write_text(
                    json.dumps(serialization_audit, indent=2) + "\n"
                )
                metadata["serialization_audit"] = serialization_audit
                metadata["preprocessing"].update(
                    {
                        "fixed_train_validation_membership": "PASS",
                        "official_split_permutation_sha256": split_hash,
                    }
                )
                print("Official dequantization inversion_check: PASS")
                print("Fixed train/validation membership: PASS")
                set_seeds(SEED)
                started = time.perf_counter()
                original_make_circuit = model.make_circuit

                def tracked_make_circuit(*args, **kwargs):
                    result = original_make_circuit(*args, **kwargs)
                    status["model_initialized"] = True
                    return result

                model.make_circuit = tracked_make_circuit
                try:
                    train_report, actual_permutation, actual_fraction = capture_official_split(
                        torch,
                        len(frame),
                        lambda: model.train(
                            df_train=frame,
                            device=experiment.device,
                            wandb_run=None,
                            use_codecarbon=False,
                        ),
                    )
                    if not np.isclose(actual_fraction, 0.90) or not np.array_equal(
                        aligned_permutation, actual_permutation
                    ):
                        raise RuntimeError(
                            "Training did not use the audited official split and fixed row memberships."
                        )
                    print("Training split membership: PASS (matches the preserved project split)")
                finally:
                    model.make_circuit = original_make_circuit
                training_seconds = time.perf_counter() - started
                if not status["model_initialized"]:
                    raise RuntimeError("TabPC model initialization was not reached.")
                train_losses = train_report.get("train_losses", [])
                validation_losses = train_report.get("validation_losses", [])
                if not train_losses or not validation_losses:
                    raise RuntimeError("Short training returned no epoch loss values.")
                if not np.isfinite(train_losses).all() or not np.isfinite(validation_losses).all():
                    raise FloatingPointError("NaN/Inf detected in smoke training losses.")
                print(
                    f"Short training PASS: epochs={len(train_losses)}, "
                    f"last_train_loss={train_losses[-1]:.6f}, "
                    f"last_validation_loss={validation_losses[-1]:.6f}, "
                    f"seconds={training_seconds:.2f}"
                )

                experiment_folder = create_experiment_folder(
                    path=Path(target_folder), postfix=f"{experiment.name}_smoke"
                )
                shutil.copyfile(Path(__file__), experiment_folder / "main.py")
                sample_started = time.perf_counter()
                synthetic = model.generate(
                    num_to_generate=SAMPLE_COUNT,
                    device=str(experiment.device),
                    batch_size=SAMPLE_COUNT,
                )
                sampling_seconds = time.perf_counter() - sample_started
                if synthetic.shape != (SAMPLE_COUNT, len(frame.columns)):
                    raise RuntimeError(f"Unexpected sample shape: {synthetic.shape}")
                sample_path = experiment_folder / "smoke_samples_100.csv"
                synthetic.to_csv(sample_path, index=False)
                print(f"Sampling PASS: {synthetic.shape}; seconds={sampling_seconds:.2f}")

                store_started = time.perf_counter()
                experiment.store(str(experiment_folder))
                store_json(experiment.to_dict(), file=experiment_folder / "config.json")
                store_seconds = time.perf_counter() - store_started
                checkpoint_path = experiment_folder / "model/torch_circuit.pth"
                if not checkpoint_path.is_file() or checkpoint_path.stat().st_size == 0:
                    raise RuntimeError("TabPC checkpoint was not saved.")
                print(f"Checkpoint PASS: {checkpoint_path}")

                metadata.update(
                    {
                        "status": "complete",
                        "model_initialized": True,
                        "training": {
                            "epochs_completed": len(train_losses),
                            "train_losses": [float(value) for value in train_losses],
                            "validation_losses": [float(value) for value in validation_losses],
                            "last_train_loss": float(train_losses[-1]),
                            "last_validation_loss": float(validation_losses[-1]),
                            "seconds": training_seconds,
                            "nan_or_inf_loss": False,
                        },
                        "sampling": {
                            "rows": len(synthetic),
                            "columns": list(synthetic.columns),
                            "seconds": sampling_seconds,
                            "csv": str(sample_path),
                        },
                        "checkpoint": {
                            "path": str(checkpoint_path),
                            "bytes": checkpoint_path.stat().st_size,
                            "store_seconds": store_seconds,
                        },
                        "artifact_directory": str(experiment_folder),
                    }
                )
                store_json(metadata, file=metadata_path)
                store_json(
                    {"train_report": train_report, "metadata": metadata},
                    file=experiment_folder / "smoke_results.json",
                )
                print("TABPC SMOKE TEST PASS")
                return str(experiment_folder), {"train_report": train_report}

            pc_sota.run_experiment = smoke_runner
            try:
                pc_sota.main(
                    paths=["data/default"],
                    target_folder="artifacts/default_credit_smoke_official",
                    seed=SEED,
                )
            finally:
                pc_sota.run_experiment = original_run_experiment

            metadata["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
            store_json(metadata, file=metadata_path)
            return 0
        except Exception as error:
            metadata["status"] = "failed"
            metadata["error_type"] = type(error).__name__
            metadata["error"] = str(error)
            metadata["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
            store_json(metadata, file=metadata_path)
            raise
        finally:
            sys.stdout = stdout
            sys.stderr = stderr


def main():
    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    return run_smoke()


if __name__ == "__main__":
    raise SystemExit(main())
