"""Run official main TabPC training, best-checkpoint sampling, and basic checks.

This launcher leaves TabPC source unchanged. It uses pc_sota.main to construct
the official Default model and calls the official model training and sampling
methods. Outputs and progress are written to a run-specific directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import time
import traceback
import types
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from run_tabpc_smoke_official_format import canonical_row_hashes, sha256


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TABPC_ROOT = PROJECT_ROOT / "TabPC"
SOURCE_DIR = PROJECT_ROOT / "data/processed/default_credit"
DATA_DIR = TABPC_ROOT / "data/default"
RESULTS_ROOT = PROJECT_ROOT / "results/tabpc/default_credit/full"
ARTIFACT_ROOT = TABPC_ROOT / "artifacts/default_credit_full"
SYNTHETIC_PATH = PROJECT_ROOT / "data/synthetic/default_credit/tabpc_main_best_24300.csv"
TARGET = "default payment next month"
SEED = 42
TRAIN_ROWS = 24_300
VALIDATION_ROWS = 2_700
POOL_ROWS = TRAIN_ROWS + VALIDATION_ROWS
MAX_EPOCHS = 150
EXPECTED_HASHES = {
    "official_train": "f2124c7e9d0162ebb893e7b96ecfcb24c5c712b66ba653d1abd586601ec3c48f",
    "fixed_train": "fa228b52856016ea7723905875617153cbd14e91df222ca113565bbfba12eb6f",
    "fixed_validation": "41fd2688ac1879b293eff3b6a2b469893828a74acefd2e5baa21b32f6dcec209",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json_atomic(path: Path, value: dict) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def verify_inputs():
    for name, path in {
        "official_train": DATA_DIR / "train.csv",
        "fixed_train": SOURCE_DIR / "train.csv",
        "fixed_validation": SOURCE_DIR / "validation.csv",
    }.items():
        actual = sha256(path)
        if actual != EXPECTED_HASHES[name]:
            raise ValueError(f"{name} changed since the successful smoke test: {path}")

    audit = json.loads((DATA_DIR / "smoke_serialization_audit.json").read_text())
    if audit["official_internal_split_recovers_fixed_train_validation"] is not True:
        raise ValueError("Smoke audit did not confirm the fixed train/validation membership.")
    if audit["aligned_train_csv_sha256"] != EXPECTED_HASHES["official_train"]:
        raise ValueError("Official train.csv no longer matches the successful smoke input.")

    pool = pd.read_csv(DATA_DIR / "train.csv")
    fixed_train = pd.read_csv(SOURCE_DIR / "train.csv")
    fixed_validation = pd.read_csv(SOURCE_DIR / "validation.csv")
    columns = list(pool.columns)
    if (
        pool.shape != (POOL_ROWS, 24)
        or len(fixed_train) != TRAIN_ROWS
        or len(fixed_validation) != VALIDATION_ROWS
        or columns != list(fixed_train.columns)
        or columns != list(fixed_validation.columns)
        or columns[-1] != TARGET
        or "ID" in columns
    ):
        raise ValueError("Fixed Default split sizes or column order changed.")

    numerical = audit["numerical_columns"]
    categorical = audit["categorical_columns"]
    if len(numerical) != 14 or len(categorical) != 9:
        raise ValueError("Official Default column roles changed.")
    pool_hashes = Counter(canonical_row_hashes(pool, numerical, columns))
    source_hashes = Counter(canonical_row_hashes(fixed_train, numerical, columns))
    source_hashes += Counter(canonical_row_hashes(fixed_validation, numerical, columns))
    if pool_hashes != source_hashes:
        raise ValueError("Official train.csv no longer contains the fixed train/validation row multiset.")
    for column in numerical:
        values = pool[column].to_numpy(dtype=np.float64)
        if not np.array_equal(values, values.astype(np.float32).astype(np.float64)):
            raise ValueError(f"{column} is not serialized from float32 values.")
    return audit, pool, fixed_train, fixed_validation


def validate_sample(sample: pd.DataFrame, fixed_train: pd.DataFrame, audit: dict) -> dict:
    columns = list(fixed_train.columns)
    numerical = audit["numerical_columns"]
    categorical = audit["categorical_columns"]
    same_columns = list(sample.columns) == columns
    shape_ok = sample.shape == (TRAIN_ROWS, len(columns))
    nan_cells = int(sample.isna().sum().sum())
    numeric_values = sample[numerical].apply(pd.to_numeric, errors="coerce")
    nonnumeric_cells = int(numeric_values.isna().sum().sum())
    inf_cells = int(np.isinf(numeric_values.to_numpy(dtype=np.float64)).sum())

    target_counts = {
        str(int(key)) if float(key).is_integer() else str(key): int(value)
        for key, value in sample[TARGET].value_counts(dropna=False).items()
        if pd.notna(key)
    }
    target_values = set(sample[TARGET].dropna().unique().tolist())
    target_valid = bool(target_values.issubset({0, 1}) and len(target_values) > 0)
    invalid_categories = {
        column: int((~sample[column].isin(set(fixed_train[column].dropna()))).sum())
        for column in categorical
    }
    exact_duplicate_rows = int(sample.duplicated().sum())
    exact_real_match_rows = None
    if same_columns and nan_cells == 0 and nonnumeric_cells == 0 and inf_cells == 0:
        real_keys = set(map(tuple, fixed_train[columns].to_numpy(dtype=np.float64)))
        exact_real_match_rows = sum(
            tuple(row) in real_keys
            for row in sample[columns].to_numpy(dtype=np.float64)
        )

    critical_ok = (
        same_columns
        and shape_ok
        and nan_cells == 0
        and nonnumeric_cells == 0
        and inf_cells == 0
        and target_valid
        and all(count == 0 for count in invalid_categories.values())
    )
    return {
        "shape": list(sample.shape),
        "column_order_valid": same_columns,
        "shape_valid": shape_ok,
        "nan_cells": nan_cells,
        "nonnumeric_numerical_cells": nonnumeric_cells,
        "inf_numerical_cells": inf_cells,
        "target_values_valid": target_valid,
        "target_distribution": target_counts,
        "target_proportions": {
            key: value / len(sample) for key, value in target_counts.items()
        },
        "invalid_categorical_count_by_column": invalid_categories,
        "exact_duplicate_rows_within_synthetic": exact_duplicate_rows,
        "synthetic_rows_exactly_matching_real_train": exact_real_match_rows,
        "basic_integrity_pass": bool(critical_ok),
        "ready_for_next_evaluation": bool(critical_ok),
    }


def run(run_id: str) -> None:
    results_dir = RESULTS_ROOT / run_id
    results_dir.mkdir(parents=True, exist_ok=True)
    status_path = results_dir / "status.json"
    if status_path.exists():
        raise FileExistsError(f"Run status already exists: {status_path}")
    if SYNTHETIC_PATH.exists():
        raise FileExistsError(f"Refusing to overwrite synthetic output: {SYNTHETIC_PATH}")

    status = {"run_id": run_id, "stage": "starting", "started_at_utc": utc_now()}

    def update(stage: str, **details) -> None:
        status.update({"stage": stage, "updated_at_utc": utc_now(), **details})
        write_json_atomic(status_path, status)

    update("checking_inputs")
    try:
        audit, pool, fixed_train, fixed_validation = verify_inputs()
        if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
            raise RuntimeError("This run is pinned to physical GPU 1.")
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("Exactly one visible CUDA device is required.")

        os.chdir(TABPC_ROOT)
        sys.path.insert(0, str(TABPC_ROOT))
        private_constants = types.ModuleType("src.private_constants")
        private_constants.ENTITY = "placeholder"
        private_constants.PROJECT = "TabPC"
        sys.modules["src.private_constants"] = private_constants

        import src.models.model as model_module
        import src.nn.training as training_module
        import train_scripts.pc_sota as pc_sota
        from src.experiment_config import load_experiment
        from src.util import set_seeds, store_json

        if (
            pc_sota.WANDB
            or pc_sota.EPOCHS != MAX_EPOCHS
            or pc_sota.PATIENCE != 10
            or pc_sota.validation_size != 0.10
        ):
            raise ValueError("The official pc_sota main configuration changed.")

        ARTIFACT_ROOT.mkdir(parents=True, exist_ok=True)
        artifact_dir = ARTIFACT_ROOT / f"{run_id}_pc_default"
        artifact_dir.mkdir(exist_ok=False)
        shutil.copyfile(Path(__file__), artifact_dir / "runner.py")
        input_hashes = {
            "official_train": EXPECTED_HASHES["official_train"],
            "fixed_train": EXPECTED_HASHES["fixed_train"],
            "fixed_validation": EXPECTED_HASHES["fixed_validation"],
        }
        update(
            "initializing",
            artifact_directory=str(artifact_dir),
            gpu_name=torch.cuda.get_device_name(0),
            input_sha256=input_hashes,
            training_pool_rows=POOL_ROWS,
            actual_training_rows=TRAIN_ROWS,
            validation_rows=VALIDATION_ROWS,
        )

        def run_full_experiment(
            experiment,
            wandb_run=None,
            do_plots=False,
            do_metrics=False,
            target_folder=None,
            use_codecarbon=False,
        ):
            model = experiment.model
            opt = model.optimization
            if (
                experiment.dataset_path != "data/default"
                or experiment.seed != SEED
                or experiment.name != "pc_default"
                or model.num_input_units != 512
                or model.num_sum_units != 512
                or opt.epochs != MAX_EPOCHS
                or opt.batch_size != 512
                or opt.optimizer_class is not torch.optim.RAdam
                or opt.optimizer_hyperparameters.get("lr") != 0.1
                or opt.lr_scheduler_class is not torch.optim.lr_scheduler.ReduceLROnPlateau
                or opt.lr_scheduler_params.get("factor") != 0.85
                or opt.patience != 10
                or not opt.restore_best_validation_model
            ):
                raise ValueError("Official main TabPC model settings do not match the requested protocol.")
            preprocessor_names = [part.__class__.__name__ for part in model.preprocessor.preprocessors]
            if "Dequantization" not in preprocessor_names or "QuantileNormalizer" not in preprocessor_names:
                raise ValueError("Official dequantization or quantile normalization is missing.")
            if model.fit_preprocessor_only_on_train:
                raise ValueError("The official main preprocessing behavior changed.")

            frame = experiment.get_train_data()
            if list(frame.columns) != list(pool.columns) or len(frame) != POOL_ROWS:
                raise ValueError("Official runner loaded a different training pool.")
            row_hashes = canonical_row_hashes(frame, audit["numerical_columns"], list(frame.columns))
            expected_train_hashes = Counter(
                canonical_row_hashes(fixed_train, audit["numerical_columns"], list(frame.columns))
            )
            expected_validation_hashes = Counter(
                canonical_row_hashes(fixed_validation, audit["numerical_columns"], list(frame.columns))
            )
            expected_permutation_hash = audit["official_split_permutation_sha256"]
            split_observation = {}

            original_split = model_module.split_torch_dataset
            original_scheduler_builder = opt.build_lr_scheduler
            original_loss_plot = training_module.loss_plot
            tracker = {"epoch": 0, "best_epoch": None, "best_loss": math.inf, "state": None}

            def guarded_split(tensor, train_size):
                original_randperm = torch.randperm

                def checked_randperm(n, *args, **kwargs):
                    indices = original_randperm(n, *args, **kwargs)
                    if int(n) == POOL_ROWS:
                        order = indices.detach().cpu().numpy().astype(np.int64)
                        digest = hashlib.sha256(order.tobytes()).hexdigest()
                        if digest != expected_permutation_hash:
                            raise RuntimeError("Full training split differs from the successful smoke split.")
                        if int(POOL_ROWS * train_size) != TRAIN_ROWS:
                            raise RuntimeError("Official internal split has a different training size.")
                        if Counter(row_hashes[index] for index in order[:TRAIN_ROWS]) != expected_train_hashes:
                            raise RuntimeError("Official split changed the fixed Train membership.")
                        if Counter(row_hashes[index] for index in order[TRAIN_ROWS:]) != expected_validation_hashes:
                            raise RuntimeError("Official split changed the fixed Validation membership.")
                        split_observation["sha256"] = digest
                        split_observation["train_rows"] = TRAIN_ROWS
                        split_observation["validation_rows"] = VALIDATION_ROWS
                    return indices

                torch.randperm = checked_randperm
                try:
                    return original_split(tensor, train_size=train_size)
                finally:
                    torch.randperm = original_randperm

            def tracked_scheduler_builder(optimizer):
                scheduler = original_scheduler_builder(optimizer)
                original_step = scheduler.step

                def tracked_step(metric, *args, **kwargs):
                    tracker["epoch"] += 1
                    loss = float(metric)
                    if math.isfinite(loss) and loss < tracker["best_loss"]:
                        tracker["best_loss"] = loss
                        tracker["best_epoch"] = tracker["epoch"]
                        tracker["state"] = {
                            key: value.detach().cpu().clone()
                            for key, value in model.circuit.state_dict().items()
                        }
                    update(
                        "training",
                        current_epoch=tracker["epoch"],
                        last_validation_loss=loss,
                        best_epoch=tracker["best_epoch"],
                        best_validation_loss=tracker["best_loss"],
                    )
                    return original_step(metric, *args, **kwargs)

                scheduler.step = tracked_step
                return scheduler

            def redirected_loss_plot(*args, **kwargs):
                kwargs["path"] = str(artifact_dir)
                return original_loss_plot(*args, **kwargs)

            set_seeds(SEED)
            model_module.split_torch_dataset = guarded_split
            opt.build_lr_scheduler = tracked_scheduler_builder
            training_module.loss_plot = redirected_loss_plot
            update("training", current_epoch=0)
            print(f"Starting official main TabPC: {experiment.name}, rows={POOL_ROWS}, GPU={torch.cuda.get_device_name(0)}", flush=True)
            start_training = time.perf_counter()
            try:
                report = model.train(
                    df_train=frame,
                    device=experiment.device,
                    wandb_run=None,
                    use_codecarbon=False,
                )
            finally:
                model_module.split_torch_dataset = original_split
                opt.build_lr_scheduler = original_scheduler_builder
                training_module.loss_plot = original_loss_plot
            training_seconds = time.perf_counter() - start_training

            train_losses = report["train_losses"]
            validation_losses = report["validation_losses"]
            final_epoch = len(train_losses)
            if (
                not split_observation
                or final_epoch != len(validation_losses)
                or final_epoch != tracker["epoch"]
                or not 1 <= final_epoch <= MAX_EPOCHS
                or not np.isfinite(train_losses).all()
                or not np.isfinite(validation_losses).all()
                or tracker["state"] is None
                or not np.isclose(tracker["best_loss"], min(validation_losses), rtol=0, atol=1e-10)
            ):
                raise RuntimeError("Full training report, losses, or best-state tracking is inconsistent.")

            pd.DataFrame(
                {
                    "epoch": np.arange(1, final_epoch + 1),
                    "train_loss": train_losses,
                    "validation_loss": validation_losses,
                }
            ).to_csv(results_dir / "train_validation_losses.csv", index=False)
            store_json(report, file=results_dir / "official_train_report.json")

            # The official loop keeps a shallow state_dict reference. Restore
            # an immutable copy of the true lowest-validation-loss weights.
            model.circuit.load_state_dict(tracker["state"])
            model.circuit.eval()
            store_json(experiment.to_dict(), file=artifact_dir / "config.json")
            experiment.store(str(artifact_dir))
            checkpoint = artifact_dir / "model/torch_circuit.pth"
            if not checkpoint.is_file() or checkpoint.stat().st_size == 0:
                raise RuntimeError("The best TabPC checkpoint was not saved.")

            loaded = load_experiment(artifact_dir)
            loaded_state = loaded.model.circuit.state_dict()
            if any(
                not torch.equal(loaded_state[key].detach().cpu(), value)
                for key, value in tracker["state"].items()
            ):
                raise RuntimeError("The reloaded checkpoint differs from the best validation snapshot.")
            update(
                "checkpoint_saved",
                checkpoint=str(checkpoint),
                best_epoch=tracker["best_epoch"],
                best_validation_loss=tracker["best_loss"],
                final_epoch=final_epoch,
                early_stopped=final_epoch < MAX_EPOCHS,
                training_seconds=training_seconds,
            )
            print(
                f"Training complete: final_epoch={final_epoch}, best_epoch={tracker['best_epoch']}, "
                f"best_val_loss={tracker['best_loss']:.6f}, seconds={training_seconds:.2f}",
                flush=True,
            )

            update("sampling", requested_rows=TRAIN_ROWS)
            set_seeds(SEED)
            sampling_start = time.perf_counter()
            sample = loaded.model.generate(
                num_to_generate=TRAIN_ROWS,
                device=str(experiment.device),
                batch_size=512,
            )
            sampling_seconds = time.perf_counter() - sampling_start
            artifact_sample = artifact_dir / "generated_24300.csv"
            sample.to_csv(artifact_sample, index=False)
            update("validating", artifact_sample=str(artifact_sample))
            validation = validate_sample(sample, fixed_train, audit)
            write_json_atomic(results_dir / "synthetic_validation.json", validation)
            if validation["basic_integrity_pass"]:
                SYNTHETIC_PATH.parent.mkdir(parents=True, exist_ok=True)
                if SYNTHETIC_PATH.exists():
                    raise FileExistsError(f"Refusing to overwrite {SYNTHETIC_PATH}")
                shutil.copyfile(artifact_sample, SYNTHETIC_PATH)

            metadata = {
                "status": "complete" if validation["basic_integrity_pass"] else "validation_failed",
                "finished_at_utc": utc_now(),
                "run_id": run_id,
                "official_entrypoint": "train_scripts.pc_sota.main",
                "official_source_modified": False,
                "dataset_path": "data/default",
                "seed": SEED,
                "gpu_visible_device": "1",
                "actual_training_rows": TRAIN_ROWS,
                "validation_rows": VALIDATION_ROWS,
                "test_used_for_training_or_selection": False,
                "official_split": split_observation,
                "config_path": str(artifact_dir / "config.json"),
                "training_time_seconds": training_seconds,
                "final_epoch": final_epoch,
                "early_stopped": final_epoch < MAX_EPOCHS,
                "best_epoch": tracker["best_epoch"],
                "best_validation_loss": tracker["best_loss"],
                "best_checkpoint": str(checkpoint),
                "best_checkpoint_sha256": sha256(checkpoint),
                "checkpoint_verified_after_reload": True,
                "train_loss_last": train_losses[-1],
                "validation_loss_last": validation_losses[-1],
                "sampling_seconds": sampling_seconds,
                "artifact_sample": str(artifact_sample),
                "synthetic_path": str(SYNTHETIC_PATH) if validation["basic_integrity_pass"] else None,
                "synthetic_validation": validation,
                "ready_for_next_evaluation": validation["ready_for_next_evaluation"],
            }
            write_json_atomic(results_dir / "run_metadata.json", metadata)
            update(
                metadata["status"],
                synthetic_path=metadata["synthetic_path"],
                ready_for_next_evaluation=metadata["ready_for_next_evaluation"],
            )
            print(f"Final status: {metadata['status']}; synthetic shape={sample.shape}", flush=True)
            return str(artifact_dir), {"train_report": report}

        original_run_experiment = pc_sota.run_experiment
        pc_sota.run_experiment = run_full_experiment
        try:
            pc_sota.main(
                paths=["data/default"],
                target_folder=str(ARTIFACT_ROOT),
                seed=SEED,
            )
        finally:
            pc_sota.run_experiment = original_run_experiment
    except Exception as error:
        update("failed", error_type=type(error).__name__, error=str(error), traceback=traceback.format_exc())
        raise


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    run(args.run_id)


if __name__ == "__main__":
    main()
