"""Train TabPC with preprocessing and Chow-Liu structure fit only on train."""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
import traceback
import types
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch


ROOT = Path(__file__).resolve().parents[1]
OFFICIAL = ROOT / "TabPC"
DATA = OFFICIAL / "data/fraud_detection"
PREPARATION = ROOT / "results/tabpc/fraud_detection/preparation.json"
RUN_ID = os.environ.get("DXCEL_RUN_ID", "train_only_v1")
RESULTS = ROOT / "results/tabpc/fraud_detection/full" / RUN_ID
ARTIFACT = OFFICIAL / "artifacts/fraud_detection_full" / RUN_ID
SYNTHETIC = ROOT / "data/synthetic/fraud_detection/tabpc_train_only_best_1167007.csv"
NUMERICAL = ["amt", "lat", "long", "city_pop", "merch_lat", "merch_long", "age"]
CATEGORICAL = ["transaction_hour", "transaction_weekday", "transaction_month", "merchant",
               "category", "gender", "city", "state", "job"]
TARGET = "is_fraud"
TRAIN_ROWS = 1_050_306
VALIDATION_ROWS = 116_701
SAMPLE_ROWS = TRAIN_ROWS + VALIDATION_ROWS
SEED = 42


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def save(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def main() -> None:
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        raise RuntimeError("Expected one visible device: physical GPU 0")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Exactly one visible CUDA device is required")
    if not PREPARATION.is_file():
        raise FileNotFoundError(PREPARATION)
    prepared = json.loads(PREPARATION.read_text())
    if sha256(DATA / "train.csv") != prepared["official_train_sha256"]:
        raise RuntimeError("TabPC registered input changed")
    if RESULTS.exists() or ARTIFACT.exists() or SYNTHETIC.exists():
        raise FileExistsError("Existing TabPC fraud run, checkpoint, or sample")
    RESULTS.mkdir(parents=True)
    ARTIFACT.mkdir(parents=True)
    status_path = RESULTS / "status.json"
    status = {
        "model": "TabPC", "dataset": "fraud_detection", "stage": "initializing",
        "started_at_utc": now(), "seed": SEED, "gpu_physical": 0,
        "gpu_name": torch.cuda.get_device_name(0), "train_rows": TRAIN_ROWS,
        "validation_rows": VALIDATION_ROWS, "sample_rows": SAMPLE_ROWS,
        "source_train_sha256": sha256(ROOT / "TabDiff/data/fraud_detection/train.csv"),
        "source_validation_sha256": sha256(ROOT / "TabDiff/data/fraud_detection/test.csv"),
        "preprocessor_fit_scope": "train_only",
        "structure_fit_scope": "train_only",
        "official_source_modified": False,
        "external_test_or_privacy_holdout_read": False,
    }
    save(status_path, status)

    def update(stage: str, **extra: object) -> None:
        status.update(stage=stage, updated_at_utc=now(), **extra)
        save(status_path, status)

    try:
        os.chdir(OFFICIAL)
        sys.path.insert(0, str(OFFICIAL))
        sys.path.insert(0, str(OFFICIAL / "cirkit"))
        private_constants = types.ModuleType("src.private_constants")
        private_constants.ENTITY = "placeholder"
        private_constants.PROJECT = "TabPC"
        sys.modules["src.private_constants"] = private_constants

        from src.experiment_config import ExperimentConfig, load_experiment
        import src.models.model as model_module
        from src.models.probabilistic_circuit import ProbabilisticCircuit
        from src.nn.optimization import Optimization
        from src.preprocessors.df_type_conversion import TypeConversion
        from src.preprocessors.nan_handler import NanHandler
        from src.preprocessors.df_dequantization import Dequantization
        from src.preprocessors.df_quantile_normalizer import QuantileNormalizer
        from src.preprocessors.string_to_int import StringToInt
        from src.preprocessors.to_tensor import ToTensor
        from src.util import set_seeds, store_json

        # Values copied from train_scripts.pc_sota's Default branch; the fraud
        # dataset has its own explicit name and leaves the official source intact.
        optimization = Optimization(
            epochs=150, batch_size=512, compile_nn=False,
            lr_scheduler_class=torch.optim.lr_scheduler.ReduceLROnPlateau,
            lr_scheduler_params={"patience": 0, "factor": 0.85, "min_lr": 2e-4},
            optimizer_class=torch.optim.RAdam,
            optimizer_hyperparameters={"lr": 0.1}, patience=10,
        )
        model = ProbabilisticCircuit(
            fit_preprocessor_only_on_train=True,
            optimization=optimization, validation_size=0.10,
            preprocessors=[
                TypeConversion(cat_max_states=50, int_max_states=None),
                NanHandler(handle_inflated_values=True, handle_missing_values=False),
                Dequantization(dequantize=True, dequantize_all_floats=False),
                QuantileNormalizer(invertible=True), StringToInt(), ToTensor(),
            ],
            num_sum_units=512, num_input_units=512, region_graph="chow-liu-tree",
            sum_product_layer="cp", bin_for_mi=15,
        )
        experiment = ExperimentConfig(
            name="pc_fraud_detection", dataset_path="data/fraud_detection",
            model=model, device=torch.device("cuda:0"), seed=SEED,
        )
        source_train = pd.read_csv(ROOT / "TabDiff/data/fraud_detection/train.csv")
        source_validation = pd.read_csv(ROOT / "TabDiff/data/fraud_detection/test.csv")
        for source in (source_train, source_validation):
            source[NUMERICAL] = source[NUMERICAL].astype(np.float32)
        frame = pd.concat([source_train, source_validation], ignore_index=True)
        if frame.shape != (SAMPLE_ROWS, 17) or frame.columns.tolist() != NUMERICAL + CATEGORICAL + [TARGET]:
            raise RuntimeError("Official TabPC loader read an unexpected fraud input")
        if len(source_train) != TRAIN_ROWS or len(source_validation) != VALIDATION_ROWS:
            raise RuntimeError("Source train/validation membership changed")

        original_split = model_module.split_dataset
        original_scheduler_builder = optimization.build_lr_scheduler
        tracker = {"epoch": 0, "best_loss": math.inf, "best_epoch": None, "best_state": None}
        split_seen = {"value": False}

        def guarded_split(df, *, train_size, random_state=None):
            if len(df) != SAMPLE_ROWS or int(len(df) * train_size) != TRAIN_ROWS:
                raise RuntimeError("TabPC train-only split size changed")
            if not df.iloc[:TRAIN_ROWS].reset_index(drop=True).equals(source_train.reset_index(drop=True)):
                raise RuntimeError("TabPC train-only training rows changed")
            if not df.iloc[TRAIN_ROWS:].reset_index(drop=True).equals(source_validation.reset_index(drop=True)):
                raise RuntimeError("TabPC train-only validation rows changed")
            split_seen["value"] = True
            update("split_verified", train_rows=TRAIN_ROWS, validation_rows=VALIDATION_ROWS)
            return source_train.reset_index(drop=True), source_validation.reset_index(drop=True)

        def tracked_scheduler_builder(optimizer):
            scheduler = original_scheduler_builder(optimizer)
            original_step = scheduler.step

            def tracked_step(metric, *args, **kwargs):
                tracker["epoch"] += 1
                loss = float(metric)
                if math.isfinite(loss) and loss < tracker["best_loss"]:
                    tracker["best_loss"] = loss
                    tracker["best_epoch"] = tracker["epoch"]
                    tracker["best_state"] = {
                        key: value.detach().cpu().clone()
                        for key, value in model.circuit.state_dict().items()
                    }
                update("training", current_epoch=tracker["epoch"],
                       last_validation_loss=loss, best_epoch=tracker["best_epoch"],
                       best_validation_loss=tracker["best_loss"])
                return original_step(metric, *args, **kwargs)

            scheduler.step = tracked_step
            return scheduler

        set_seeds(SEED)
        model_module.split_dataset = guarded_split
        optimization.build_lr_scheduler = tracked_scheduler_builder
        update("preprocessing")
        start = time.perf_counter()
        try:
            report = model.train(df_train=frame, device=experiment.device,
                                 wandb_run=None, use_codecarbon=False)
        finally:
            model_module.split_dataset = original_split
            optimization.build_lr_scheduler = original_scheduler_builder
        training_seconds = time.perf_counter() - start
        if not split_seen["value"] or tracker["best_state"] is None:
            raise RuntimeError("TabPC did not verify split or capture best checkpoint")
        losses = report["validation_losses"]
        if len(losses) != tracker["epoch"] or not np.isfinite(losses).all():
            raise RuntimeError("TabPC training losses are incomplete or nonfinite")
        pd.DataFrame({"epoch": range(1, len(losses) + 1),
                      "train_loss": report["train_losses"],
                      "validation_loss": losses}).to_csv(RESULTS / "train_validation_losses.csv", index=False)
        store_json(report, file=RESULTS / "official_train_report.json")
        model.circuit.load_state_dict(tracker["best_state"])
        model.circuit.eval()
        store_json(experiment.to_dict(), file=ARTIFACT / "config.json")
        experiment.store(str(ARTIFACT))
        checkpoint = ARTIFACT / "model/torch_circuit.pth"
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        loaded = load_experiment(ARTIFACT)
        state = loaded.model.circuit.state_dict()
        if any(not torch.equal(state[key].detach().cpu(), value)
               for key, value in tracker["best_state"].items()):
            raise RuntimeError("Reloaded TabPC checkpoint differs from best validation weights")
        update("checkpoint_saved", checkpoint=str(checkpoint),
               checkpoint_sha256=sha256(checkpoint), best_epoch=tracker["best_epoch"],
               best_validation_loss=tracker["best_loss"], final_epoch=len(losses),
               training_seconds=training_seconds)
        del report, losses, state, tracker, model

        set_seeds(SEED)
        update("sampling", requested_rows=SAMPLE_ROWS)
        start = time.perf_counter()
        sample = loaded.model.generate(num_to_generate=SAMPLE_ROWS,
                                       device=str(experiment.device), batch_size=512)
        sampling_seconds = time.perf_counter() - start
        if sample.shape != (SAMPLE_ROWS, 17) or sample.columns.tolist() != NUMERICAL + CATEGORICAL + [TARGET]:
            raise RuntimeError("TabPC sample shape or schema changed")
        numeric = sample[NUMERICAL].apply(pd.to_numeric, errors="coerce")
        reference = pd.read_csv(ROOT / "TabDiff/data/fraud_detection/train.csv", usecols=CATEGORICAL)
        invalid = {column: int((~sample[column].isin(reference[column].unique())).sum())
                   for column in CATEGORICAL}
        integrity = {
            "shape": list(sample.shape), "nan_cells": int(sample.isna().sum().sum()),
            "non_numeric_cells": int(numeric.isna().sum().sum()),
            "infinite_numeric_cells": int(np.isinf(numeric.to_numpy(float)).sum()),
            "invalid_categories": invalid,
            "invalid_target_count": int((~sample[TARGET].isin([0, 1])).sum()),
            "target_counts": {str(k): int(v) for k, v in sample[TARGET].value_counts().items()},
            "internal_duplicate_excess": int(sample.duplicated().sum()),
        }
        integrity["passed"] = bool(
            integrity["nan_cells"] == 0 and integrity["non_numeric_cells"] == 0
            and integrity["infinite_numeric_cells"] == 0 and integrity["invalid_target_count"] == 0
            and all(v == 0 for v in invalid.values())
        )
        save(RESULTS / "integrity.json", integrity)
        if not integrity["passed"]:
            raise RuntimeError("TabPC sample integrity failed")
        SYNTHETIC.parent.mkdir(parents=True, exist_ok=True)
        sample.to_csv(SYNTHETIC, index=False)
        update("generation_complete", completed_at_utc=now(), synthetic=str(SYNTHETIC),
               synthetic_sha256=sha256(SYNTHETIC), sampling_seconds=sampling_seconds,
               integrity=integrity)
    except BaseException as exc:
        update("failed", failed_at_utc=now(), error_type=type(exc).__name__, error=str(exc))
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
