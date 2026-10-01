"""Component smoke test for the unmodified official masked TabTreeFormer.

The official c080cf0 training entrypoint is not used: its LightGBM feature
indices do not match the transformed matrix, and it launches 50 Optuna trials.
This test uses the official Dataset, MLModel leaf API, masked collator,
Transformer config/loss, and sample path with only one optimizer update.
It does not establish readiness of the official end-to-end training command.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from lightgbm import LGBMClassifier
from transformers import AutoModelForCausalLM


ROOT = Path(__file__).resolve().parents[1]
OFFICIAL = ROOT / "TabTreeFormer"
sys.path.insert(0, str(OFFICIAL))

from tabtreeformer.data import Dataset, TrainingDataCollator, _DataOffsetter  # noqa: E402
from tabtreeformer.dsml import LightGBMModel  # noqa: E402
from tabtreeformer.model import (  # noqa: E402
    TabTreeFormer, TokenLoss, Transformer, _update_size,
)


INPUT = ROOT / "data/model_inputs/default_credit/tabtreeformer/train.csv"
MAPPING = ROOT / "data/model_inputs/default_credit/tabtreeformer/category_map.json"
SCHEMA = ROOT / "data/processed/default_credit/tabpc_schema.json"
OUT = ROOT / "results/tabtreeformer/default_credit/smoke"


def main():
    start = time.monotonic()
    torch.manual_seed(42)
    np.random.seed(42)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    device = torch.device("cuda:0")
    data_df = pd.read_csv(INPUT)
    schema = json.loads(SCHEMA.read_text())
    mapping = json.loads(MAPPING.read_text())
    assert data_df.shape == (24300, 24)
    assert list(data_df.columns) == schema["column_order"]
    dataset = Dataset(data_df, schema["target_column"], "bin")
    assert dataset.num_columns == schema["numerical_columns"]
    assert dataset.cat_columns == schema["categorical_columns"] + [schema["target_column"]]
    assert dataset.index_matrix.shape[0] == 24300

    # Diagnostic leaf representation only. Official LightGBMModel.fit() passes
    # original CSV indices to a reordered, target-free feature matrix.
    categorical_indices = list(range(len(dataset.cat_columns) - 1))
    estimator = LGBMClassifier(
        n_estimators=10, max_depth=3, num_leaves=15, learning_rate=0.1,
        random_state=42, n_jobs=1, verbosity=-1,
    )
    estimator.fit(dataset.transformed, dataset.y, categorical_feature=categorical_indices)
    tree = LightGBMModel(dataset)
    tree._base_best_model = estimator
    leaves = tree.apply(dataset.data)
    assert leaves.shape == (24300, 10)
    assert np.min(leaves) >= 0 and np.max(leaves) < tree.n_leaves

    transformer = Transformer(tree)
    transformer.leaf_index_matrix = leaves
    transformer._seq_len = int(2 + leaves.shape[1] + dataset.index_matrix.shape[1])
    transformer._batch_size = 16
    vocab_size = int(tree.n_leaves + 3 + dataset.max_n_categories + dataset.max_n_bins + dataset.max_n_quantiles)
    transformer.config = _update_size(transformer.config, vocab_size, transformer._seq_len)
    lm = AutoModelForCausalLM.from_config(transformer.config).to(device)
    parameters = sum(p.numel() for p in lm.parameters())

    collator = TrainingDataCollator(dataset, leaves, tree.n_leaves, (0.2, 0.4), (0.1, 0.4))
    batch = collator([
        (torch.from_numpy(leaves[i]).long(), torch.from_numpy(dataset.index_matrix[i]).long())
        for i in range(16)
    ])
    masked_count = int((batch["input_ids"] == 2).sum())
    assert masked_count > 0, "Expected masked TabTreeFormer training input"
    batch = batch.to(device)
    loss_fn = TokenLoss(
        quantile_offset=3 + tree.n_leaves + dataset.max_n_categories + dataset.max_n_bins,
        max_n_quantiles=dataset.max_n_quantiles,
        n_quantiles=torch.tensor([0 if t != "quantile" else x for t, x in dataset.index_description], dtype=torch.long),
        data_offset=1 + leaves.shape[1],
    )
    optim = torch.optim.AdamW(lm.parameters(), lr=5e-4)
    lm.train()
    optim.zero_grad()
    outputs = lm(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
    loss = loss_fn(outputs, batch["labels"], shift_labels=True)
    assert torch.isfinite(loss), f"Non-finite masked TokenLoss: {loss}"
    loss.backward()
    optim.step()

    OUT.mkdir(parents=True, exist_ok=True)
    checkpoint = OUT / "transformer_smoke"
    lm.save_pretrained(checkpoint)
    transformer.lm = lm
    ttf = TabTreeFormer()
    ttf.data = dataset
    ttf.ml_model = tree
    ttf.transformer = transformer
    ttf._offsetter = _DataOffsetter(dataset, leaves.shape[1], tree.n_leaves)
    synthetic = ttf.sample(100)
    print("sampled_shape", synthetic.shape, "sampled_columns", list(synthetic.columns), flush=True)
    assert synthetic.shape == (100, 24)
    assert list(synthetic.columns) == schema["column_order"]
    for column in schema["categorical_columns"]:
        reverse = {tag: int(raw) for raw, tag in mapping[column].items()}
        synthetic[column] = synthetic[column].map(reverse)
    assert not synthetic.isna().any().any()
    assert np.isfinite(synthetic[schema["numerical_columns"]].to_numpy(dtype=float)).all()
    assert set(synthetic[schema["target_column"]].unique()).issubset({0, 1})
    sample_path = OUT / "synthetic_smoke_100.csv"
    synthetic.to_csv(sample_path, index=False)

    report = {
        "status": "COMPONENT_SMOKE_PASS",
        "official_commit": "c080cf0",
        "variant": "masked (tree 0.2-0.4, data 0.1-0.4); NOT TTF-NM",
        "full_training_ready": False,
        "why_not_full_training_ready": "Official HEAD import failure and official LightGBM categorical-index misalignment",
        "external_test_read": False,
        "train_rows": len(data_df),
        "numeric_columns": dataset.num_columns,
        "categorical_columns": dataset.cat_columns,
        "token_shape": list(dataset.index_matrix.shape),
        "leaf_shape": list(leaves.shape),
        "n_leaves": int(tree.n_leaves),
        "transformer_parameters": parameters,
        "masked_tokens_in_batch": masked_count,
        "one_step_loss": float(loss.detach().cpu()),
        "checkpoint": str(checkpoint),
        "synthetic_path": str(sample_path),
        "synthetic_shape": list(synthetic.shape),
        "target_counts": {str(k): int(v) for k, v in synthetic[schema["target_column"]].value_counts().sort_index().items()},
        "source_modified": False,
        "elapsed_seconds": time.monotonic() - start,
    }
    (OUT / "smoke_result.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
