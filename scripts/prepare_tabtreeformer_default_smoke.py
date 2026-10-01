"""Serialize the fixed Default Train for TabTreeFormer's heuristic schema.

No split membership or value is changed. Categorical feature values are given
reversible string tags so the official Dataset heuristic treats PAY statuses
with >10 distinct integer values as categorical. The external Test is not read.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from pandas.testing import assert_frame_equal


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/processed/default_credit"
SCHEMA = json.loads((SOURCE / "tabpc_schema.json").read_text())
OUT = ROOT / "data/model_inputs/default_credit/tabtreeformer"


def main():
    original = pd.read_csv(SOURCE / "train.csv")
    assert list(original.columns) == SCHEMA["column_order"]
    assert "ID" not in original.columns and len(original) == 24300
    assert not original.isna().any().any()
    encoded = original.copy()
    value_map = {}
    for column in SCHEMA["categorical_columns"]:
        values = sorted(original[column].unique().tolist())
        enc = {value: f"{column}={value}" for value in values}
        encoded[column] = original[column].map(enc)
        value_map[column] = {str(value): label for value, label in enc.items()}
    # Verify exact reversibility before writing.
    decoded = encoded.copy()
    for column in SCHEMA["categorical_columns"]:
        reverse = {tag: int(value) for value, tag in value_map[column].items()}
        decoded[column] = encoded[column].map(reverse)
    assert_frame_equal(decoded, original)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "train.csv"
    encoded.to_csv(path, index=False)
    (OUT / "category_map.json").write_text(json.dumps(value_map, indent=2) + "\n")
    print(json.dumps({
        "input_csv": str(path),
        "shape": list(encoded.shape),
        "numeric": SCHEMA["numerical_columns"],
        "categorical": SCHEMA["categorical_columns"],
        "target": SCHEMA["target_column"],
        "target_counts": {str(k): int(v) for k, v in original[SCHEMA["target_column"]].value_counts().sort_index().items()},
        "reversible": True,
        "external_test_read": False,
    }, indent=2))


if __name__ == "__main__":
    main()
