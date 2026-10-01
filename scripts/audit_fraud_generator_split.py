"""Verify that the three generators use the same fraud rows and schema."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data/processed/fraud_detection/real_train.csv"
TABDIFF = ROOT / "TabDiff/data/fraud_detection"
TABSYN = ROOT / "TabSyn/data/fraud_detection_tabsyn"
OUT = ROOT / "results/preparation/fraud_detection/generator_split_audit.json"
NUM = ["amt", "lat", "long", "city_pop", "merch_lat", "merch_long", "age"]
CAT = ["transaction_hour", "transaction_weekday", "transaction_month", "merchant",
       "category", "gender", "city", "state", "job"]
COLUMNS = NUM + CAT + ["is_fraud"]


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def normalized(path):
    frame = pd.read_csv(path)
    assert frame.columns.tolist() == COLUMNS
    assert not frame.isna().any().any()
    frame[NUM] = frame[NUM].astype(np.float32)
    return frame


def main():
    baseline = normalized(BASE)
    train = normalized(TABDIFF / "train.csv")
    validation = normalized(TABDIFF / "test.csv")
    if (len(baseline), len(train), len(validation)) != (1_167_007, 1_050_306, 116_701):
        raise RuntimeError("Split sizes changed")
    pool = pd.concat([train, validation], ignore_index=True)
    real_hashes = np.sort(pd.util.hash_pandas_object(baseline, index=False).to_numpy())
    split_hashes = np.sort(pd.util.hash_pandas_object(pool, index=False).to_numpy())
    if not np.array_equal(real_hashes, split_hashes):
        raise RuntimeError("TabDiff train + validation rows differ from Real Train")
    split = {
        "real_train_sha256": sha(BASE),
        "tabdiff_input_sha256": sha(TABDIFF / "fraud_detection.csv"),
        "tabdiff_train_sha256": sha(TABDIFF / "train.csv"),
        "tabdiff_validation_sha256": sha(TABDIFF / "test.csv"),
        "tabsyn_train_sha256": sha(TABSYN / "train.csv"),
        "tabsyn_validation_sha256": sha(TABSYN / "test.csv"),
        "real_train_equals_tabdiff_input_bytes": sha(BASE) == sha(TABDIFF / "fraud_detection.csv"),
        "tabdiff_split_multiset_matches_real_train_after_float32": True,
        "tabsyn_train_equals_tabdiff_train_bytes": sha(TABSYN / "train.csv") == sha(TABDIFF / "train.csv"),
        "tabsyn_validation_equals_tabdiff_validation_bytes": sha(TABSYN / "test.csv") == sha(TABDIFF / "test.csv"),
        "rows": {"real_train": len(baseline), "actual_training": len(train), "validation": len(validation)},
        "target_counts": {
            name: {str(k): int(v) for k, v in frame["is_fraud"].value_counts().sort_index().items()}
            for name, frame in (("real_train", baseline), ("actual_training", train), ("validation", validation))
        },
        "categorical_cardinality_actual_training": {name: int(train[name].nunique()) for name in CAT},
        "validation_only_categories": {name: int((~validation[name].isin(train[name].unique())).sum()) for name in CAT},
    }
    if not all((split["real_train_equals_tabdiff_input_bytes"],
                split["tabsyn_train_equals_tabdiff_train_bytes"],
                split["tabsyn_validation_equals_tabdiff_validation_bytes"])):
        raise RuntimeError("Input file byte identity failed")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(split, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(split, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
