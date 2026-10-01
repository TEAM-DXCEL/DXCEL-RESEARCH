#!/usr/bin/env python3
"""Entry point for the fraud_detection final sampling wrapper.

The compatibility shim normalizes the summary rows emitted by the reusable
generation module without modifying the official TabDiff source.
"""

import generate_tabdiff_fraud_detection as generation


_original_writer = generation.write_key_value_csv


def _writer(path, rows):
    normalized = []
    for row in rows:
        if isinstance(row, tuple):
            normalized.append({"field": row[0], "value": row[1]})
        else:
            normalized.append(row)
    _original_writer(path, normalized)


generation.write_key_value_csv = _writer


if __name__ == "__main__":
    generation.main()
