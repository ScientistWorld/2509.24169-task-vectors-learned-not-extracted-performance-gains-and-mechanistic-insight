#!/usr/bin/env python3
"""
Preprocess datasets to JSON so they can be loaded without the `datasets` library.
This avoids the pandas+numpy dependency chain that has namespace conflicts.
"""
import json
import os
import sys

sys.path = [p for p in sys.path if '/pypackages/' not in p]
sys.path.insert(0, '/home/user/pytorch_installed2')

import pyarrow.parquet as pq

DATA_DIR = "/home/user/data"

def preprocess_sst2():
    """Convert SST-2 parquet to JSON."""
    out_path = os.path.join(DATA_DIR, "sst2.json")
    if os.path.exists(out_path):
        print(f"SST-2 JSON already exists at {out_path}")
        return

    train_tbl = pq.read_table(os.path.join(DATA_DIR, "sst2", "data", "train-00000-of-00001.parquet"))
    val_tbl = pq.read_table(os.path.join(DATA_DIR, "sst2", "data", "validation-00000-of-00001.parquet"))
    test_tbl = pq.read_table(os.path.join(DATA_DIR, "sst2", "data", "test-00000-of-00001.parquet"))

    def tbl_to_records(tbl):
        d = tbl.to_pydict()
        return [dict(zip(d.keys(), vals)) for vals in zip(*d.values())]

    data = {
        "train": tbl_to_records(train_tbl),
        "validation": tbl_to_records(val_tbl),
        "test": tbl_to_records(test_tbl),
    }

    with open(out_path, 'w') as f:
        json.dump(data, f)
    print(f"SST-2 JSON saved to {out_path} ({len(data['train'])} train, {len(data['validation'])} val, {len(data['test'])} test)")


if __name__ == "__main__":
    preprocess_sst2()
    print("Done")
