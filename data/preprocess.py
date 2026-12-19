#!/usr/bin/env python3
"""
Build data/sst2.json, the visible SST-2 data for this gym.

Contents (GLUE SST-2):
  * "train":      the first 10,000 training rows (the paper keeps only the first 10,000
                  training rows for demonstrations and trains task vectors on the first
                  N rows, N = size of the evaluation split);
  * "validation": the 872 labelled validation sentences (the visible dev split).

The GLUE test split (unlabelled) and the remaining training rows are deliberately not
shipped: the hidden test uses the labelled SST-2 test sentences.
"""
import json
import os

DATA_DIR = os.path.dirname(os.path.abspath(__file__))
N_TRAIN = 10000
GLUE_PARQUET = "https://huggingface.co/datasets/nyu-mll/glue/resolve/main/sst2/{split}-00000-of-00001.parquet"


def _records(split):
    local = os.path.join(DATA_DIR, "downloads", "sst2", f"{split}-00000-of-00001.parquet")
    if not os.path.exists(local):
        import urllib.request
        os.makedirs(os.path.dirname(local), exist_ok=True)
        urllib.request.urlretrieve(GLUE_PARQUET.format(split=split), local)
    import pyarrow.parquet as pq
    d = pq.read_table(local).to_pydict()
    return [dict(zip(d.keys(), vals)) for vals in zip(*d.values())]


def build(source=None):
    """Build from an existing full JSON dump (``source``) or from the GLUE parquet files."""
    if source is not None:
        with open(source) as f:
            full = json.load(f)
        train, validation = full["train"], full["validation"]
    else:
        train, validation = _records("train"), _records("validation")
    data = {"train": [dict(r) for r in train[:N_TRAIN]], "validation": [dict(r) for r in validation]}
    assert len(data["train"]) == N_TRAIN and len(data["validation"]) == 872
    return data


def preprocess_sst2(source=None):
    out_path = os.path.join(DATA_DIR, "sst2.json")
    if os.path.exists(out_path) and source is None:
        print(f"SST-2 JSON already exists at {out_path}")
        return
    data = build(source)
    tmp = out_path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f)
    os.replace(tmp, out_path)
    print(f"SST-2 JSON saved to {out_path} ({len(data['train'])} train, {len(data['validation'])} val)")


if __name__ == "__main__":
    import sys
    preprocess_sst2(sys.argv[1] if len(sys.argv) > 1 else None)
    print("Done")
