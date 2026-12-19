#!/usr/bin/env python3
"""Build the visible development data for eval/train/evaluate.py (outputs committed).

Visible dev examples (all of them are also in data/):
  * sst2: the 872 SST-2 validation sentences (data/sst2.json "validation").
  * trec: the last 500 rows of TREC train_5500.label (rows 4952-5451), which the
    reference method never trains on (it uses the first 500 rows).

The ICL context pool uses visible training rows outside the TV-training prefix.

Usage: python3 eval/train/build_data.py
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(HERE, "data")
TREC_LABELS = {"ABBR": "abbreviation", "ENTY": "entity", "DESC": "description",
               "HUM": "human", "LOC": "location", "NUM": "number"}


def parse_trec(path):
    rows = []
    with open(path, "rb") as f:
        for raw in f:
            line = raw.replace(b"\xf0", b" ").strip().decode("utf-8")
            if not line:
                continue
            fine, _, text = line.partition(" ")
            rows.append({"text": text.strip(), "label": TREC_LABELS[fine.split(":", 1)[0]]})
    return rows


def write_jsonl(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {path} ({len(rows)} rows)")


def main():
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(ROOT, "data", "sst2.json")) as f:
        sst2 = json.load(f)
    norm = lambda s: " ".join(s.strip().split())
    lab = lambda y: "positive" if int(y) == 1 else "negative"
    dev = [{"text": norm(r["sentence"]), "label": lab(r["label"])} for r in sst2["validation"]]
    trec_train = parse_trec(os.path.join(ROOT, "data", "downloads", "trec", "train_5500.label"))
    assert len(dev) == 872 and len(trec_train) == 5452, (len(dev), len(trec_train))
    write_jsonl(os.path.join(OUT, "sst2_dev.jsonl"), dev)
    write_jsonl(os.path.join(OUT, "trec_dev.jsonl"), trec_train[-500:])
    pool = [{"task": "sst2", "text": norm(r["sentence"]), "label": lab(r["label"])}
            for r in sst2["train"][1000:2000]]
    pool += [{"task": "trec", **r} for r in trec_train[1000:2000]]
    write_jsonl(os.path.join(OUT, "icl_pool.jsonl"), pool)


if __name__ == "__main__":
    main()
