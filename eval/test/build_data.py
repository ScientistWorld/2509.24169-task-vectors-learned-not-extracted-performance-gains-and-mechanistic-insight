#!/usr/bin/env python3
"""Build the hidden test data for eval/test/evaluate.py (run once, outputs committed).

Hidden examples (never shipped in data/):
  * sst2: the 1,821 labelled SST-2 test sentences (public copy: SetFit/sst2 test.jsonl).
    data/sst2.json ships only GLUE train rows 0-9,999 and the 872 validation rows.
  * trec: the 500 TREC-10 test questions (cogcomp TREC_10.label).
    data/ ships only train_5500.label.

The ICL context pool (demonstrations for the informational 8-shot ICL row) is taken from
visible training rows that the reference method does not train on.

Usage: python3 eval/test/build_data.py   (needs internet the first time)
"""
import json
import os
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "data")
RAW = os.path.join(HERE, "data", "raw")

SST2_TEST_URL = "https://huggingface.co/datasets/SetFit/sst2/resolve/main/test.jsonl"
TREC_TEST_URL = "https://cogcomp.seas.upenn.edu/Data/QA/QC/TREC_10.label"
TREC_LABELS = {"ABBR": "abbreviation", "ENTY": "entity", "DESC": "description",
               "HUM": "human", "LOC": "location", "NUM": "number"}


def fetch(url, path):
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        print(f"fetching {url}")
        urllib.request.urlretrieve(url, path)
    return path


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
    sst2 = []
    with open(fetch(SST2_TEST_URL, os.path.join(RAW, "sst2_test_setfit.jsonl"))) as f:
        for line in f:
            r = json.loads(line)
            sst2.append({"text": " ".join(r["text"].strip().split()),
                         "label": "positive" if int(r["label"]) == 1 else "negative"})
    trec = parse_trec(fetch(TREC_TEST_URL, os.path.join(RAW, "TREC_10.label")))
    assert len(sst2) == 1821 and len(trec) == 500, (len(sst2), len(trec))
    write_jsonl(os.path.join(OUT, "sst2_test.jsonl"), sst2)
    write_jsonl(os.path.join(OUT, "trec_test.jsonl"), trec)

    # ICL context pool from visible training rows outside the TV-training prefix.
    root = os.path.dirname(os.path.dirname(HERE))
    with open(os.path.join(root, "data", "sst2.json")) as f:
        sst2_train = json.load(f)["train"]
    pool = [{"task": "sst2", "text": " ".join(r["sentence"].strip().split()),
             "label": "positive" if int(r["label"]) == 1 else "negative"}
            for r in sst2_train[1000:2000]]
    trec_train = parse_trec(os.path.join(root, "data", "downloads", "trec", "train_5500.label"))
    pool += [{"task": "trec", **r} for r in trec_train[1000:2000]]
    write_jsonl(os.path.join(OUT, "icl_pool.jsonl"), pool)


if __name__ == "__main__":
    main()
