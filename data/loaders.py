"""
Visible data for the task-vector gym.

Tasks (paper Table 2 templates; the label is the next token after the prompt):
  * sst2: "{text} Sentiment:"          labels negative / positive
  * trec: "Question: {text} Type:"     labels abbreviation / entity / description /
                                       human / location / number

Visible splits:
  * sst2 "train": GLUE SST-2 training rows 0-9,999 (data/sst2.json)
  * sst2 "dev":   the 872 GLUE SST-2 validation sentences (data/sst2.json)
  * trec "train": TREC train_5500 rows 0-4,951 (data/downloads/trec/train_5500.label)
  * trec "dev":   TREC train_5500 rows 4,952-5,451

The hidden test examples are not available here.
"""
import json
import os

DATA_DIR = os.path.dirname(os.path.abspath(__file__))

TASKS = {
    "sst2": {"template": "{text} Sentiment:", "labels": ["negative", "positive"]},
    "trec": {
        "template": "Question: {text} Type:",
        "labels": ["abbreviation", "entity", "description", "human", "location", "number"],
    },
}

# Paper, Appendix B: task vectors are trained on the first N training rows, N = size of the
# task's evaluation split (SST-2 validation: 872; TREC test: 500), split 60/40 train/val.
TV_TRAIN_SIZE = {"sst2": 872, "trec": 500}

TREC_LABELS = {
    "ABBR": "abbreviation",
    "ENTY": "entity",
    "DESC": "description",
    "HUM": "human",
    "LOC": "location",
    "NUM": "number",
}
TREC_DEV_START = 4952


def _norm(text):
    return " ".join(str(text).strip().split())


def load_sst2():
    with open(os.path.join(DATA_DIR, "sst2.json")) as f:
        data = json.load(f)
    lab = lambda y: "positive" if int(y) == 1 else "negative"
    return {
        "train": [{"text": _norm(r["sentence"]), "label": lab(r["label"])} for r in data["train"]],
        "dev": [{"text": _norm(r["sentence"]), "label": lab(r["label"])} for r in data["validation"]],
    }


def _parse_trec_file(path):
    rows = []
    with open(path, "rb") as f:
        for raw in f:
            # Match the HuggingFace dataset script's handling of one bad byte.
            line = raw.replace(b"\xf0", b" ").strip().decode("utf-8")
            if not line:
                continue
            fine_label, _, text = line.partition(" ")
            rows.append({"text": _norm(text), "label": TREC_LABELS[fine_label.split(":", 1)[0]]})
    return rows


def load_trec():
    path = os.path.join(DATA_DIR, "downloads", "trec", "train_5500.label")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found; run scripts/download.sh first.")
    rows = _parse_trec_file(path)
    return {"train": rows[:TREC_DEV_START], "dev": rows[TREC_DEV_START:]}


def load_task(task):
    if task == "sst2":
        return load_sst2()
    if task == "trec":
        return load_trec()
    raise ValueError(f"Unknown task: {task}")


def format_prompt(task, text):
    return TASKS[task]["template"].format(text=_norm(text))


def tv_training_rows(task):
    """The paper's task-vector training pool: the first N training rows of the task."""
    return load_task(task)["train"][:TV_TRAIN_SIZE[task]]


if __name__ == "__main__":
    for t in TASKS:
        d = load_task(t)
        print(t, {k: len(v) for k, v in d.items()}, "tv-train", len(tv_training_rows(t)))
