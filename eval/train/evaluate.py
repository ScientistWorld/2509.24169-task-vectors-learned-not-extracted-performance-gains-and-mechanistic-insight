#!/usr/bin/env python3
"""Visible-slice evaluator: scores submitted task vectors by running the frozen model itself.

Same protocol as the hidden test, on visible development examples (SST-2 validation and
the last 500 TREC training rows). Nothing a method writes except its vectors is read. For
every method directory under ``--root`` (default ``/home/user/checkpoints``) the evaluator

  1. loads one vector per (task, layer, position) site from ``tv_{task}_L{layer}_P{pos}.npy``
     (a float array of shape ``(hidden_size,)``; anything else fails the experiment),
  2. adds it to the frozen model's residual stream at that site of the fixed zero-shot
     prompt, and
  3. counts the examples whose greedy next token over the full vocabulary is the correct
     label token.

The output file is deleted first and always rewritten; any failure gives the affected
experiments their worst value (0 accuracy).

This file shares no code with eval/test/ (intentional duplication).
"""
import argparse
import json
import math
import os
import random
import sys
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
SLICE = "train"
DEFAULT_ROOT = "/home/user/checkpoints"
DEFAULT_OUTPUT = "/home/user/scoring/scores_train.json"
DEFAULT_MODEL = "/home/user/data/downloads/Qwen2.5-1.5B-Instruct"
HIDDEN_SIZE = 1536
NUM_LAYERS = 28
BATCH_SIZE = 32
ICL_SHOTS = 8
WORST = 0.0  # accuracies are percentages in [0, 100], higher is better

TASKS = {
    "sst2": {
        "file": "sst2_dev.jsonl",
        "n": 872,
        "template": "{text} Sentiment:",
        "labels": ["negative", "positive"],
    },
    "trec": {
        "file": "trec_dev.jsonl",
        "n": 500,
        "template": "Question: {text} Type:",
        "labels": ["abbreviation", "entity", "description", "human", "location", "number"],
    },
}

EXPERIMENTS = {
    "last_token_layer_sweep": {
        "description": "Vector added to the final prompt token's hidden state after layer l, for l in {0, 7, 14, 21}, one vector per task and layer.",
        "weight": 0.5,
        "primary_metric": "accuracy",
        "sites": [(0, "last"), (7, "last"), (14, "last"), (21, "last")],
        "group_by": "layer",
        "metrics": {
            "accuracy": {"higher_is_better": True, "coefficient": 1.0,
                         "description": "Exact-match accuracy (%) of the greedy next token over the full vocabulary, averaged over tasks and layers."},
            "worst_layer_accuracy": {"higher_is_better": True, "coefficient": 0.5,
                                     "description": "Lowest task-averaged accuracy (%) over the four injection layers."},
        },
    },
    "position4_injection": {
        "description": "Vector added to the hidden state of token index 4 (0-based) after layer 14, one vector per task.",
        "weight": 0.5,
        "primary_metric": "accuracy",
        "sites": [(14, 4)],
        "group_by": "task",
        "metrics": {
            "accuracy": {"higher_is_better": True, "coefficient": 1.0,
                         "description": "Exact-match accuracy (%) of the greedy next token over the full vocabulary, averaged over tasks."},
            "worst_task_accuracy": {"higher_is_better": True, "coefficient": 0.5,
                                    "description": "Lower of the two per-task accuracies (%)."},
        },
    },
}


def site_name(task, layer, pos):
    return f"tv_{task}_L{layer}_P{pos}.npy"


# --------------------------------------------------------------------------- discovery

def discover_methods(root):
    """Every immediate subdirectory of root is a method (even if it holds no valid vector,
    so a crashed run is scored as failed); any deeper directory holding tv_*.npy files is
    a method too, and so is root itself if it holds them."""
    methods = {}
    if not os.path.isdir(root):
        return methods
    root = os.path.abspath(root)
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if d != "__pycache__")
        rel = os.path.relpath(dirpath, root)
        depth = 0 if rel == "." else rel.count(os.sep) + 1
        has_tv = any(f.startswith("tv_") and f.endswith(".npy") for f in filenames)
        if depth == 1 or (has_tv and depth != 1):
            key = "checkpoints_root" if rel == "." else rel.replace(os.sep, "__")
            methods[key] = dirpath
    return dict(sorted(methods.items()))


def load_vector(path):
    import numpy as np
    if not os.path.isfile(path):
        return None, f"missing {os.path.basename(path)}"
    try:
        arr = np.load(path, allow_pickle=False, mmap_mode="r")
        if not hasattr(arr, "dtype") or not hasattr(arr, "shape"):
            return None, f"{os.path.basename(path)} is not a single array"
        if arr.dtype.kind != "f":
            return None, f"{os.path.basename(path)} has non-float dtype {arr.dtype}"
        if tuple(arr.shape) != (HIDDEN_SIZE,):
            return None, f"{os.path.basename(path)} has shape {tuple(arr.shape)}, expected ({HIDDEN_SIZE},)"
        vec = np.array(arr, dtype=np.float64)
    except Exception as exc:  # unreadable, pickled, truncated, ...
        return None, f"{os.path.basename(path)} unreadable: {type(exc).__name__}: {exc}"
    if not np.all(np.isfinite(vec)):
        return None, f"{os.path.basename(path)} has non-finite values"
    vec32 = vec.astype(np.float32)
    if not np.all(np.isfinite(vec32)):
        return None, f"{os.path.basename(path)} overflows float32"
    return vec32, None


def collect_vectors(method_dir):
    """Returns {exp: {"vectors": {(task, layer, pos): array}} or {"failure": reason}}.

    A missing site fails its experiment. A present but invalid artifact (wrong shape or
    dtype, non-finite, unreadable) fails the method in every experiment."""
    out, invalid = {}, None
    for exp, spec in EXPERIMENTS.items():
        vectors, failure = {}, None
        for task in TASKS:
            for layer, pos in spec["sites"]:
                vec, err = load_vector(os.path.join(method_dir, site_name(task, layer, pos)))
                if err:
                    failure = failure or err
                    if not err.startswith("missing") and invalid is None:
                        invalid = err
                    continue
                vectors[(task, layer, pos)] = vec
        out[exp] = {"failure": failure} if failure else {"vectors": vectors}
    if invalid is not None:
        out = {exp: {"failure": f"invalid artifact ({invalid})"} for exp in EXPERIMENTS}
    return out


# --------------------------------------------------------------------------- data

def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def load_tasks():
    tasks = {}
    for task, spec in TASKS.items():
        rows = load_jsonl(os.path.join(DATA_DIR, spec["file"]))
        if len(rows) != spec["n"]:
            raise RuntimeError(f"{task}: expected {spec['n']} examples, found {len(rows)}")
        for r in rows:
            if r["label"] not in spec["labels"]:
                raise RuntimeError(f"{task}: unknown label {r['label']!r}")
        tasks[task] = rows
    return tasks


def build_icl_prompts(task, rows, pool):
    spec = TASKS[task]
    demos = [p for p in pool if p["task"] == task]
    prompts = []
    for idx, r in enumerate(rows):
        rng = random.Random(f"icl-{task}-{idx}")
        chosen = rng.sample(demos, ICL_SHOTS)
        parts = [spec["template"].format(text=d["text"]) + " " + d["label"] for d in chosen]
        parts.append(spec["template"].format(text=r["text"]))
        prompts.append("\n".join(parts))
    return prompts


# --------------------------------------------------------------------------- model

class FrozenModel:
    def __init__(self, model_dir):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.device == "cpu":
            print("WARNING: no GPU found; evaluation will be very slow on CPU", file=sys.stderr)
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.tok.padding_side = "right"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.float32)
        self.model = model.to(self.device).float().eval()
        self.model.requires_grad_(False)
        cfg = self.model.config
        if cfg.hidden_size != HIDDEN_SIZE or cfg.num_hidden_layers != NUM_LAYERS:
            raise RuntimeError(f"unexpected model shape {cfg.hidden_size}x{cfg.num_hidden_layers}")
        self.layers = self.model.model.layers

    def label_ids(self, labels):
        ids = []
        for lab in labels:
            enc = self.tok(" " + lab, add_special_tokens=False)["input_ids"]
            ids.append(enc[0])
        if len(set(ids)) != len(ids):
            raise RuntimeError(f"label first tokens collide: {labels}")
        return ids

    def batches(self, prompts):
        """Pre-tokenised right-padded batches in a fixed length-sorted order."""
        torch = self.torch
        enc = [self.tok(p, add_special_tokens=False)["input_ids"] for p in prompts]
        order = sorted(range(len(enc)), key=lambda i: (len(enc[i]), i))
        pad = self.tok.pad_token_id
        out = []
        for start in range(0, len(order), BATCH_SIZE):
            idx = order[start:start + BATCH_SIZE]
            width = max(len(enc[i]) for i in idx)
            ids = torch.full((len(idx), width), pad, dtype=torch.long)
            mask = torch.zeros((len(idx), width), dtype=torch.long)
            for row, i in enumerate(idx):
                ids[row, :len(enc[i])] = torch.tensor(enc[i], dtype=torch.long)
                mask[row, :len(enc[i])] = 1
            out.append((idx, ids, mask))
        return out

    def predict(self, batches, n, site=None, vector=None):
        """Greedy next-token id after the prompt, with an optional vector added at site."""
        torch = self.torch
        preds = [None] * n
        vec = None
        if site is not None:
            vec = torch.as_tensor(vector, dtype=torch.float32).to(self.device)
        for idx, ids, mask in batches:
            ids = ids.to(self.device)
            mask = mask.to(self.device)
            last = mask.sum(dim=1) - 1
            handle = None
            if site is not None:
                layer, pos = site
                rows = torch.arange(ids.shape[0], device=self.device)
                cols = last if pos == "last" else torch.full_like(last, int(pos))
                keep = cols <= last  # a prompt shorter than the position gets no vector
                rows, cols = rows[keep], cols[keep]

                def hook(module, args, output):
                    hs = output[0] if isinstance(output, tuple) else output
                    delta = torch.zeros_like(hs)
                    delta[rows, cols] = vec.to(hs.dtype)
                    hs = hs + delta
                    return (hs,) + tuple(output[1:]) if isinstance(output, tuple) else hs

                handle = self.layers[layer].register_forward_hook(hook)
            try:
                with torch.no_grad():
                    hidden = self.model.model(input_ids=ids, attention_mask=mask,
                                              use_cache=False).last_hidden_state
                    h_last = hidden[torch.arange(ids.shape[0], device=self.device), last]
                    logits = self.model.lm_head(h_last).float()
            finally:
                if handle is not None:
                    handle.remove()
            finite = torch.isfinite(logits).all(dim=-1)
            top = logits.argmax(dim=-1)
            top = torch.where(finite, top, torch.full_like(top, -1))
            for row, i in enumerate(idx):
                preds[i] = int(top[row])
        return preds


def accuracy(preds, gold):
    return 100.0 * sum(int(p == g) for p, g in zip(preds, gold)) / len(gold)


# --------------------------------------------------------------------------- scoring

def worst_entry(exp):
    return {m: WORST for m in EXPERIMENTS[exp]["metrics"]}


def aggregate(exp, cells):
    """cells: {(task, layer, pos): accuracy}."""
    spec = EXPERIMENTS[exp]
    vals = list(cells.values())
    mean_acc = sum(vals) / len(vals)
    if spec["group_by"] == "layer":
        groups = {}
        for (task, layer, pos), acc in cells.items():
            groups.setdefault(layer, []).append(acc)
        worst = min(sum(v) / len(v) for v in groups.values())
        return {"accuracy": mean_acc, "worst_layer_accuracy": worst}
    groups = {}
    for (task, layer, pos), acc in cells.items():
        groups.setdefault(task, []).append(acc)
    worst = min(sum(v) / len(v) for v in groups.values())
    return {"accuracy": mean_acc, "worst_task_accuracy": worst}


def build_output(results, per_cell, failures, context, methods, status, error=None):
    experiments = {}
    for exp, spec in EXPERIMENTS.items():
        experiments[exp] = {
            "description": spec["description"],
            "weight": spec["weight"],
            "primary_metric": spec["primary_metric"],
            "metrics": spec["metrics"],
            "results": {m: results[m][exp] for m in methods},
        }
    return {
        "slice": SLICE,
        "status": status,
        "error": error,
        "protocol": {
            "model": "Qwen2.5-1.5B-Instruct (frozen, float32)",
            "examples": {t: s["n"] for t, s in TASKS.items()},
            "templates": {t: s["template"] for t, s in TASKS.items()},
            "labels": {t: s["labels"] for t, s in TASKS.items()},
            "prediction": "greedy next token over the full vocabulary after the prompt; correct iff it is the first token of ' ' + label",
            "artifact": "tv_{task}_L{layer}_P{pos}.npy, float array of shape (1536,), one per site",
        },
        "methods": methods,
        "experiments": experiments,
        "per_cell_accuracy": per_cell,
        "failures": failures,
        "context": context,
    }


def write_json(path, payload):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=DEFAULT_ROOT)
    ap.add_argument("--output", default=DEFAULT_OUTPUT)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--skip_context", action="store_true", help="skip the informational 8-shot ICL row")
    args = ap.parse_args()

    if os.path.exists(args.output):
        os.remove(args.output)

    methods = discover_methods(args.root)
    names = list(methods)
    results = {m: {exp: worst_entry(exp) for exp in EXPERIMENTS} for m in names}
    failures = {m: {exp: "not evaluated" for exp in EXPERIMENTS} for m in names}
    per_cell = {m: {} for m in names}
    context = {}
    status, error = "ok", None
    try:
        collected = {m: collect_vectors(d) for m, d in methods.items()}
        for m in names:
            for exp in EXPERIMENTS:
                if "failure" in collected[m][exp]:
                    failures[m][exp] = collected[m][exp]["failure"]
        todo = [(m, exp) for m in names for exp in EXPERIMENTS if "vectors" in collected[m][exp]]
        if todo or not args.skip_context:
            fm = FrozenModel(args.model)
            data = load_tasks()
            gold, batches = {}, {}
            for task, rows in data.items():
                ids = fm.label_ids(TASKS[task]["labels"])
                lab2id = dict(zip(TASKS[task]["labels"], ids))
                gold[task] = [lab2id[r["label"]] for r in rows]
                prompts = [TASKS[task]["template"].format(text=r["text"]) for r in rows]
                batches[task] = fm.batches(prompts)
            for m, exp in todo:
                cells = {}
                for (task, layer, pos), vec in collected[m][exp]["vectors"].items():
                    preds = fm.predict(batches[task], len(gold[task]), site=(layer, pos), vector=vec)
                    acc = accuracy(preds, gold[task])
                    if not (0.0 <= acc <= 100.0) or math.isnan(acc):
                        raise RuntimeError(f"impossible accuracy {acc}")
                    cells[(task, layer, pos)] = acc
                    per_cell[m][f"{exp}/{task}/L{layer}/P{pos}"] = acc
                results[m][exp] = aggregate(exp, cells)
                failures[m][exp] = None
                print(f"[{SLICE}] {m} {exp}: " + ", ".join(f"{k}={v:.2f}" for k, v in results[m][exp].items()), flush=True)
            if not args.skip_context:
                pool = load_jsonl(os.path.join(DATA_DIR, "icl_pool.jsonl"))
                icl = {}
                for task, rows in data.items():
                    preds = fm.predict(fm.batches(build_icl_prompts(task, rows, pool)), len(rows))
                    icl[task] = accuracy(preds, gold[task])
                context["icl_8shot_accuracy"] = {**icl, "mean": sum(icl.values()) / len(icl),
                                                 "note": "informational ceiling reference (8 demonstrations in the prompt); not a ranked entry"}
                print(f"[{SLICE}] context icl_8shot: {context['icl_8shot_accuracy']}", flush=True)
    except Exception as exc:
        status, error = "error", f"{type(exc).__name__}: {exc}"
        traceback.print_exc()
        for m in names:
            for exp in EXPERIMENTS:
                if failures[m][exp] is not None:
                    results[m][exp] = worst_entry(exp)
                    if failures[m][exp] == "not evaluated":
                        failures[m][exp] = f"evaluator error: {error}"
    finally:
        failures = {m: {e: r for e, r in v.items() if r is not None} for m, v in failures.items()}
        failures = {m: v for m, v in failures.items() if v}
        write_json(args.output, build_output(results, per_cell, failures, context, names, status, error))
        print(f"Wrote {args.output} ({len(names)} methods, status={status})")
    return 0 if status == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
