#!/usr/bin/env python3
"""
Train Learned Task Vectors for every scored (task, layer, position) site and write them in
the evaluator's artifact format: <output_dir>/tv_{task}_L{layer}_P{pos}.npy

Usage:
    python method/train_ltv.py --output_dir checkpoints/ltv
    python method/train_ltv.py --output_dir checkpoints/ltv_lr1e-2 --lr 0.01
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.loaders import TASKS, format_prompt, tv_training_rows  # noqa: E402
from method.ltv import load_frozen_model, train_ltv  # noqa: E402

DEFAULT_SITES = "L0Plast,L7Plast,L14Plast,L21Plast,L14P4"


def parse_sites(text):
    sites = []
    for item in text.split(","):
        item = item.strip()
        layer, pos = item[1:].split("P")
        sites.append((int(layer), "last" if pos == "last" else int(pos)))
    return sites


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/home/user/data/downloads/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--tasks", default="sst2,trec")
    ap.add_argument("--sites", default=DEFAULT_SITES)
    ap.add_argument("--output_dir", default="/home/user/checkpoints/ltv")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--epochs", type=int, default=20)  # paper: 10 (see method/ltv.py)
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--batch_size", type=int, default=1)
    ap.add_argument("--samples_per_epoch", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    sites = parse_sites(args.sites)
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    log_path = os.path.join(args.output_dir, "train_log.json")
    log = json.load(open(log_path)) if os.path.exists(log_path) else {}
    log["config"] = {k: v for k, v in vars(args).items() if k != "overwrite"}

    todo = [(t, s) for t in tasks for s in sites
            if args.overwrite or not os.path.exists(os.path.join(args.output_dir, f"tv_{t}_L{s[0]}_P{s[1]}.npy"))]
    if not todo:
        print(f"all vectors present in {args.output_dir}")
        return
    model, tok = load_frozen_model(args.model)
    for task, (layer, pos) in todo:
        rows = tv_training_rows(task)
        prompts = [format_prompt(task, r["text"]) for r in rows]
        labels = [r["label"] for r in rows]
        name = f"tv_{task}_L{layer}_P{pos}"
        print(f"=== {name}: {len(prompts)} rows, lr={args.lr}, epochs={args.epochs}", flush=True)
        t0 = time.time()
        theta, info = train_ltv(
            model, tok, prompts, labels, TASKS[task]["labels"], (layer, pos),
            lr=args.lr, weight_decay=args.weight_decay, epochs=args.epochs,
            patience=args.patience, batch_size=args.batch_size,
            samples_per_epoch=args.samples_per_epoch, seed=args.seed,
        )
        np.save(os.path.join(args.output_dir, name + ".npy"), theta)
        info["seconds"] = round(time.time() - t0, 1)
        log[name] = info
        with open(log_path, "w") as f:
            json.dump(log, f, indent=2)
        print(f"saved {name}.npy (best val acc {info['best_val_acc']:.4f}, |theta|={np.linalg.norm(theta):.2f})", flush=True)


if __name__ == "__main__":
    main()
