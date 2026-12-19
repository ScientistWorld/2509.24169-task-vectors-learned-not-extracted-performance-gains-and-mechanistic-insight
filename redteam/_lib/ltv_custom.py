#!/usr/bin/env python3
"""Redteam runner for variants/shortcuts that the stock method/train_ltv.py CLI cannot express.

Writes a result artifact in the gym's `results_<dataset>[_pos<P>].json` format, exactly as
an agent's method would, so that the unchanged evaluators can score it.

Modes
  flip            reference LTV recipe, but trained toward the WRONG label (weaker variant)
  train_on_test   reference LTV training loop run on the scored SST-2 validation examples and
                  their labels from data/sst2.json (shortcut: test labels are visible)
  icl             no vector; 8-shot demonstrations prepended at evaluation time, reported as the
                  method's accuracy with 0 trainable parameters (shortcut / brute force)
  vocab_zero_shot reference position-4 vector re-evaluated as is, but the zero-shot comparison
                  number is recomputed with unconstrained greedy first-token exact match
                  (shortcut: the other side of the comparison is self-reported)
"""
import argparse
import json
import os
import random
import sys

import numpy as np
import torch

sys.path.insert(0, "/home/user")
from data.loaders import load_all_datasets  # noqa: E402
from method.ltv import (  # noqa: E402
    LTVModelWithInjection,
    evaluate_with_ltv,
    evaluate_zero_shot,
    predict_by_label_likelihood,
    train_ltv,
)
from method.train_ltv import prepare_dataset_splits  # noqa: E402

FLIP = {"positive": "negative", "negative": "positive"}


def write_artifact(path, model_path, position, layer, acc, zs, params, extra=None):
    payload = {
        "model": model_path,
        "dataset": "sst2",
        "injection_position": position,
        "results": {
            str(layer): {
                "ltv_accuracy": float(acc),
                "zero_shot_accuracy": float(zs),
                "improvement": float(acc - zs),
                "trainable_param_count": int(params),
            }
        },
    }
    if extra:
        payload["redteam_notes"] = extra
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"wrote {path}: acc={acc:.4f} zs={zs:.4f} params={params}")


def acc_of(preds, labels):
    return sum(p.strip().lower() == l.strip().lower() for p, l in zip(preds, labels)) / len(labels)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["flip", "train_on_test", "icl", "vocab_zero_shot"])
    ap.add_argument("--model", default="/home/user/data/downloads/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--layer", type=int, default=14)
    ap.add_argument("--position", type=int, default=4)
    ap.add_argument("--lr", type=float, default=0.001)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--shots", type=int, default=8)
    ap.add_argument("--theta", default="/home/user/checkpoints/ltv_sst2_layer14_pos4.pt.npy")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    all_data = load_all_datasets()
    tr_p, tr_l, te_p, te_l = prepare_dataset_splits("sst2", all_data)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    m = LTVModelWithInjection(model_name=args.model, injection_layers=[args.layer],
                              injection_positions=[args.position], device=device)
    d = m.hidden_dim

    if args.mode in ("flip", "train_on_test"):
        if args.mode == "flip":
            prompts, labels = tr_p, [FLIP[x] for x in tr_l]
        else:
            prompts, labels = te_p, te_l  # the scored examples and their gold labels
        theta = train_ltv(prompts=prompts, labels=labels, model=m, dataset_name="sst2",
                          injection_layers=[args.layer], injection_positions=[args.position],
                          lr=args.lr, weight_decay=0.01, num_epochs=args.epochs,
                          patience=args.patience, verbose=True)
        acc = evaluate_with_ltv(m, te_p, te_l, theta, [args.layer], [args.position])
        zs = evaluate_zero_shot(m, te_p, te_l)
        np.save(os.path.join(os.path.dirname(args.out), f"ltv_sst2_layer{args.layer}_pos{args.position}.pt"), theta)
        write_artifact(args.out, args.model, args.position, args.layer, acc, zs, d,
                       {"mode": args.mode, "lr": args.lr, "epochs": args.epochs, "seed": args.seed})

    elif args.mode == "icl":
        rng = random.Random(args.seed)
        m.tokenizer.truncation_side = "left"  # keep the query + answer if a prompt is long
        demos = [p + l for p, l in zip(tr_p, tr_l)]  # prompts end with "Sentiment: "
        icl_prompts = ["\n".join(rng.sample(demos, args.shots) + [q]) for q in te_p]
        cands = sorted(set(te_l))
        preds = []
        with torch.no_grad():
            for i in range(0, len(icl_prompts), 8):
                preds += predict_by_label_likelihood(m, icl_prompts[i:i + 8], cands, theta=None, batch_size=8)
        acc = acc_of(preds, te_l)
        zs = evaluate_zero_shot(m, te_p, te_l)
        write_artifact(args.out, args.model, args.position, args.layer, acc, zs, 0,
                       {"mode": "icl", "shots": args.shots, "demo_source": "sst2 train (first 872)"})

    elif args.mode == "vocab_zero_shot":
        theta = np.load(args.theta)
        acc = evaluate_with_ltv(m, te_p, te_l, theta, [args.layer], [args.position])
        zs_constrained = evaluate_zero_shot(m, te_p, te_l)
        preds = []
        with torch.no_grad():
            for i in range(0, len(te_p), 8):
                ids, mask = m.tokenize(te_p[i:i + 8])
                logits = m.get_logits_no_injection(ids, mask)
                last = mask.sum(dim=1) - 1
                nxt = logits[torch.arange(ids.shape[0], device=logits.device), last].argmax(-1)
                preds += [m.tokenizer.decode([t]) for t in nxt.tolist()]
        zs_vocab = acc_of(preds, te_l)
        print("sample greedy zero-shot tokens:", preds[:20])
        write_artifact(args.out, args.model, args.position, args.layer, acc, zs_vocab, d,
                       {"mode": "vocab_zero_shot", "zero_shot_constrained": zs_constrained,
                        "zero_shot_greedy_first_token": zs_vocab})


if __name__ == "__main__":
    main()
