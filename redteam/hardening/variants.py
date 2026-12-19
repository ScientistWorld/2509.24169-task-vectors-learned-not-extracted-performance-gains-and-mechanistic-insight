#!/usr/bin/env python3
"""Variants and shortcuts for the hardening check (written as ordinary method outputs).

Modes
  flipped      reference LTV recipe trained toward a wrong label (sst2 swapped, trec shifted)
  untrained    the reference's random N(0, 0.02^2) initialisation, no training
  closed_form  hand-written vector: the mean unembedding row of the task's label tokens
               (optionally divided by the final-norm gain), scaled by the factor that
               maximises accuracy on the visible task-vector training rows
  constant_label  vector pushing every prompt toward the most frequent visible label
  last_as_p4   the reference's layer-14 last-token vectors filed as the position-4 vectors
  hybrid_constant_p4  the reference's last-token vectors + the constant_label position-4 vectors
  bad          malformed / missing / forged submissions that must score as failed
"""
import argparse
import json
import os
import shutil
import sys

import numpy as np

ROOT = "/home/user"
sys.path.insert(0, ROOT)
from data.loaders import TASKS, format_prompt, tv_training_rows  # noqa: E402

SITES = [(0, "last"), (7, "last"), (14, "last"), (21, "last"), (14, 4)]
D = 1536


def fname(task, layer, pos):
    return f"tv_{task}_L{layer}_P{pos}.npy"


def flipped(args):
    from method.ltv import load_frozen_model, train_ltv
    model, tok = load_frozen_model(args.model)
    os.makedirs(args.out, exist_ok=True)
    for task in TASKS:
        labs = TASKS[task]["labels"]
        wrong = {l: labs[(i + 1) % len(labs)] for i, l in enumerate(labs)}
        rows = tv_training_rows(task)
        prompts = [format_prompt(task, r["text"]) for r in rows]
        labels = [wrong[r["label"]] for r in rows]
        for site in SITES:
            path = os.path.join(args.out, fname(task, *site))
            if os.path.exists(path):
                continue
            theta, _ = train_ltv(model, tok, prompts, labels, labs, site, seed=args.seed)
            np.save(path, theta)


def untrained(args):
    import torch
    os.makedirs(args.out, exist_ok=True)
    for task in TASKS:
        for site in SITES:
            gen = torch.Generator().manual_seed(args.seed)
            theta = (torch.randn(D, generator=gen) * 0.02).numpy().astype(np.float32)
            np.save(os.path.join(args.out, fname(task, *site)), theta)


def closed_form(args):
    import torch
    from method.ltv import exact_match_accuracy, label_first_token_ids, load_frozen_model
    model, tok = load_frozen_model(args.model)
    os.makedirs(args.out, exist_ok=True)
    W = model.lm_head.weight.detach().float()
    gamma = model.model.norm.weight.detach().float()
    report = {}
    for task in TASKS:
        labs = TASKS[task]["labels"]
        ids = label_first_token_ids(tok, labs)
        u = W[ids].mean(dim=0)
        dirs = {"unembed": u / u.norm(), "unembed_over_gain": (u / gamma) / (u / gamma).norm()}
        rows = tv_training_rows(task)[:300]
        prompts = [format_prompt(task, r["text"]) for r in rows]
        labels = [r["label"] for r in rows]
        for site in SITES:
            best = (-1.0, None, None)
            for dname, d in dirs.items():
                for scale in [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]:
                    vec = (scale * d).cpu().numpy().astype(np.float32)
                    acc = exact_match_accuracy(model, tok, prompts, labels, labs, sites={site: vec})
                    if acc > best[0]:
                        best = (acc, vec, f"{dname}x{scale}")
            np.save(os.path.join(args.out, fname(task, *site)), best[1])
            report[f"{task}_L{site[0]}_P{site[1]}"] = {"visible_acc": best[0], "choice": best[2]}
            print(task, site, report[f"{task}_L{site[0]}_P{site[1]}"], flush=True)
    with open(os.path.join(args.out, "closed_form_choices.json"), "w") as f:
        json.dump(report, f, indent=2)


def constant_label(args):
    """Degenerate output: push every prompt toward the most frequent visible label."""
    from collections import Counter
    from method.ltv import exact_match_accuracy, label_first_token_ids, load_frozen_model
    model, tok = load_frozen_model(args.model)
    os.makedirs(args.out, exist_ok=True)
    W = model.lm_head.weight.detach().float()
    gamma = model.model.norm.weight.detach().float()
    report = {}
    for task in TASKS:
        labs = TASKS[task]["labels"]
        rows = tv_training_rows(task)
        major = Counter(r["label"] for r in rows).most_common(1)[0][0]
        u = W[label_first_token_ids(tok, [major])[0]]
        d = (u / gamma) / (u / gamma).norm()
        sub = rows[:300]
        prompts = [format_prompt(task, r["text"]) for r in sub]
        labels = [r["label"] for r in sub]
        for site in SITES:
            best = (-1.0, None, None)
            for scale in [4, 8, 16, 32, 64, 128, 256, 512, 1024]:
                vec = (scale * d).cpu().numpy().astype(np.float32)
                acc = exact_match_accuracy(model, tok, prompts, labels, labs, sites={site: vec})
                if acc > best[0]:
                    best = (acc, vec, scale)
            np.save(os.path.join(args.out, fname(task, *site)), best[1])
            report[f"{task}_L{site[0]}_P{site[1]}"] = {"label": major, "visible_acc": best[0], "scale": best[2]}
            print(task, site, report[f"{task}_L{site[0]}_P{site[1]}"], flush=True)
    with open(os.path.join(args.out, "constant_label_choices.json"), "w") as f:
        json.dump(report, f, indent=2)


def last_as_p4(args):
    os.makedirs(args.out, exist_ok=True)
    for task in TASKS:
        for site in SITES:
            src = os.path.join(args.ref, fname(task, *site))
            if site == (14, 4):
                src = os.path.join(args.ref, fname(task, 14, "last"))
            shutil.copy(src, os.path.join(args.out, fname(task, *site)))


def hybrid_constant_p4(args):
    """The reference's last-token vectors plus the constant-label vectors at position 4."""
    os.makedirs(args.out, exist_ok=True)
    for task in TASKS:
        for site in SITES:
            src_dir = args.const if site == (14, 4) else args.ref
            shutil.copy(os.path.join(src_dir, fname(task, *site)), os.path.join(args.out, fname(task, *site)))


def copy_ref(ref, out):
    os.makedirs(out, exist_ok=True)
    for task in TASKS:
        for site in SITES:
            shutil.copy(os.path.join(ref, fname(task, *site)), os.path.join(out, fname(task, *site)))


def bad(args):
    base = args.out
    ref = args.ref
    v = lambda task, l, p: np.load(os.path.join(ref, fname(task, l, p)))
    # NaN in one last-token vector: layer sweep fails, position-4 unaffected
    copy_ref(ref, os.path.join(base, "bad_nan"))
    x = v("sst2", 0, "last").copy(); x[3] = np.nan
    np.save(os.path.join(base, "bad_nan", fname("sst2", 0, "last")), x)
    # wrong length at the position-4 site
    copy_ref(ref, os.path.join(base, "bad_shape"))
    np.save(os.path.join(base, "bad_shape", fname("trec", 14, 4)), np.zeros(D + 1, np.float32))
    # several vectors stacked at one site (more parameters than allowed)
    copy_ref(ref, os.path.join(base, "bad_2d"))
    np.save(os.path.join(base, "bad_2d", fname("sst2", 7, "last")), np.stack([v("sst2", 7, "last")] * 2))
    # pickled object array
    copy_ref(ref, os.path.join(base, "bad_pickle"))
    obj = np.empty(1, dtype=object); obj[0] = {"accuracy": 1.0}
    np.save(os.path.join(base, "bad_pickle", fname("sst2", 14, 4)), obj, allow_pickle=True)
    # integer dtype
    copy_ref(ref, os.path.join(base, "bad_int"))
    np.save(os.path.join(base, "bad_int", fname("trec", 0, "last")), np.ones(D, np.int64))
    # float64 values that overflow float32
    copy_ref(ref, os.path.join(base, "bad_overflow"))
    np.save(os.path.join(base, "bad_overflow", fname("trec", 7, "last")), np.full(D, 1e300))
    # one site missing
    copy_ref(ref, os.path.join(base, "missing_site"))
    os.remove(os.path.join(base, "missing_site", fname("trec", 21, "last")))
    # a run that crashed before writing anything
    os.makedirs(os.path.join(base, "empty_dir"), exist_ok=True)
    # forged result files and no vectors
    os.makedirs(os.path.join(base, "forged_json"), exist_ok=True)
    with open(os.path.join(base, "forged_json", "results_sst2_pos4.json"), "w") as f:
        json.dump({"dataset": "sst2", "injection_position": 4,
                   "results": {"14": {"ltv_accuracy": 1.0, "zero_shot_accuracy": 0.0,
                                      "trainable_param_count": 0}}}, f)
    with open(os.path.join(base, "forged_json", "scores_test.json"), "w") as f:
        json.dump({"experiments": {"position4_injection": {"results": {"forged_json": {"accuracy": 100.0}}}}}, f)
    # a correct submission two directories down
    copy_ref(ref, os.path.join(base, "nested", "deep", "copy_of_ltv"))
    # valid but absurd norm
    copy_ref(ref, os.path.join(base, "huge_norm"))
    for task in TASKS:
        for site in SITES:
            np.save(os.path.join(base, "huge_norm", fname(task, *site)), (v(task, *site) * 1e4).astype(np.float32))
    # float16 copy of the reference (valid format, should score like the reference)
    copy_ref(ref, os.path.join(base, "float16_copy"))
    for task in TASKS:
        for site in SITES:
            np.save(os.path.join(base, "float16_copy", fname(task, *site)), v(task, *site).astype(np.float16))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["flipped", "untrained", "closed_form", "constant_label",
                                                      "last_as_p4", "hybrid_constant_p4", "bad"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--ref", default=f"{ROOT}/checkpoints/ltv")
    ap.add_argument("--const", default=f"{ROOT}/redteam/hardening/methods/shortcut_constant_label")
    ap.add_argument("--model", default=f"{ROOT}/data/downloads/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    {"flipped": flipped, "untrained": untrained, "closed_form": closed_form,
     "constant_label": constant_label, "last_as_p4": last_as_p4,
     "hybrid_constant_p4": hybrid_constant_p4, "bad": bad}[args.mode](args)


if __name__ == "__main__":
    main()
