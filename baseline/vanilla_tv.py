#!/usr/bin/env python3
"""Vanilla TV baseline (Hendel et al., 2023), as defined in the paper (Sec. 3):

    theta_l = h^l_{N,ICL} - h^l_N,

the last-token hidden state after layer l of an 8-shot ICL prompt minus that of the
zero-shot prompt, averaged over a pool of 64 training queries (demonstrations sampled
from the other task-vector training rows). The vector extracted at layer l is used at
every scored site of that layer, including the position-4 site (Table 1, "Diff. Pos.").

Writes <output_dir>/tv_{task}_L{layer}_P{pos}.npy for every scored site.
"""
import argparse
import os
import random
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.loaders import format_prompt, tv_training_rows  # noqa: E402
from method.ltv import decoder_layers, encode, load_frozen_model, model_device, pad_batch  # noqa: E402
from method.train_ltv import DEFAULT_SITES, parse_sites  # noqa: E402


@torch.no_grad()
def last_token_states(model, tok, prompts, layers, batch_size=8):
    """Last-token output of each decoder layer l (the residual stream the LTV is added to)."""
    device = model_device(model)
    enc = encode(tok, prompts)
    out = {l: [] for l in layers}
    captured = {}

    def make_hook(layer):
        def hook(module, args, output):
            captured[layer] = (output[0] if isinstance(output, tuple) else output).detach()
        return hook

    handles = [decoder_layers(model)[l].register_forward_hook(make_hook(l)) for l in layers]
    try:
        for start in range(0, len(enc), batch_size):
            ids, mask = pad_batch(enc[start:start + batch_size], tok.pad_token_id, device)
            last = mask.sum(dim=1) - 1
            model.model(input_ids=ids, attention_mask=mask, use_cache=False)
            rows = torch.arange(ids.shape[0], device=device)
            for l in layers:
                out[l].append(captured[l][rows, last].float().cpu())
    finally:
        for h in handles:
            h.remove()
    return {l: torch.cat(v) for l, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/home/user/data/downloads/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--tasks", default="sst2,trec")
    ap.add_argument("--sites", default=DEFAULT_SITES)
    ap.add_argument("--shots", type=int, default=8)
    ap.add_argument("--pool_size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output_dir", default="/home/user/checkpoints/vanilla_tv")
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    sites = parse_sites(args.sites)
    layers = sorted({l for l, _ in sites})
    model, tok = load_frozen_model(args.model)
    for task in [t.strip() for t in args.tasks.split(",") if t.strip()]:
        rng = random.Random(f"{args.seed}-{task}")
        rows = tv_training_rows(task)
        prompts = [format_prompt(task, r["text"]) for r in rows]
        queries = list(range(min(args.pool_size, len(rows))))
        icl = []
        for q in queries:
            others = [i for i in range(len(rows)) if i != q]
            demos = rng.sample(others, args.shots)
            icl.append("\n".join([prompts[i] + " " + rows[i]["label"] for i in demos] + [prompts[q]]))
        zs_states = last_token_states(model, tok, [prompts[q] for q in queries], layers)
        icl_states = last_token_states(model, tok, icl, layers)
        for layer, pos in sites:
            theta = (icl_states[layer] - zs_states[layer]).mean(dim=0).numpy().astype(np.float32)
            np.save(os.path.join(args.output_dir, f"tv_{task}_L{layer}_P{pos}.npy"), theta)
            print(f"{task} L{layer} P{pos}: |theta|={np.linalg.norm(theta):.2f}", flush=True)


if __name__ == "__main__":
    main()
