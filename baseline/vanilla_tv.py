#!/usr/bin/env python3
"""Vanilla task-vector baseline for the LTV reproduction.

This implements the extraction baseline described in the paper:
theta = h_{N,ICL}^l - h_N^l, averaged over a pool of ICL prompts.
"""
import argparse
import json
import os
import random
import sys

import numpy as np
import torch

sys.path.insert(0, "/home/user")
from data.loaders import format_prompt, load_all_datasets
from method.ltv import (
    LTVModelWithInjection,
    evaluate_zero_shot,
    evaluate_with_ltv,
)
from method.train_ltv import prepare_dataset_splits


def make_labeled_demo(prompt, label):
    return prompt + (str(label) if prompt.endswith((" ", "\n", "\t")) else " " + str(label))


def build_icl_prompts(query_prompts, demo_prompts, demo_labels, shots, rng):
    prompts = []
    demo_indices = list(range(len(demo_prompts)))
    for query in query_prompts:
        chosen = rng.sample(demo_indices, min(shots, len(demo_indices)))
        demos = [make_labeled_demo(demo_prompts[idx], demo_labels[idx]) for idx in chosen]
        prompts.append("\n".join(demos + [query]))
    return prompts


def final_positions(attention_mask):
    return attention_mask.sum(dim=1).to(attention_mask.device) - 1


def selected_positions(attention_mask, position):
    if position == -1:
        return final_positions(attention_mask)
    if position < 0:
        return final_positions(attention_mask) + position + 1
    return torch.full((attention_mask.shape[0],), position, device=attention_mask.device, dtype=torch.long)


def collect_hidden(wrapper, prompts, layer, position, batch_size):
    states = []
    device = wrapper.device
    with torch.no_grad():
        for start in range(0, len(prompts), batch_size):
            batch = prompts[start:start + batch_size]
            input_ids, attention_mask = wrapper.tokenize(batch, max_length=768)
            outputs = wrapper.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
            )
            hidden = outputs.hidden_states[layer + 1]
            rows = torch.arange(hidden.shape[0], device=device)
            positions = selected_positions(attention_mask, position).clamp(0, hidden.shape[1] - 1)
            states.append(hidden[rows, positions, :].float().cpu())
    return torch.cat(states, dim=0)


def extract_vanilla_tv(wrapper, zs_prompts, icl_prompts, layer, position, batch_size):
    zs_hidden = collect_hidden(wrapper, zs_prompts, layer, position, batch_size)
    icl_hidden = collect_hidden(wrapper, icl_prompts, layer, position, batch_size)
    return (icl_hidden - zs_hidden).mean(dim=0).numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="/home/user/data/downloads/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--dataset", default="sst2")
    parser.add_argument("--layer", type=int, default=14)
    parser.add_argument("--position", type=int, default=-1)
    parser.add_argument("--shots", type=int, default=8)
    parser.add_argument("--pool_size", type=int, default=64)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", default="/home/user/checkpoints")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)

    os.makedirs(args.output_dir, exist_ok=True)
    all_data = load_all_datasets()
    train_prompts, train_labels, test_prompts, test_labels = prepare_dataset_splits(
        args.dataset, all_data, args.model
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    wrapper = LTVModelWithInjection(
        model_name=args.model,
        injection_layers=[args.layer],
        injection_positions=[args.position],
        device=device,
    )

    pool_size = min(args.pool_size, len(train_prompts))
    query_prompts = train_prompts[:pool_size]
    icl_prompts = build_icl_prompts(
        query_prompts,
        train_prompts,
        train_labels,
        shots=args.shots,
        rng=rng,
    )

    theta = extract_vanilla_tv(
        wrapper,
        query_prompts,
        icl_prompts,
        layer=args.layer,
        position=args.position,
        batch_size=args.batch_size,
    )

    zero_shot = evaluate_zero_shot(wrapper, test_prompts, test_labels)
    vanilla_tv = evaluate_with_ltv(
        wrapper,
        test_prompts,
        test_labels,
        theta,
        injection_layers=[args.layer],
        injection_positions=[args.position],
    )

    pos_suffix = f"_pos{args.position}" if args.position != -1 else ""
    np.save(os.path.join(args.output_dir, f"vanilla_tv_{args.dataset}_layer{args.layer}{pos_suffix}.pt"), theta)
    output_path = os.path.join(args.output_dir, f"results_vanilla_{args.dataset}{pos_suffix}.json")
    with open(output_path, "w") as f:
        json.dump(
            {
                "model": args.model,
                "dataset": args.dataset,
                "layer": args.layer,
                "injection_position": args.position,
                "shots": args.shots,
                "pool_size": pool_size,
                "extraction_split": "train",
                "results": {
                    str(args.layer): {
                        "zero_shot_accuracy": float(zero_shot),
                        "vanilla_tv_accuracy": float(vanilla_tv),
                        "improvement": float(vanilla_tv - zero_shot),
                        "trainable_param_count": int(wrapper.hidden_dim),
                    }
                },
            },
            f,
            indent=2,
        )
    print(f"Vanilla TV layer {args.layer}: {vanilla_tv:.4f}; zero-shot: {zero_shot:.4f}")
    print(f"Saved {output_path}")


if __name__ == "__main__":
    main()
