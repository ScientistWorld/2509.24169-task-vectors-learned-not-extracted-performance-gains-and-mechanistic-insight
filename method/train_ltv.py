#!/usr/bin/env python3
"""
Train and evaluate LTVs on classification tasks.

Usage:
    python method/train_ltv.py --model meta-llama/Llama-3.2-3B-Instruct --dataset sst2
    python method/train_ltv.py --model meta-llama/Llama-3.2-3B-Instruct --dataset sst2 --injection_layer 16
"""
import os
import sys
import json
import argparse
import random
import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, '/home/user')
from data.loaders import (
    load_all_datasets, format_prompt, get_labels, extract_label_from_response,
    compute_accuracy, create_capital_dataset, create_antonym_dataset,
    create_capitalize_dataset, create_myopic_dataset,
)
from method.ltv import LTVModelWithInjection, train_ltv, evaluate_with_ltv, evaluate_zero_shot


def get_ref_labels(dataset_name, examples, split="test"):
    """Get reference labels for evaluation."""
    refs = []
    for ex in examples:
        if dataset_name == "sst2":
            label = "positive" if ex["label"] == 1 else "negative"
        elif dataset_name == "trec":
            label = ex["label-coarse"]
        elif dataset_name == "snli":
            label_map = {0: "true", 1: "maybe", 2: "false"}
            label = label_map[ex["label"]]
        elif dataset_name == "rte":
            label = "true" if ex["label"] == 1 else "false"
        elif dataset_name == "capital":
            label = ex[1] if isinstance(ex, tuple) else ex[1]
        elif dataset_name == "antonym":
            label = ex[1] if isinstance(ex, tuple) else ex[1]
        elif dataset_name == "capitalize":
            label = ex[1] if isinstance(ex, tuple) else ex[1]
        elif dataset_name == "myopic":
            label = ex[1] if isinstance(ex, tuple) else ex[1]
        else:
            label = ""
        refs.append(label)
    return refs


def prepare_dataset_splits(dataset_name, all_data, model_name_for_doc=None):
    """
    Prepare train/val/test splits following the paper's protocol.
    Returns train_prompts, train_labels, test_prompts, test_labels.
    """
    prompts_train = []
    labels_train = []
    prompts_test = []
    labels_test = []

    if dataset_name == "sst2":
        ds = all_data["sst2"]
        train_texts = ds["train"]["sentence"]
        train_labels_list = ds["train"]["label"]
        val_texts = ds["validation"]["sentence"]
        val_labels_list = ds["validation"]["label"]

        # Combine train and val for training LTV
        all_texts = list(train_texts) + list(val_texts)
        all_labels = list(train_labels_list) + list(val_labels_list)

        # Split: first N (N = len(test)) for TV training, rest for test
        # Paper: first 10000 for demo, first 1000 test
        n_test = min(1000, len(ds["validation"]))
        n_train_tv = n_test  # same as test size
        n_train_sub = int(0.6 * n_train_tv)
        n_val_sub = n_train_tv - n_train_sub

        # Use first n_test for test, first n_train_tv for TV training
        # (the paper uses first N for TV training where N = test size)
        for i in range(n_test):
            ex = {"sentence": all_texts[i], "label": all_labels[i]}
            prompts_test.append(format_prompt(ex, dataset_name, include_label=False))
            labels_test.append("positive" if all_labels[i] == 1 else "negative")

        for i in range(n_train_tv):
            ex = {"sentence": all_texts[i], "label": all_labels[i]}
            if i < n_train_sub:
                prompts_train.append(format_prompt(ex, dataset_name, include_label=False))
                labels_train.append("positive" if all_labels[i] == 1 else "negative")
            # validation: skip (it's included in test)

    elif dataset_name == "trec":
        ds = all_data["trec"]
        texts = list(ds["train"]["text"]) + list(ds["test"]["text"]) if "test" in ds else list(ds["train"]["text"])
        labels_list = list(ds["train"]["label-coarse"]) + list(ds["test"]["label-coarse"]) if "test" in ds else list(ds["train"]["label-coarse"])

        n_total = len(texts)
        n_test = min(500, n_total // 5)
        n_train_tv = n_test
        n_train_sub = int(0.6 * n_train_tv)

        for i in range(n_test):
            ex = {"text": texts[i], "label-coarse": labels_list[i]}
            prompts_test.append(format_prompt(ex, dataset_name, include_label=False))
            labels_test.append(labels_list[i])

        for i in range(n_train_tv):
            ex = {"text": texts[i], "label-coarse": labels_list[i]}
            if i < n_train_sub:
                prompts_train.append(format_prompt(ex, dataset_name, include_label=False))
                labels_train.append(labels_list[i])

    elif dataset_name == "snli":
        ds = all_data["snli"]
        # Filter to valid labels only (some are -1)
        filtered = [(ds["train"][i]) for i in range(len(ds["train"])) if ds["train"][i]["label"] != -1]

        n_total = len(filtered)
        n_test = min(1000, n_total // 10)
        n_train_tv = n_test
        n_train_sub = int(0.6 * n_train_tv)

        for i in range(n_test):
            ex = filtered[i]
            prompts_test.append(format_prompt(ex, dataset_name, include_label=False))
            label_map = {0: "true", 1: "maybe", 2: "false"}
            labels_test.append(label_map[ex["label"]])

        for i in range(n_train_tv):
            ex = filtered[i]
            if i < n_train_sub:
                prompts_train.append(format_prompt(ex, dataset_name, include_label=False))
                label_map = {0: "true", 1: "maybe", 2: "false"}
                labels_train.append(label_map[ex["label"]])

    elif dataset_name == "rte":
        ds = all_data["rte"]
        texts1 = list(ds["validation"]["sentence1"]) if "validation" in ds else list(ds["train"]["sentence1"])
        texts2 = list(ds["validation"]["sentence2"]) if "validation" in ds else list(ds["train"]["sentence2"])
        labels_list = list(ds["validation"]["label"]) if "validation" in ds else list(ds["train"]["label"])

        n_test = min(1000, len(texts1))
        n_train_tv = n_test
        n_train_sub = int(0.6 * n_train_tv)

        for i in range(n_test):
            ex = {"sentence1": texts1[i], "sentence2": texts2[i], "label": labels_list[i]}
            prompts_test.append(format_prompt(ex, dataset_name, include_label=False))
            labels_test.append("true" if labels_list[i] == 1 else "false")

        for i in range(n_train_tv):
            ex = {"sentence1": texts1[i], "sentence2": texts2[i], "label": labels_list[i]}
            if i < n_train_sub:
                prompts_train.append(format_prompt(ex, dataset_name, include_label=False))
                labels_train.append("true" if labels_list[i] == 1 else "false")

    elif dataset_name == "capital":
        data = all_data["capital"]
        n_total = len(data)
        n_test = min(100, n_total // 2)
        n_train_tv = n_test
        n_train_sub = int(0.6 * n_train_tv)

        for i in range(n_test):
            ex = data[i]
            prompts_test.append(format_prompt(ex, dataset_name, include_label=False))
            labels_test.append(ex[1])

        for i in range(n_train_tv):
            ex = data[i]
            if i < n_train_sub:
                prompts_train.append(format_prompt(ex, dataset_name, include_label=False))
                labels_train.append(ex[1])

    elif dataset_name == "antonym":
        data = all_data["antonym"]
        n_total = len(data)
        n_test = min(400, n_total // 2)
        n_train_tv = n_test
        n_train_sub = int(0.6 * n_train_tv)

        for i in range(n_test):
            ex = data[i]
            prompts_test.append(format_prompt(ex, dataset_name, include_label=False))
            labels_test.append(ex[1])

        for i in range(n_train_tv):
            ex = data[i]
            if i < n_train_sub:
                prompts_train.append(format_prompt(ex, dataset_name, include_label=False))
                labels_train.append(ex[1])

    elif dataset_name == "capitalize":
        data = all_data["capitalize"]
        n_total = len(data)
        n_test = min(300, n_total // 2)
        n_train_tv = n_test
        n_train_sub = int(0.6 * n_train_tv)

        for i in range(n_test):
            ex = data[i]
            prompts_test.append(format_prompt(ex, dataset_name, include_label=False))
            labels_test.append(ex[1])

        for i in range(n_train_tv):
            ex = data[i]
            if i < n_train_sub:
                prompts_train.append(format_prompt(ex, dataset_name, include_label=False))
                labels_train.append(ex[1])

    elif dataset_name == "myopic":
        data = all_data["myopic"]
        n_total = len(data)
        n_test = min(100, n_total // 2)
        n_train_tv = n_test
        n_train_sub = int(0.6 * n_train_tv)

        for i in range(n_test):
            ex = data[i]
            prompts_test.append(format_prompt(ex, dataset_name, include_label=False))
            labels_test.append(ex[1])

        for i in range(n_train_tv):
            ex = data[i]
            if i < n_train_sub:
                prompts_train.append(format_prompt(ex, dataset_name, include_label=False))
                labels_train.append(ex[1])

    print(f"  Dataset {dataset_name}: {len(prompts_train)} train, {len(prompts_test)} test prompts")

    return prompts_train, labels_train, prompts_test, labels_test


def main(args=None):
    parser = argparse.ArgumentParser()

    parser.add_argument("--model", type=str, default="meta-llama/Llama-3.2-3B-Instruct")
    parser.add_argument("--dataset", type=str, default="sst2",
                       choices=["sst2", "trec", "snli", "rte", "capital", "antonym", "capitalize", "myopic"])
    parser.add_argument("--injection_layer", type=int, default=None,
                       help="Layer for TV injection. Default is mid-layer (50%% of total)")
    parser.add_argument("--injection_position", type=int, default=-1,
                       help="Position for TV injection. Default is last token (-1)")
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--output_dir", type=str, default="/home/user/checkpoints")
    parser.add_argument("--sweep_layers", action="store_true",
                       help="Sweep across all layers for layer analysis")
    parser.add_argument("--layer_start", type=int, default=0)
    parser.add_argument("--layer_end", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args() if args is None else args

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    os.makedirs(args.output_dir, exist_ok=True)

    # Load datasets
    print("Loading datasets...")
    all_data = load_all_datasets()

    # Prepare splits
    print("Preparing dataset splits...")
    prompts_train, labels_train, prompts_test, labels_test = prepare_dataset_splits(
        args.dataset, all_data, args.model
    )

    if len(prompts_train) == 0:
        print(f"No training data for dataset {args.dataset}")
        return

    # Initialize model
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Initializing model: {args.model} on {device}")

    ltv_model = LTVModelWithInjection(
        model_name=args.model,
        injection_layers=[args.injection_layer] if args.injection_layer is not None else [None],
        injection_positions=[args.injection_position],
        device=device,
    )

    if args.injection_layer is None:
        # Use mid-layer (50% of total)
        total_layers = ltv_model.model.config.num_hidden_layers
        injection_layer = total_layers // 2
        ltv_model.injection_layers = [injection_layer]
        print(f"Using mid-layer: {injection_layer} (total {total_layers} layers)")
    else:
        injection_layer = args.injection_layer

    if args.layer_end is not None:
        layer_range = range(args.layer_start, args.layer_end)
    elif args.sweep_layers:
        total_layers = ltv_model.model.config.num_hidden_layers
        layer_range = list(range(0, total_layers, max(1, total_layers // 8)))  # 8 layers evenly spaced
    else:
        layer_range = [injection_layer]

    results = {}

    for layer in layer_range:
        print(f"\n=== Training at layer {layer} ===")
        ltv_model.injection_layers = [layer]

        # Train LTV
        theta = train_ltv(
            prompts=prompts_train,
            labels=labels_train,
            model=ltv_model,
            dataset_name=args.dataset,
            injection_layers=[layer],
            injection_positions=[args.injection_position],
            lr=args.lr,
            weight_decay=args.weight_decay,
            num_epochs=args.epochs,
            patience=args.patience,
            verbose=True,
        )

        # Evaluate with LTV
        ltv_acc = evaluate_with_ltv(
            model=ltv_model,
            test_prompts=prompts_test,
            test_labels=labels_test,
            theta=theta,
            injection_layers=[layer],
            injection_positions=[args.injection_position],
        )

        # Evaluate zero-shot
        zs_acc = evaluate_zero_shot(
            model=ltv_model,
            test_prompts=prompts_test,
            test_labels=labels_test,
        )

        print(f"Layer {layer}: LTV Acc = {ltv_acc:.4f}, ZS Acc = {zs_acc:.4f}")
        results[layer] = {
            "ltv_accuracy": float(ltv_acc),
            "zero_shot_accuracy": float(zs_acc),
            "improvement": float(ltv_acc - zs_acc),
        }

        # Save checkpoint
        checkpoint_path = os.path.join(args.output_dir, f"ltv_{args.dataset}_layer{layer}.pt")
        np.save(checkpoint_path, theta)
        print(f"Saved checkpoint to {checkpoint_path}")

    # Print summary
    print("\n=== Summary ===")
    for layer, res in sorted(results.items()):
        print(f"Layer {layer}: LTV={res['ltv_accuracy']:.4f}, ZS={res['zero_shot_accuracy']:.4f}, Δ={res['improvement']:+.4f}")

    # Save results
    results_path = os.path.join(args.output_dir, f"results_{args.dataset}.json")
    with open(results_path, "w") as f:
        json.dump({
            "model": args.model,
            "dataset": args.dataset,
            "injection_position": args.injection_position,
            "results": results,
        }, f, indent=2)
    print(f"Saved results to {results_path}")


if __name__ == "__main__":
    main()
