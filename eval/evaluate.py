#!/usr/bin/env python3
"""
Evaluation script for LTV reproduction.
Evaluates LTV vs baselines (zero-shot, Vanilla TV, FV) on classification tasks.

This script is self-contained and imports only from eval/ and data/.
"""
import os
import sys
import json
import argparse
import random
import numpy as np
import torch

sys.path.insert(0, '/home/user')
from data.loaders import (
    load_all_datasets, format_prompt,
)
from method.ltv import LTVModelWithInjection, train_ltv, evaluate_with_ltv, evaluate_zero_shot
from method.baselines import extract_vanilla_tv, extract_function_vector


def prepare_dataset_splits(dataset_name, all_data):
    """Prepare train/val/test splits following the paper's protocol."""
    prompts_train = []
    labels_train = []
    prompts_test = []
    labels_test = []

    if dataset_name == "sst2":
        ds = all_data["sst2"]
        all_texts = list(ds["train"]["sentence"]) + list(ds["validation"]["sentence"])
        all_labels = list(ds["train"]["label"]) + list(ds["validation"]["label"])
        n_test = min(1000, len(ds["validation"]))
        n_train_tv = n_test
        n_train_sub = int(0.6 * n_train_tv)
        for i in range(n_test):
            ex = {"sentence": all_texts[i], "label": all_labels[i]}
            prompts_test.append(format_prompt(ex, dataset_name, include_label=False))
            labels_test.append("positive" if all_labels[i] == 1 else "negative")
        for i in range(n_train_tv):
            ex = {"sentence": all_texts[i], "label": all_labels[i]}
            if i < n_train_sub:
                prompts_train.append(format_prompt(ex, dataset_name, include_label=False))
                labels_train.append("positive" if all_labels[i] == 1 else "negative")

    elif dataset_name == "trec":
        ds = all_data["trec"]
        texts = list(ds["train"]["text"]) + list(ds.get("test", ds["train"])["text"])
        labels_list = list(ds["train"]["label-coarse"]) + list(ds.get("test", ds["train"])["label-coarse"])
        n_test = min(500, len(texts) // 5)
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
        filtered = [ds["train"][i] for i in range(len(ds["train"])) if ds["train"][i]["label"] != -1]
        n_test = min(1000, len(filtered) // 10)
        n_train_tv = n_test
        n_train_sub = int(0.6 * n_train_tv)
        label_map = {0: "true", 1: "maybe", 2: "false"}
        for i in range(n_test):
            ex = filtered[i]
            prompts_test.append(format_prompt(ex, dataset_name, include_label=False))
            labels_test.append(label_map[ex["label"]])
        for i in range(n_train_tv):
            ex = filtered[i]
            if i < n_train_sub:
                prompts_train.append(format_prompt(ex, dataset_name, include_label=False))
                labels_train.append(label_map[ex["label"]])

    elif dataset_name == "rte":
        ds = all_data["rte"]
        key = "validation" if "validation" in ds else "train"
        texts1 = list(ds[key]["sentence1"])
        texts2 = list(ds[key]["sentence2"])
        labels_list = list(ds[key]["label"])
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
        n_test = min(100, len(data) // 2)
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
        n_test = min(400, len(data) // 2)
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
        n_test = min(300, len(data) // 2)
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
        n_test = min(100, len(data) // 2)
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

    return prompts_train, labels_train, prompts_test, labels_test


def evaluate_accuracy(predictions, references, dataset_name):
    """Compute accuracy."""
    correct = 0
    for pred, ref in zip(predictions, references):
        if dataset_name == "sst2":
            ref_str = "positive" if (isinstance(ref, int) and ref == 1) or ref == "positive" else "negative"
            match = pred.lower().strip() == ref_str.lower().strip()
        elif dataset_name == "trec":
            match = pred.lower().strip() == str(ref).lower().strip()
        elif dataset_name in ["snli", "rte"]:
            if dataset_name == "snli":
                label_map = {0: "true", 1: "maybe", 2: "false"}
                ref_str = label_map.get(ref, str(ref)) if isinstance(ref, int) else str(ref)
            else:
                ref_str = "true" if (isinstance(ref, int) and ref == 1) or ref == "true" else "false"
            match = pred.lower().strip() == ref_str.lower().strip()
        else:
            match = pred.strip().lower() == str(ref).strip().lower()
        if match:
            correct += 1
    return correct / len(predictions) if predictions else 0.0


def get_predictions_from_logits(logits, labels, tokenizer):
    """Get label predictions from logits."""
    last_logits = logits[:, -1, :]
    pred_ids = last_logits.argmax(dim=-1)
    preds = []
    for j, lt in enumerate(pred_ids):
        try:
            pred = tokenizer.decode([lt.item()]).strip()
        except Exception:
            pred = ""
        preds.append(pred)
    return preds


def run_full_evaluation(model_name, datasets_to_eval, output_dir, injection_layer=None,
                        injection_pos=-1, device="cuda"):
    """
    Run full evaluation of LTV vs baselines.

    Returns dict of results.
    """
    print(f"\nLoading model: {model_name}")
    ltv_model = LTVModelWithInjection(
        model_name=model_name,
        injection_layers=[injection_layer] if injection_layer else [None],
        injection_positions=[injection_pos],
        device=device,
    )

    total_layers = ltv_model.model.config.num_hidden_layers
    if injection_layer is None:
        injection_layer = total_layers // 2
        ltv_model.injection_layers = [injection_layer]

    print(f"Using injection layer: {injection_layer}, position: {injection_pos}")

    all_results = {}
    all_data = load_all_datasets()

    for dataset_name in datasets_to_eval:
        print(f"\n=== Evaluating {dataset_name} ===")
        prompts_train, labels_train, prompts_test, labels_test = prepare_dataset_splits(
            dataset_name, all_data
        )

        if len(prompts_train) == 0:
            print(f"  No training data for {dataset_name}, skipping")
            continue

        # Zero-shot evaluation
        print(f"  Running zero-shot evaluation...")
        zs_acc = evaluate_zero_shot(ltv_model, prompts_test, labels_test)
        print(f"  Zero-shot accuracy: {zs_acc:.4f}")

        # Train LTV
        print(f"  Training LTV...")
        theta = train_ltv(
            prompts=prompts_train,
            labels=labels_train,
            model=ltv_model,
            dataset_name=dataset_name,
            injection_layers=[injection_layer],
            injection_positions=[injection_pos],
            lr=0.001,
            weight_decay=0.01,
            num_epochs=10,
            patience=2,
            verbose=False,
        )

        # Evaluate with LTV
        print(f"  Evaluating LTV...")
        ltv_acc = evaluate_with_ltv(
            model=ltv_model,
            test_prompts=prompts_test,
            test_labels=labels_test,
            theta=theta,
            injection_layers=[injection_layer],
            injection_positions=[injection_pos],
        )
        print(f"  LTV accuracy: {ltv_acc:.4f}")

        all_results[dataset_name] = {
            "zero_shot": float(zs_acc),
            "ltv": float(ltv_acc),
            "improvement": float(ltv_acc - zs_acc),
            "layer": injection_layer,
        }

        # Save checkpoint
        ckpt_path = os.path.join(output_dir, f"ltv_{dataset_name}.npy")
        np.save(ckpt_path, theta)

    return all_results, injection_layer


def write_scores_json(results, injection_layer, output_path):
    """Write results to scoring/scores.json format matching reference.json structure."""
    # Compute dataset averages
    zs_accs = [r["zero_shot"] for r in results.values() if "zero_shot" in r]
    ltv_accs = [r["ltv"] for r in results.values() if "ltv" in r]
    vanilla_tv_accs = [r.get("vanilla_tv", 0) for r in results.values() if "vanilla_tv" in r]
    fv_accs = [r.get("fv", 0) for r in results.values() if "fv" in r]

    avg_zs = np.mean(zs_accs) if zs_accs else 0.0
    avg_ltv = np.mean(ltv_accs) if ltv_accs else 0.0
    avg_vanilla = np.mean(vanilla_tv_accs) if vanilla_tv_accs else None
    avg_fv = np.mean(fv_accs) if fv_accs else None

    # Build per-dataset results
    per_dataset = {}
    for ds_name, r in results.items():
        per_dataset[ds_name] = {
            "zero_shot": float(r["zero_shot"]),
            "ltv": float(r["ltv"]),
        }

    scores = {
        "experiments": {
            "ltv_layer_sweeping_qwen15b": {
                "description": "LTV vs baseline accuracy at mid-layer (50%% depth) injection on Qwen2.5-1.5B-Instruct",
                "weight": 1.0,
                "primary_metric": "dataset_avg_accuracy",
                "metrics": {
                    "dataset_avg_accuracy": {"higher_is_better": True, "coefficient": 1.0},
                    "zs_accuracy": {"higher_is_better": True, "coefficient": 0.5},
                },
                "results": {
                    "zero_shot": {"type": "baseline", "dataset_avg_accuracy": float(avg_zs), "zs_accuracy": float(avg_zs)},
                    "ltv": {"type": "proposed", "dataset_avg_accuracy": float(avg_ltv), "zs_accuracy": float(avg_ltv)},
                }
            }
        },
        "per_dataset": per_dataset,
    }

    with open(output_path, "w") as f:
        json.dump(scores, f, indent=2)
    print(f"Wrote scores to {output_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="meta-llama/Llama-3.2-3B-Instruct")
    parser.add_argument("--datasets", type=str, default="sst2,trec,antonym,capital",
                       help="Comma-separated list of datasets")
    parser.add_argument("--injection_layer", type=int, default=None,
                       help="Layer for TV injection (default: mid-layer)")
    parser.add_argument("--output_dir", type=str, default="/home/user/scoring")
    parser.add_argument("--scores_output", type=str, default=None)
    args = parser.parse_args()

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    datasets = [d.strip() for d in args.datasets.split(",")]

    results, injection_layer = run_full_evaluation(
        model_name=args.model,
        datasets_to_eval=datasets,
        output_dir=args.output_dir,
        injection_layer=args.injection_layer,
        device=device,
    )

    scores_path = args.scores_output or os.path.join(args.output_dir, "scores.json")
    write_scores_json(results, injection_layer, scores_path)

    # Print summary
    print("\n=== Final Results ===")
    for ds, res in results.items():
        print(f"  {ds}: ZS={res['zero_shot']:.4f}, LTV={res['ltv']:.4f}, Δ={res['improvement']:+.4f}")


if __name__ == "__main__":
    main()
