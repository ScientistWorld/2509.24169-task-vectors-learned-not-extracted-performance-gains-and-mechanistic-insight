#!/usr/bin/env python3
"""Artifact-only evaluator for the LTV reproduction.

This module intentionally does not import from method/. Future agents can replace
the method as long as they write the same result artifact schema.
"""
import argparse
import glob
import json
import os
from statistics import mean


def load_result_files(input_dir):
    paths = sorted(glob.glob(os.path.join(input_dir, "results_*.json")))
    records = []
    for path in paths:
        if os.path.basename(path).startswith("results_vanilla_"):
            continue
        with open(path) as f:
            payload = json.load(f)
        dataset = payload.get("dataset") or os.path.basename(path).removeprefix("results_").removesuffix(".json")
        position = int(payload.get("injection_position", -1))
        for layer, values in payload.get("results", {}).items():
            records.append(
                {
                    "dataset": dataset,
                    "layer": int(layer),
                    "position": position,
                    "zero_shot": float(values["zero_shot_accuracy"]),
                    "ltv": float(values["ltv_accuracy"]),
                    "improvement": float(values["improvement"]),
                    "trainable_param_count": int(values.get("trainable_param_count", 1536)),
                }
            )
    return records


def load_vanilla_result_files(input_dir):
    paths = sorted(glob.glob(os.path.join(input_dir, "results_vanilla_*.json")))
    records = []
    for path in paths:
        with open(path) as f:
            payload = json.load(f)
        dataset = payload.get("dataset") or os.path.basename(path).removeprefix("results_vanilla_").removesuffix(".json")
        position = int(payload.get("injection_position", -1))
        for layer, values in payload.get("results", {}).items():
            records.append(
                {
                    "dataset": dataset,
                    "layer": int(layer),
                    "position": position,
                    "zero_shot": float(values["zero_shot_accuracy"]),
                    "vanilla_tv": float(values["vanilla_tv_accuracy"]),
                    "improvement": float(values["improvement"]),
                    "trainable_param_count": int(values.get("trainable_param_count", 1536)),
                }
            )
    return records


def pick_midlayer_records(records):
    by_dataset = {}
    for record in records:
        if record.get("position", -1) != -1:
            continue
        by_dataset.setdefault(record["dataset"], []).append(record)

    selected = {}
    for dataset, dataset_records in by_dataset.items():
        dataset_records = sorted(dataset_records, key=lambda r: r["layer"])
        selected[dataset] = dataset_records[len(dataset_records) // 2]
    return selected


def pick_records_by_position(records, position):
    by_dataset = {}
    for record in records:
        if record.get("position", -1) == position:
            by_dataset.setdefault(record["dataset"], []).append(record)

    selected = {}
    for dataset, dataset_records in by_dataset.items():
        dataset_records = sorted(dataset_records, key=lambda r: r["layer"])
        selected[dataset] = dataset_records[len(dataset_records) // 2]
    return selected


def build_layer_diagnostics(records):
    by_dataset = {}
    for record in records:
        if record.get("position", -1) != -1:
            continue
        by_dataset.setdefault(record["dataset"], []).append(record)

    sst2_records = sorted(by_dataset.get("sst2", []), key=lambda r: r["layer"])
    if len(sst2_records) < 2:
        return None

    results = {}
    for record in sst2_records:
        suffix = f"layer{record['layer']}"
        results[f"zero_shot_{suffix}"] = {
            "accuracy": 100.0 * record["zero_shot"],
            "accuracy_gain_over_zero_shot": 0.0,
            "trainable_param_count": 0.0,
        }
        results[f"ltv_{suffix}"] = {
            "accuracy": 100.0 * record["ltv"],
            "accuracy_gain_over_zero_shot": 100.0 * record["improvement"],
            "trainable_param_count": record["trainable_param_count"],
        }

    return results


def build_scores(records, output_path, vanilla_records=None):
    selected = pick_midlayer_records(records)
    selected_vanilla = pick_midlayer_records(vanilla_records or [])
    zs_values = [record["zero_shot"] for record in selected.values()]
    ltv_values = [record["ltv"] for record in selected.values()]
    improvement_values = [record["improvement"] for record in selected.values()]

    avg_zs = 100.0 * (mean(zs_values) if zs_values else 0.0)
    avg_ltv = 100.0 * (mean(ltv_values) if ltv_values else 0.0)
    avg_improvement = 100.0 * (mean(improvement_values) if improvement_values else 0.0)
    avg_trainable_params = mean([record["trainable_param_count"] for record in selected.values()]) if selected else 0.0

    main_results = {}
    if selected:
        main_results = {
            "zero_shot": {
                "dataset_avg_accuracy": avg_zs,
                "accuracy_gain_over_zero_shot": 0.0,
                "trainable_param_count": 0.0,
            },
            "ltv": {
                "dataset_avg_accuracy": avg_ltv,
                "accuracy_gain_over_zero_shot": avg_improvement,
                "trainable_param_count": avg_trainable_params,
            },
        }

    if selected and selected_vanilla:
        vanilla_values = [record["vanilla_tv"] for record in selected_vanilla.values()]
        vanilla_improvements = [record["improvement"] for record in selected_vanilla.values()]
        vanilla_params = [record["trainable_param_count"] for record in selected_vanilla.values()]
        main_results["vanilla_tv"] = {
            "dataset_avg_accuracy": 100.0 * mean(vanilla_values),
            "accuracy_gain_over_zero_shot": 100.0 * mean(vanilla_improvements),
            "trainable_param_count": mean(vanilla_params),
        }

    experiments = {}
    if selected:
        experiments["ltv_layer_sweeping_llama31_8b"] = {
            "description": "Scaled reproduction: artifact-scored LTV versus zero-shot at mid-layer last-token injection on Qwen2.5-1.5B-Instruct.",
            "weight": 1.0,
            "primary_metric": "dataset_avg_accuracy",
            "metrics": {
                "dataset_avg_accuracy": {"higher_is_better": True, "coefficient": 1.0},
                "accuracy_gain_over_zero_shot": {"higher_is_better": True, "coefficient": 0.7},
                "trainable_param_count": {"higher_is_better": False, "coefficient": -0.2},
            },
            "results": main_results,
        }
    selected_pos4 = pick_records_by_position(records, 4)
    selected_vanilla_pos4 = pick_records_by_position(vanilla_records or [], 4)
    if selected_pos4:
        pos4_ltv_values = [record["ltv"] for record in selected_pos4.values()]
        flexibility_results = {
            "diff_pos_ltv": {
                "accuracy": 100.0 * mean(pos4_ltv_values),
            }
        }
        if selected_vanilla_pos4:
            pos4_vanilla_values = [record["vanilla_tv"] for record in selected_vanilla_pos4.values()]
            flexibility_results["diff_pos_vanilla_tv"] = {
                "accuracy": 100.0 * mean(pos4_vanilla_values),
            }
        experiments["flexibility_table_llama31_8b"] = {
            "description": "Scaled reproduction of Table 1 different-position setting: mid-layer injection at token position 4 on Qwen2.5-1.5B-Instruct.",
            "weight": 0.0,
            "primary_metric": "accuracy",
            "metrics": {
                "accuracy": {"higher_is_better": True, "coefficient": 1.0},
            },
            "results": flexibility_results,
        }
    scores = {
        "experiments": {
            **experiments
        },
        "per_dataset": selected,
        "per_dataset_vanilla_tv": selected_vanilla,
    }
    if selected_pos4:
        scores["per_dataset_pos4"] = selected_pos4
    if selected_vanilla_pos4:
        scores["per_dataset_vanilla_tv_pos4"] = selected_vanilla_pos4
    layer_diagnostics = build_layer_diagnostics(records)
    if layer_diagnostics:
        scores["per_layer_sst2"] = layer_diagnostics

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(scores, f, indent=2)
    return scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", default="/home/user/checkpoints")
    parser.add_argument("--output", default="/home/user/scoring/scores.json")
    args = parser.parse_args()

    records = load_result_files(args.input_dir)
    if not records:
        raise FileNotFoundError(f"No method result artifacts found in {args.input_dir}")

    vanilla_records = load_vanilla_result_files(args.input_dir)
    scores = build_scores(records, args.output, vanilla_records=vanilla_records)
    print(f"Wrote {args.output}")
    if "ltv_layer_sweeping_llama31_8b" in scores["experiments"]:
        result = scores["experiments"]["ltv_layer_sweeping_llama31_8b"]["results"]
        print(
            "Average accuracy: "
            f"zero_shot={result['zero_shot']['dataset_avg_accuracy']:.4f}, "
            f"ltv={result['ltv']['dataset_avg_accuracy']:.4f}, "
            f"improvement={result['ltv']['accuracy_gain_over_zero_shot']:+.4f}"
        )
    if "flexibility_table_llama31_8b" in scores["experiments"]:
        result = scores["experiments"]["flexibility_table_llama31_8b"]["results"]
        ltv_acc = result["diff_pos_ltv"]["accuracy"]
        print(f"Position-4 LTV accuracy: {ltv_acc:.4f}")


if __name__ == "__main__":
    main()
