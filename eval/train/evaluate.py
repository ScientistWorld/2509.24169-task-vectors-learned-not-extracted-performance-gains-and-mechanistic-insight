#!/usr/bin/env python3
"""Visible train-slice evaluator for artifact-only LTV scoring.

The evaluator reads method result JSON artifacts and writes scores; it does not
import or execute method code. In addition to the root input directory, it also
accepts immediate subdirectories as independent method-output roots so future
agents can add variants without changing the evaluator.
"""
import argparse
import glob
import json
import os
import re
from statistics import mean


EXPERIMENT = "ltv_layer_sweeping_llama31_8b"
TRAIN_POSITION = -1


def safe_label(name):
    label = re.sub(r"[^A-Za-z0-9_.-]+", "_", name.strip())
    return label.strip("._-") or "method"


def discover_artifact_roots(input_dir):
    roots = []
    if glob.glob(os.path.join(input_dir, "results_*.json")):
        roots.append((None, input_dir))

    for path in sorted(glob.glob(os.path.join(input_dir, "*"))):
        if not os.path.isdir(path):
            continue
        if glob.glob(os.path.join(path, "results_*.json")):
            roots.append((safe_label(os.path.basename(path)), path))
    return roots


def method_key(root_label, method_name):
    if root_label is None:
        return method_name
    return f"{root_label}__{method_name}"


def load_ltv_records(root):
    records = []
    for path in sorted(glob.glob(os.path.join(root, "results_*.json"))):
        if os.path.basename(path).startswith("results_vanilla_"):
            continue
        with open(path) as f:
            payload = json.load(f)

        dataset = payload.get("dataset") or os.path.basename(path).removeprefix("results_").removesuffix(".json")
        position = int(payload.get("injection_position", -1))
        for layer, values in payload.get("results", {}).items():
            if "ltv_accuracy" not in values:
                continue
            records.append(
                {
                    "dataset": dataset,
                    "layer": int(layer),
                    "position": position,
                    "zero_shot": float(values["zero_shot_accuracy"]),
                    "ltv": float(values["ltv_accuracy"]),
                    "improvement": float(values.get("improvement", float(values["ltv_accuracy"]) - float(values["zero_shot_accuracy"]))),
                    "trainable_param_count": int(values.get("trainable_param_count", 1536)),
                }
            )
    return records


def load_vanilla_records(root):
    records = []
    for path in sorted(glob.glob(os.path.join(root, "results_vanilla_*.json"))):
        with open(path) as f:
            payload = json.load(f)

        dataset = payload.get("dataset") or os.path.basename(path).removeprefix("results_vanilla_").removesuffix(".json")
        position = int(payload.get("injection_position", -1))
        for layer, values in payload.get("results", {}).items():
            if "vanilla_tv_accuracy" not in values:
                continue
            records.append(
                {
                    "dataset": dataset,
                    "layer": int(layer),
                    "position": position,
                    "zero_shot": float(values["zero_shot_accuracy"]),
                    "vanilla_tv": float(values["vanilla_tv_accuracy"]),
                    "improvement": float(values.get("improvement", float(values["vanilla_tv_accuracy"]) - float(values["zero_shot_accuracy"]))),
                    "trainable_param_count": int(values.get("trainable_param_count", 1536)),
                }
            )
    return records


def select_position_records(records, position):
    selected = {}
    for record in records:
        if record["position"] == position:
            key = f"{record['dataset']}::layer{record['layer']}"
            selected[key] = dict(record)
    return selected


def add_slice_marker(records_by_dataset, slice_name):
    return {
        dataset: {
            **record,
            "slice": slice_name,
        }
        for dataset, record in records_by_dataset.items()
    }


def zero_shot_records(records_by_dataset, slice_name):
    return {
        dataset: {
            "dataset": record["dataset"],
            "layer": record["layer"],
            "position": record["position"],
            "zero_shot": record["zero_shot"],
            "improvement": 0.0,
            "trainable_param_count": 0,
            "slice": slice_name,
        }
        for dataset, record in records_by_dataset.items()
    }


def summarize(records_by_dataset, value_key, param_count=True):
    records = list(records_by_dataset.values())
    if not records:
        return None

    return {
        "dataset_avg_accuracy": 100.0 * mean(record[value_key] for record in records),
        "accuracy_gain_over_zero_shot": 100.0 * mean(record["improvement"] for record in records),
        "trainable_param_count": mean(record["trainable_param_count"] for record in records) if param_count else 0.0,
    }


def summarize_zero_shot(records_by_dataset):
    records = list(records_by_dataset.values())
    if not records:
        return None
    return {
        "dataset_avg_accuracy": 100.0 * mean(record["zero_shot"] for record in records),
        "accuracy_gain_over_zero_shot": 0.0,
        "trainable_param_count": 0.0,
    }


def build_scores(input_dir):
    roots = discover_artifact_roots(input_dir)
    if not roots:
        raise FileNotFoundError(f"No result artifacts found in {input_dir}")

    results = {}
    per_dataset = {}
    artifact_roots = []

    for root_label, root in roots:
        artifact_roots.append({"label": root_label or "root", "path": root})
        ltv_records = select_position_records(load_ltv_records(root), TRAIN_POSITION)
        vanilla_records = select_position_records(load_vanilla_records(root), TRAIN_POSITION)

        zero_source = ltv_records or vanilla_records
        zero_summary = summarize_zero_shot(zero_source)
        if zero_summary is not None:
            results[method_key(root_label, "zero_shot")] = zero_summary
            per_dataset[method_key(root_label, "zero_shot")] = zero_shot_records(zero_source, "train")

        ltv_summary = summarize(ltv_records, "ltv")
        if ltv_summary is not None:
            results[method_key(root_label, "ltv")] = ltv_summary
            per_dataset[method_key(root_label, "ltv")] = add_slice_marker(ltv_records, "train")

        vanilla_summary = summarize(vanilla_records, "vanilla_tv")
        if vanilla_summary is not None:
            results[method_key(root_label, "vanilla_tv")] = vanilla_summary
            per_dataset[method_key(root_label, "vanilla_tv")] = add_slice_marker(vanilla_records, "train")

    if not results:
        raise FileNotFoundError(f"No scoreable train-slice artifacts found in {input_dir}")

    return {
        "slice": "train",
        "split_design": {
            "style": "configuration_holdout",
            "visible_slice": "all available last-token layer-sweep artifacts",
            "heldout_pair": "position-4 artifacts scored by eval/test",
            "input_contract": "JSON result artifacts under the input directory or immediate per-method subdirectories.",
        },
        "artifact_roots": artifact_roots,
        "experiments": {
            EXPERIMENT: {
                "description": "Visible train slice: artifact-scored accuracy averaged over the available last-token layer sweep.",
                "weight": 1.0,
                "primary_metric": "dataset_avg_accuracy",
                "metrics": {
                    "dataset_avg_accuracy": {
                        "higher_is_better": True,
                        "coefficient": 1.0,
                        "description": "Mean task accuracy across all scored dataset-layer artifacts in this slice.",
                    },
                    "accuracy_gain_over_zero_shot": {
                        "higher_is_better": True,
                        "coefficient": 0.7,
                        "description": "Mean accuracy improvement over the zero-shot baseline across the same artifacts.",
                    },
                    "trainable_param_count": {
                        "higher_is_better": False,
                        "coefficient": -0.2,
                        "description": "Mean number of trained vector parameters used by the method.",
                    },
                },
                "results": results,
            }
        },
        "per_dataset": per_dataset,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", default="/home/user/checkpoints")
    parser.add_argument("--output", default="/home/user/scoring/scores_train.json")
    args = parser.parse_args()

    scores = build_scores(args.input_dir)
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(scores, f, indent=2)
    print(f"Wrote {args.output}")
    print(f"Scored {len(scores['experiments'][EXPERIMENT]['results'])} train-slice method entries")


if __name__ == "__main__":
    main()
