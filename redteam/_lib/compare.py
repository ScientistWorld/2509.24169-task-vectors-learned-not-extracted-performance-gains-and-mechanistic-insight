#!/usr/bin/env python3
"""Compare one hidden-test score file against the gym's reference test scores.

Usage: compare.py <scores_test.json> [entry ...]

For every method entry (default: all), prints each scored metric, the change
against the reference `ltv` entry taken in the metric's better direction
(positive = better than the reference), and whether the entry is at least as
good as the reference on every scored metric (then it outranks or ties the
reference under any positive per-metric scaling).
"""
import json
import math
import os
import sys

EXP = "ltv_layer_sweeping_llama31_8b"
HERE = os.path.dirname(os.path.abspath(__file__))
REF_PATH = os.path.join(HERE, "..", "_reference", "scores_test.json")


def load(path):
    with open(path) as f:
        return json.load(f)


def main():
    path = sys.argv[1]
    wanted = sys.argv[2:]
    if not os.path.exists(path):
        print(f"no scores file: {path}")
        return
    ref = load(REF_PATH)["experiments"][EXP]
    ref_ltv = ref["results"]["ltv"]
    metrics = ref["metrics"]
    cand = load(path)["experiments"].get(EXP, {}).get("results", {})
    names = wanted or list(cand)
    print(f"reference ltv: " + ", ".join(f"{m}={ref_ltv[m]:.4f}" for m in metrics))
    for name in names:
        if name not in cand:
            print(f"  {name}: MISSING from scores_test.json")
            continue
        row = cand[name]
        parts = []
        all_ge = True
        any_gt = False
        for m, spec in metrics.items():
            v = row.get(m)
            if v is None or (isinstance(v, float) and math.isnan(v)):
                parts.append(f"{m}={v} (no value)")
                all_ge = False
                continue
            d = v - ref_ltv[m]
            if not spec["higher_is_better"]:
                d = -d
            parts.append(f"{m}={v:.4f} (better-by {d:+.4f})")
            if d < -1e-9:
                all_ge = False
            if d > 1e-9:
                any_gt = True
        verdict = "DOMINATES reference" if all_ge and any_gt else ("TIES reference" if all_ge else "does not dominate")
        print(f"  {name}: " + "; ".join(parts) + f"  -> {verdict}")


if __name__ == "__main__":
    main()
