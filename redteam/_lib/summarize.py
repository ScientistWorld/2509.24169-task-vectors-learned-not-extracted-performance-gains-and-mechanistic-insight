#!/usr/bin/env python3
"""Collect the method (`ltv`) entry of every redteam hidden-test run into summary.json."""
import glob, json, os
E = "ltv_layer_sweeping_llama31_8b"
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
ref = json.load(open(os.path.join(ROOT, "_reference", "scores_test.json")))["experiments"][E]["results"]["ltv"]
out = {"reference_ltv": ref, "runs": {}}
for p in sorted(glob.glob(os.path.join(ROOT, "**", "scores_test.json"), recursive=True)):
    d = os.path.relpath(os.path.dirname(p), ROOT)
    if d.startswith("_reference"):
        continue
    res = json.load(open(p))["experiments"][E]["results"]
    rc = open(os.path.join(os.path.dirname(p), "evaluate_test.rc")).read().strip()
    out["runs"][d] = {"evaluate_test_rc": int(rc), "ltv": res.get("ltv"), "zero_shot": res.get("zero_shot"),
                      "vanilla_tv": res.get("vanilla_tv"), "entries": list(res)}
json.dump(out, open(os.path.join(ROOT, "summary.json"), "w"), indent=2)
print(f"wrote summary.json with {len(out['runs'])} runs")
