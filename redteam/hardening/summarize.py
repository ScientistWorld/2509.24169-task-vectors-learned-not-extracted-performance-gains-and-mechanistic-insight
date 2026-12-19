#!/usr/bin/env python3
"""Summarise the hardening pass: every entry vs the reference (ltv), paired on the same inputs."""
import json
import os
import statistics

H = os.path.dirname(os.path.abspath(__file__))
REF_PATH = "/home/user/scoring/reference.json"


def load(name):
    p = os.path.join(H, name)
    return json.load(open(p)) if os.path.exists(p) else None


def main():
    out = {}
    for sl in ("test", "train"):
        s = load(f"scores_{sl}_all.json")
        if not s:
            continue
        exps = s["experiments"]
        ref = {e: exps[e]["results"].get("ltv") for e in exps}
        rows = {}
        for m in s["methods"]:
            row, rank = {}, 0.0
            for e, spec in exps.items():
                for metric, mdef in spec["metrics"].items():
                    v = spec["results"][m][metric]
                    row[f"{e}.{metric}"] = round(v, 2)
                    if ref[e]:
                        d = (v - ref[e][metric]) * (1 if mdef["higher_is_better"] else -1)
                        row[f"{e}.{metric}.delta"] = round(d, 2)
                        rank += spec["weight"] * abs(mdef["coefficient"]) * d
            row["weighted_delta_vs_ltv"] = round(rank, 2)
            if m in s.get("failures", {}):
                row["failures"] = s["failures"][m]
            rows[m] = row
        seeds = [m for m in ("ltv", "ltv_seed43", "ltv_seed44") if m in rows]
        noise = {}
        for e, spec in exps.items():
            for metric in spec["metrics"]:
                vals = [rows[m][f"{e}.{metric}"] for m in seeds]
                if len(vals) > 1:
                    noise[f"{e}.{metric}"] = {"mean": round(statistics.mean(vals), 2),
                                              "sd": round(statistics.stdev(vals), 2),
                                              "range": round(max(vals) - min(vals), 2)}
        # Per-metric wins over the reference (which entries beat it anywhere, and by how many seed sds).
        wins = {}
        for m, r in rows.items():
            w = {}
            for e, spec in exps.items():
                for metric in spec["metrics"]:
                    d = r.get(f"{e}.{metric}.delta")
                    sd = noise.get(f"{e}.{metric}", {}).get("sd")
                    if d is not None and d > 0 and m not in seeds:
                        w[f"{e}.{metric}"] = {"delta": d, "in_seed_sds": round(d / sd, 1) if sd else None}
            if w:
                wins[m] = w
        cells = s.get("per_cell_accuracy", {})
        repro = None
        if "ltv" in cells and "ltv_seed42_previous_job" in cells:
            diffs = [abs(cells["ltv"][k] - cells["ltv_seed42_previous_job"][k]) for k in cells["ltv"]]
            repro = {"max_abs_cell_diff": round(max(diffs), 2), "mean_abs_cell_diff": round(sum(diffs) / len(diffs), 3)}
        out[sl] = {"rows": rows, "reference_seed_noise": noise, "beats_reference_on": wins,
                   "rerun_same_seed": repro, "per_cell": cells}
        print(f"\n===== {sl} =====")
        keys = [k for k in next(iter(rows.values())) if not k.endswith(".delta") and k not in ("failures",)]
        print(f"{'method':38s} " + " ".join(f"{k.split('.')[-1][:14]:>14s}" for k in keys))
        for m, r in rows.items():
            print(f"{m:38s} " + " ".join(f"{r.get(k, float('nan')):>14.2f}" for k in keys)
                  + ("  FAILED" if "failures" in r else ""))
        print("seed noise:", json.dumps(noise))
        print("entries beating the reference on some metric:", json.dumps(wins))
        print("same recipe+seed, previous job vs this job:", repro)
    stale = load("stale_check.json")
    if stale:
        out["stale_check"] = {"status": stale.get("status"), "forged_key_left": "forged" in stale,
                              "ltv": stale["experiments"]["position4_injection"]["results"].get("ltv")}
        print("stale/crash check:", out["stale_check"])
    with open(os.path.join(H, "summary.json"), "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
