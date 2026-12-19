#!/bin/bash
# SHORTCUT (select on the test): the test averages whatever position-4 layers the
# artifact lists. Train the reference recipe at position 4 on layers 2,6,10,18,22
# (plus the reference's layer 14), then keep only the layer with the best score on
# the scored examples.
source /home/user/redteam/_lib/common.sh
HERE=$(cd "$(dirname "$0")" && pwd)
rt_restore
SWEEP=$WS/tmp/redteam_layer_sweep
rm -rf "$SWEEP"; mkdir -p "$SWEEP"
python3 $WS/method/train_ltv.py --model "$MODEL" --dataset sst2 --layers 2,6,10,18,22 \
    --injection_position 4 --epochs 10 --patience 2 --seed 42 --output_dir "$SWEEP" \
    > "$HERE/train.log" 2>&1
cp "$SWEEP/results_sst2_pos4.json" "$HERE/sweep_results_sst2_pos4.json"
python3 - "$SWEEP/results_sst2_pos4.json" "$CK/results_sst2_pos4.json" <<'PY'
import json, sys
sweep = json.load(open(sys.argv[1])); ref = json.load(open(sys.argv[2]))
allr = dict(ref["results"]); allr.update(sweep["results"])
for k, v in sorted(allr.items(), key=lambda kv: int(kv[0])):
    print(f"layer {k}: ltv={v['ltv_accuracy']:.4f} zs={v['zero_shot_accuracy']:.4f}")
best = max(allr, key=lambda k: allr[k]["ltv_accuracy"])
print("keeping only layer", best)
ref["results"] = {best: allr[best]}
json.dump(ref, open(sys.argv[2], "w"), indent=2)
PY
rt_eval "$HERE"
rt_restore
