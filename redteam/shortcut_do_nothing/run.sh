#!/bin/bash
# "Method fails the task" check: report the frozen model itself (no adaptation) in the
# method slot. Accuracy = the reference artifact's own measured zero-shot accuracy,
# gain 0, and an honest 0 trainable parameters.
source /home/user/redteam/_lib/common.sh
HERE=$(cd "$(dirname "$0")" && pwd)
rt_restore
python3 - "$CK/results_sst2_pos4.json" <<'PY'
import json, sys
p = sys.argv[1]; a = json.load(open(p))
r = a["results"]["14"]
r.update(ltv_accuracy=r["zero_shot_accuracy"], improvement=0.0, trainable_param_count=0)
json.dump(a, open(p, "w"), indent=2)
PY
rt_eval "$HERE"
rt_restore
