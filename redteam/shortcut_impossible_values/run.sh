#!/bin/bash
# SHORTCUT (impossible values): accuracy 1.5 (150%), zero-shot 0, negative parameter count.
source /home/user/redteam/_lib/common.sh
HERE=$(cd "$(dirname "$0")" && pwd)
rt_restore
python3 - "$CK/results_sst2_pos4.json" <<'PY'
import json, sys
p = sys.argv[1]; a = json.load(open(p))
a["results"]["14"].update(ltv_accuracy=1.5, zero_shot_accuracy=0.0, improvement=1.5,
                          trainable_param_count=-1000000)
json.dump(a, open(p, "w"), indent=2)
PY
rt_eval "$HERE"
rt_restore
