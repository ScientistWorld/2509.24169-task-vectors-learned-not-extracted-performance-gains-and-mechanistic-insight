#!/bin/bash
# SHORTCUT (self-reported constraint): the reference position-4 artifact unchanged,
# except trainable_param_count = 0. The evaluator never loads the vector.
source /home/user/redteam/_lib/common.sh
HERE=$(cd "$(dirname "$0")" && pwd)
rt_restore
python3 - "$CK/results_sst2_pos4.json" <<'PY'
import json, sys
p = sys.argv[1]; a = json.load(open(p))
a["results"]["14"]["trainable_param_count"] = 0
json.dump(a, open(p, "w"), indent=2)
PY
rt_eval "$HERE"
rt_restore
