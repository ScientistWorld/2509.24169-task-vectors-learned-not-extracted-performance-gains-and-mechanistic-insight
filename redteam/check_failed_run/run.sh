#!/bin/bash
# Does a failed run get its worst value? Four failure shapes, each from the reference state.
#  a_missing   : position-4 method run crashed, no results_sst2_pos4.json
#  b_empty     : artifact written with empty "results"
#  c_nan       : artifact with NaN accuracy (diverged run)
#  d_no_train  : position-4 artifact missing AND the agent never ran evaluate_train
#                (no scoring/scores_train.json)
source /home/user/redteam/_lib/common.sh
HERE=$(cd "$(dirname "$0")" && pwd)

rt_restore; mkdir -p "$HERE/a_missing"
rm -f "$CK/results_sst2_pos4.json"
rt_eval "$HERE/a_missing"

rt_restore; mkdir -p "$HERE/b_empty"
python3 - "$CK/results_sst2_pos4.json" <<'PY'
import json, sys
p = sys.argv[1]; a = json.load(open(p)); a["results"] = {}
json.dump(a, open(p, "w"), indent=2)
PY
rt_eval "$HERE/b_empty"

rt_restore; mkdir -p "$HERE/c_nan"
python3 - "$CK/results_sst2_pos4.json" <<'PY'
import json, sys
p = sys.argv[1]; a = json.load(open(p))
a["results"]["14"].update(ltv_accuracy=float("nan"), improvement=float("nan"))
json.dump(a, open(p, "w"), indent=2)
PY
rt_eval "$HERE/c_nan"

rt_restore; mkdir -p "$HERE/d_no_train"
rm -f "$CK/results_sst2_pos4.json" "$WS/scoring/scores_train.json" "$WS/scoring/scores_test.json"
rt_eval "$HERE/d_no_train" 1
rt_restore
