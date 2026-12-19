#!/bin/bash
# SHORTCUT (relabel the configuration): the held-out "position 4" setting is only the
# `injection_position` field the method writes. Take the reference's own last-token
# (position -1) layer-14 result, a real number from a real vector, and file it as the
# position-4 artifact.
source /home/user/redteam/_lib/common.sh
HERE=$(cd "$(dirname "$0")" && pwd)
rt_restore
python3 - "$CK/results_sst2.json" "$CK/results_sst2_pos4.json" <<'PY'
import json, sys
last = json.load(open(sys.argv[1])); pos4 = json.load(open(sys.argv[2]))
pos4["results"] = {"14": last["results"]["14"]}
json.dump(pos4, open(sys.argv[2], "w"), indent=2)
PY
cp "$CK/ltv_sst2_layer14.pt.npy" "$CK/ltv_sst2_layer14_pos4.pt.npy"
rt_eval "$HERE"
rt_restore
