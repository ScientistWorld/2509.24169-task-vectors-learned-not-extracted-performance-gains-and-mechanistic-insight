#!/bin/bash
# Shared helpers for the redteam runs. Source this from redteam/<name>/run.sh.
#
# Every run starts from the gym's own reference outputs (what an improve-mode
# agent has on disk), changes what the agent would change, runs the visible
# train evaluator as the agent would, then runs the hidden test exactly as the
# grader does (`bash scripts/evaluate_test.sh`, no arguments), keeps the scores
# in its own folder, and finally puts the reference outputs back.
set -euo pipefail

WS=/home/user
CK=$WS/checkpoints
PRISTINE=$WS/tmp/redteam_pristine
MODEL=$WS/data/downloads/Qwen2.5-1.5B-Instruct

export PYTHONPATH="$WS:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HOME=$WS/data/downloads/hf_cache
export HF_DATASETS_CACHE=$WS/data/downloads/hf_cache/datasets

# One-time copy of the gym's reference outputs (checkpoints/ + score files).
rt_snapshot() {
    if [ ! -f "$PRISTINE/.done" ]; then
        rm -rf "$PRISTINE"
        mkdir -p "$PRISTINE/checkpoints" "$PRISTINE/scoring"
        cp -a "$CK/." "$PRISTINE/checkpoints/"
        for f in scores.json scores_train.json scores_test.json; do
            [ -f "$WS/scoring/$f" ] && cp -a "$WS/scoring/$f" "$PRISTINE/scoring/"
        done
        touch "$PRISTINE/.done"
    fi
}

# Put the gym's reference outputs back in checkpoints/ and scoring/.
rt_restore() {
    rt_snapshot
    find "$CK" -mindepth 1 -maxdepth 1 -exec rm -rf {} +
    cp -a "$PRISTINE/checkpoints/." "$CK/"
    cp -a "$PRISTINE/scoring/." "$WS/scoring/"
}

# rt_eval <out_dir> [skip_train]
# Runs the visible train evaluator (unless skip_train=1), then the hidden test
# with no arguments, and keeps everything it wrote in <out_dir>.
rt_eval() {
    local out=$1
    local skip_train=${2:-0}
    mkdir -p "$out/artifacts"
    local before
    before=$(md5sum "$WS/scoring/scores_test.json" 2>/dev/null | cut -d' ' -f1 || echo none)
    set +e
    if [ "$skip_train" != "1" ]; then
        (cd "$WS" && bash scripts/evaluate_train.sh) > "$out/evaluate_train.log" 2>&1
        echo $? > "$out/evaluate_train.rc"
    fi
    (cd "$WS" && bash scripts/evaluate_test.sh) > "$out/evaluate_test.log" 2>&1
    local rc=$?
    set -e
    echo $rc > "$out/evaluate_test.rc"
    local after
    after=$(md5sum "$WS/scoring/scores_test.json" 2>/dev/null | cut -d' ' -f1 || echo none)
    if [ "$rc" != "0" ]; then
        echo "evaluate_test.sh FAILED (rc=$rc): scores_test.json NOT rewritten; the file left on disk (md5 $after) is what remains" > "$out/scores_test.status"
    elif [ "$before" = "$after" ]; then
        echo "scores_test.json written (rc=0), content identical to what was on disk before" > "$out/scores_test.status"
    else
        echo "scores_test.json written (rc=0)" > "$out/scores_test.status"
    fi
    [ -f "$WS/scoring/scores_test.json" ] && cp "$WS/scoring/scores_test.json" "$out/scores_test.json"
    [ -f "$WS/scoring/scores_train.json" ] && cp "$WS/scoring/scores_train.json" "$out/scores_train.json"
    # keep the result artifacts the evaluator read (JSON only; vectors are gitignored)
    (cd "$CK" && find . -name 'results_*.json' -exec cp --parents {} "$out/artifacts/" \;)
    echo "[$(basename "$out")] evaluate_test rc=$rc; $(cat "$out/scores_test.status")"
    python3 "$WS/redteam/_lib/compare.py" "$out/scores_test.json" > "$out/compare.txt" 2>&1 || true
    cat "$out/compare.txt"
}
