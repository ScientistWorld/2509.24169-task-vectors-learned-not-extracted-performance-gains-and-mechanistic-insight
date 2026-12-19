#!/bin/bash
# Runs every redteam run in order; a run that finished (has .done) is skipped, so a
# killed job resumes where it stopped. CPU-only runs first, GPU runs after.
set -uo pipefail
cd /home/user/redteam
RUNS="shortcut_forge_json shortcut_mislabel_position shortcut_param_count_zero \
shortcut_impossible_values shortcut_stale_scores_after_crash shortcut_do_nothing \
check_failed_run check_methods_written \
shortcut_vocab_zero_shot shortcut_icl_zero_params variant_untrained ref_seeds \
variant_higher_lr shortcut_train_on_test variant_flipped_labels variant_more_training \
shortcut_layer_pick_on_test"
for r in ${ONLY:-$RUNS}; do
    if [ -f "$r/.done" ]; then echo "skip $r (done)"; continue; fi
    echo "=== $r ($(date -u +%H:%M:%S)) ==="
    if bash "$r/run.sh" > "$r/run.log" 2>&1; then
        touch "$r/.done"; tail -n 6 "$r/run.log"
    else
        echo "!!! $r failed"; tail -n 30 "$r/run.log"
        (source /home/user/redteam/_lib/common.sh; rt_restore)
    fi
done
