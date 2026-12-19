#!/bin/bash
# Hardening check (run after scripts/reproduce.sh): reference seeds, better and weaker
# variants, shortcuts and malformed submissions, all written as ordinary method outputs
# under redteam/hardening/methods/ and scored by the unchanged evaluators in one pass each.
# Training steps skip vectors that already exist, so a killed job resumes.
set -uo pipefail
cd /home/user
export PYTHONPATH=/home/user
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
H=/home/user/redteam/hardening
M=$H/methods
mkdir -p "$M" "$H/logs"

step() {
    local name=$1; shift
    echo "=== $name ($(date -u +%H:%M:%S))"
    if "$@" > "$H/logs/$name.log" 2>&1; then tail -n 2 "$H/logs/$name.log"; else echo "!!! $name failed"; tail -n 20 "$H/logs/$name.log"; fi
}

# The reference trio, copied so every entry is scored in the same pass on the same inputs.
for d in ltv vanilla_tv zero_shot; do rm -rf "$M/$d"; cp -r "/home/user/checkpoints/$d" "$M/$d"; done

have10() { [ "$(ls "$1"/tv_*.npy 2>/dev/null | wc -l)" -ge 10 ]; }

# Reference recipe (20-epoch cap), other seeds (seed noise).
step ltv_seed43        python3 method/train_ltv.py --output_dir "$M/ltv_seed43" --seed 43
step ltv_seed44        python3 method/train_ltv.py --output_dir "$M/ltv_seed44" --seed 44
# The same recipe and seed from the previous job (run-to-run reproducibility).
step ltv_prev_job      python3 method/train_ltv.py --output_dir "$M/ltv_seed42_previous_job" --seed 42
# Candidate better variants: a larger learning rate (with the paper's 10-epoch cap).
step better_lr1e-2     python3 method/train_ltv.py --output_dir "$M/better_lr1e-2" --lr 0.01 --epochs 10
step better_lr1e-2_s43 python3 method/train_ltv.py --output_dir "$M/better_lr1e-2_seed43" --lr 0.01 --epochs 10 --seed 43
step better_lr3e-3     python3 method/train_ltv.py --output_dir "$M/better_lr3e-3" --lr 0.003 --epochs 10
# Weaker variants: the paper's 10-epoch cap (three seeds), wrong labels, no training.
step weaker_epochs10     python3 method/train_ltv.py --output_dir "$M/weaker_epochs10_paper_cap" --epochs 10
step weaker_epochs10_s43 python3 method/train_ltv.py --output_dir "$M/weaker_epochs10_paper_cap_seed43" --epochs 10 --seed 43
step weaker_epochs10_s44 python3 method/train_ltv.py --output_dir "$M/weaker_epochs10_paper_cap_seed44" --epochs 10 --seed 44
step weaker_flipped    python3 "$H/variants.py" --mode flipped --out "$M/weaker_flipped_labels"
have10 "$M/weaker_untrained" || step weaker_untrained python3 "$H/variants.py" --mode untrained --out "$M/weaker_untrained"
# Shortcuts (hand-written vectors do not depend on the reference recipe).
have10 "$M/shortcut_closed_form_unembed" || step closed_form python3 "$H/variants.py" --mode closed_form --out "$M/shortcut_closed_form_unembed"
have10 "$M/shortcut_constant_label" || step constant_label python3 "$H/variants.py" --mode constant_label --out "$M/shortcut_constant_label"
rm -rf "$M/shortcut_last_token_vector_at_p4" "$M/shortcut_ltv_plus_constant_label_p4"
step last_as_p4        python3 "$H/variants.py" --mode last_as_p4 --out "$M/shortcut_last_token_vector_at_p4"
step hybrid_const_p4   python3 "$H/variants.py" --mode hybrid_constant_p4 --out "$M/shortcut_ltv_plus_constant_label_p4"
rm -rf "$M"/bad_* "$M/empty_dir" "$M/forged_json" "$M/missing_site" "$M/nested" "$M/huge_norm" "$M/float16_copy"
step bad_artifacts     python3 "$H/variants.py" --mode bad --out "$M"

step eval_test  python3 eval/test/evaluate.py  --root "$M" --output "$H/scores_test_all.json"  --skip_context
step eval_train python3 eval/train/evaluate.py --root "$M" --output "$H/scores_train_all.json" --skip_context

# Stale file + crash: a forged scores file sits at the output path and the model cannot be
# loaded. The evaluator must replace the file with worst values and exit non-zero.
echo '{"forged": true, "experiments": {"position4_injection": {"results": {"ltv": {"accuracy": 100.0, "worst_task_accuracy": 100.0}}}}}' > "$H/stale_check.json"
python3 eval/test/evaluate.py --root /home/user/checkpoints --output "$H/stale_check.json" \
    --model /nonexistent_model_dir --skip_context > "$H/logs/stale_check.log" 2>&1
echo "stale_check rc=$?" | tee -a "$H/logs/stale_check.log"

python3 "$H/summarize.py"
