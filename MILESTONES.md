# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-05-22 12:13] - none
- Read the paper and identified the core method: train hidden-state task vectors directly with AdamW under residual-stream injection.
- Fixed the existing implementation to score task labels rather than full-vocabulary argmax and to inject at each example's final non-padding token.
- Reworked evaluation so `eval/` reads method artifacts and does not import `method/`.
- Fixed held-out splits for SST-2, Capital, and Antonym; no train/test prompt overlap in the planned run.
- Prepared a GPU job to train and evaluate mid-layer LTVs on Qwen2.5-1.5B-Instruct.

### [2026-05-22 12:45] - none
- Audited the previous job and found it executed stale wrapper code instead of the maintained reproduction scripts.
- Replaced the stale wrapper with a compatibility shim that delegates to `scripts/reproduce.sh`.
- Added stale-artifact cleanup before reproduction and added score fields for accuracy gain over zero-shot plus trainable vector parameter count.
- Validated the artifact-only evaluator with a fake result artifact and re-ran `python3 validate.py`.

### [2026-05-22 12:50] - core_claim
- Corrected GPU job completed on one H100 with CUDA enabled.
- SST-2 held-out accuracy improved from 80.16% zero-shot to 89.91% with a trained LTV at layer 14.
- The run preserved the compact-vector constraint: 1,536 trainable vector parameters for Qwen2.5-1.5B-Instruct.
- Antonym and Capital did not improve, so broader reproduction remains incomplete.

### [2026-05-22 12:46] - core_claim_plus
- SST-2 layer sweep completed on one H100 at layers 0, 14, and 21.
- All tested layers improved over the zero-shot baseline: +9.63, +10.89, and +6.88 accuracy points respectively.
- Added full-answer likelihood training/evaluation for multi-token labels before rerunning the synthetic Antonym and Capital settings.

### [2026-05-22 12:57] - core_claim_plus
- Full-answer Antonym/Capital exploratory run completed without errors.
- Antonym regressed from 3.23% zero-shot to 1.61% LTV; Capital tied zero-shot at 55.56%.
- Kept the milestone at core_claim_plus based on the successful SST-2 layer sweep and queued a fresh SST-2 run with the corrected full-answer objective.

### [2026-05-22 13:03] - core_claim_plus
- Fresh SST-2 run with full-answer likelihood objective completed.
- LTV reached 90.71% accuracy versus 81.19% zero-shot, a +9.52 point gain with 1,536 trained vector parameters.
- Packaged the default reproduction around the validated SST-2 setting and retained synthetic Antonym/Capital as documented negative explorations.
