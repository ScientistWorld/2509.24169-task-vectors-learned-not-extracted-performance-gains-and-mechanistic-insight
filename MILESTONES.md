# Reproduction Milestones

**Current: none**

## Progress Log

### [2026-05-22 12:13] - none
- Read the paper and identified the core method: train hidden-state task vectors directly with AdamW under residual-stream injection.
- Fixed the existing implementation to score task labels rather than full-vocabulary argmax and to inject at each example's final non-padding token.
- Reworked evaluation so `eval/` reads method artifacts and does not import `method/`.
- Fixed held-out splits for SST-2, Capital, and Antonym; no train/test prompt overlap in the planned run.
- Prepared a GPU job to train and evaluate mid-layer LTVs on Qwen2.5-1.5B-Instruct.
