# Evaluation Targets

## Primary: ltv_accuracy

**What**: Task accuracy (exact-match label prediction) when using the trained LTV injected at the mid-layer of zero-shot prompts.

**Metric**: accuracy percentage (higher is better)
- For classification: predicted label must match ground truth label exactly
- Measured on the test split of each dataset

**Paper target**: The paper reports seven-task average LTV accuracy of 83.49% for the baseline `P={-1}, L={16}` setting on Llama3.1-8B, versus 37.80% Vanilla TV and 37.30% FV. This scaled gym uses SST-2 on Qwen2.5-1.5B-Instruct as the validated default target, so absolute numbers are not directly comparable to the paper's seven-task Llama3.1-8B average.

## Primary: zero_shot_baseline

**What**: Zero-shot accuracy (no TV injection, standard prompting).

**Metric**: accuracy percentage (higher is better)
- This establishes the floor for improvement

## Constraint: improvement_over_zero_shot

**What**: LTV must improve over the zero-shot baseline by a meaningful margin.

**Metric**: ltv_accuracy - zero_shot_accuracy in percentage points (higher is better)
- The core claim of the paper is that LTVs significantly outperform zero-shot

## Constraint: trainable_param_count

**What**: Number of trained parameters used to obtain the task behavior.

**Metric**: trainable vector parameter count (lower is better, holding accuracy fixed)
- The paper emphasizes that the learned task vector trains exactly one hidden-size vector in the basic setting.
- In this scaled gym, the fixed Qwen2.5-1.5B hidden size gives 1,536 trained vector parameters for one layer and one position.

## Experiments

### 1. ltv_layer_sweeping_llama31_8b

Compare the scaled LTV reproduction vs zero-shot on the validated SST-2 setting.
- **Primary metric**: accuracy
- **Expected**: LTV significantly outperforms zero-shot while training only one hidden-size vector
- **Negative exploration**: Antonym and Capital substitutes were run separately, but did not improve over zero-shot and are not the default optimization target.
- **Diagnostic output**: `scoring/scores.json` may include `per_layer_sst2` with early, middle, and late layer results. This supports layer-flexibility analysis, but it is not a separate scored experiment because the paper does not report the same Qwen2.5/SST-2 layer grid.

## Diagnostics

Position-4 SST-2 artifacts are retained under `per_dataset_pos4` and `per_dataset_vanilla_tv_pos4` as diagnostics, not scored experiments. They are excluded from `experiments` because the paper's Table 1 value is a non-comparable multi-setting average and repository validation requires scored experiment keys to match `reference.json`.
