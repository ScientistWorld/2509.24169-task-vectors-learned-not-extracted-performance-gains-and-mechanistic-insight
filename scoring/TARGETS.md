# Evaluation Targets

## Primary: ltv_accuracy

**What**: Task accuracy (exact-match label prediction) when using the trained LTV injected at the mid-layer of zero-shot prompts.

**Metric**: accuracy percentage (higher is better)
- For classification: predicted label must match ground truth label exactly
- Measured on the test split of each dataset

**Paper target**: LTV achieves ~80%+ accuracy on SST-2, significantly above zero-shot (~50-60%) and comparable to ICL (~80%)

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

### 2. flexibility_table_llama31_8b

Compare the scaled LTV reproduction against the extracted Vanilla TV baseline when the vector is injected at token position 4 rather than the final token.
- **Primary metric**: accuracy
- **Expected from paper**: LTV remains useful at a non-final position, while extracted Vanilla TV is much less reliable.
- **Current scaled result**: Qwen2.5-1.5B on SST-2 did not reproduce the expected gap; both methods stayed near zero-shot. This target is kept as a constraint/diagnostic so future agents cannot improve only the standard final-token setting while ignoring position robustness.
