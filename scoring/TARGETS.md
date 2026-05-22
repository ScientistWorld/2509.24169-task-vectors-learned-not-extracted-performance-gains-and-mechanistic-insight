# Evaluation Targets

## Primary: ltv_accuracy

**What**: Task accuracy (exact-match label prediction) when using the trained LTV injected at the mid-layer of zero-shot prompts.

**Metric**: accuracy (higher is better)
- For classification: predicted label must match ground truth label exactly
- Measured on the test split of each dataset

**Paper target**: LTV achieves ~80%+ accuracy on SST-2, significantly above zero-shot (~50-60%) and comparable to ICL (~80%)

## Primary: zero_shot_baseline

**What**: Zero-shot accuracy (no TV injection, standard prompting).

**Metric**: accuracy (higher is better)
- This establishes the floor for improvement

## Constraint: improvement_over_zero_shot

**What**: LTV must improve over the zero-shot baseline by a meaningful margin.

**Metric**: ltv_accuracy - zero_shot_accuracy (higher is better)
- The core claim of the paper is that LTVs significantly outperform zero-shot

## Ablation: layer_flexibility

**What**: LTV should work at various injection layers, not just early ones.

**Metric**: accuracy at different injection layers
- Compare accuracy at early (layer 0-7), mid (layer 8-20), and late (layer 21-27) positions

## Experiments

### 1. ltv_layer_sweeping_llama31_8b

Compare the scaled LTV reproduction vs zero-shot on SST-2, Antonym, Capital datasets.
- **Primary metric**: accuracy
- **Expected**: LTV significantly outperforms zero-shot on all datasets
