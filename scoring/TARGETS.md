# Evaluation Targets

## Primary: dataset_avg_accuracy

**What**: Exact-match task accuracy averaged across the scored artifacts for a method.

**Metric**: percentage accuracy. Higher is better.

**Current target**: Improve on the reproduced SST-2 baseline score while keeping the model, data, and artifact format fixed. The paper reports higher-coverage seven-task averages on larger models; this gym uses a smaller validated setting, so absolute values should be interpreted as scaled reproduction results.

## Benefit: accuracy_gain_over_zero_shot

**What**: Accuracy improvement over the zero-shot baseline on the same examples and configuration.

**Metric**: percentage-point gain. Higher is better.

**Purpose**: Prevents methods from receiving credit simply because the base model is already strong. A useful task adaptation should add value beyond zero-shot prompting.

## Constraint: trainable_param_count

**What**: Number of task-specific trainable parameters required by the submitted adaptation.

**Metric**: parameter count. Lower is better when accuracy is comparable.

**Purpose**: Keeps the benchmark focused on compact adaptation rather than full fine-tuning or large task-specific models.

## Scored Experiment

### ltv_layer_sweeping_llama31_8b

The experiment compares submitted compact-adaptation artifacts against zero-shot and prior compact baselines on the validated SST-2 setting.

- **Primary metric**: `dataset_avg_accuracy`
- **Benefit metric**: `accuracy_gain_over_zero_shot`
- **Constraint metric**: `trainable_param_count`
- **Expected improvement**: higher accuracy and higher gain over zero-shot without a large task-specific parameter increase

## Diagnostics

The evaluator may include non-scored diagnostic sections for individual configurations. These help interpret behavior but do not define separate optimization targets unless they appear under `experiments`.
