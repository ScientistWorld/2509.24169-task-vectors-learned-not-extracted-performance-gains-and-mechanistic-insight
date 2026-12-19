# Evaluation Targets

All metrics are exact-match accuracies (%) computed by the evaluator on the hidden test slice from submitted vectors. Higher is better for all of them. The reference values are the gym's `ltv` entry in `scoring/scores_test.json`.

## Primary (benefit) metrics

### `last_token_layer_sweep.accuracy`
- **What it is:** mean accuracy over SST-2 and TREC, with the vector at layers 0, 7, 14 and 21 on the final prompt token.
- **Weight and coefficient:** weight 0.5, coefficient 1.0.
- **Reference:** 81.09. Zero-shot scores 38.00 and Vanilla TV 38.04.
- **Target:** higher. The ceiling is 100, and the per-task cells are far from it: TREC scores 63.8 to 78.4.

### `position4_injection.accuracy`
- **What it is:** mean accuracy over the two tasks, with the vector at layer 14 on token index 4.
- **Weight and coefficient:** weight 0.5, coefficient 1.0.
- **Reference:** 47.62. Zero-shot scores 38.00 and Vanilla TV 37.95.
- **Target:** higher. This metric has the most headroom.

## Constraint metrics (ranked; they protect against one-sided gains)

### `last_token_layer_sweep.worst_layer_accuracy`
- **What it is:** the lowest task-averaged accuracy over the four layers.
- **Coefficient:** 0.5.
- **Reference:** 76.19.
- **Why it exists:** it guards against methods that do well on average but fail at one depth, which is typically a late layer.

### `position4_injection.worst_task_accuracy`
- **What it is:** the lower of the two task accuracies.
- **Coefficient:** 0.5.
- **Reference:** 18.80.
- **Why it exists:** it guards against methods that only push the easy binary task, or that collapse every answer onto one label.

## Hard constraints (gates, enforced by the evaluator)

These are not ranked. Breaking any of them scores 0 on every metric of the affected experiments.

- **Artifact budget:** exactly one float vector of shape `(1536,)` (the hidden size) per (task, layer, position) site. It must be finite and must fit in float32.
- **Fixed inference:** the model is frozen. The evaluator fixes the prompt template (zero-shot, no demonstrations), the injection layer and position, and greedy decoding over the full vocabulary.
- **All sites required:** a missing site fails its experiment.

## Expected improvement and noise

- **Seed spread of the reference recipe** (3 seeds, hidden test), as standard deviations:
  - layer sweep: 0.6 for accuracy, 1.6 for the worst layer;
  - position 4: 2.4 for accuracy, 2.6 for the worst task.
- **Real headroom:** improvements of several points on the sweep and 10+ points at position 4 are possible within the contract.
