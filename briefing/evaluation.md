# Evaluation

This file defines how methods are scored. It intentionally avoids describing any particular solution strategy.

## Metrics

- **Dataset-average accuracy**: Exact-match accuracy of predicted labels, averaged across the scored task/configuration artifacts. Higher is better.
- **Accuracy gain over zero-shot**: Difference between a submitted method's accuracy and the zero-shot baseline on the same examples and configuration. Higher is better.
- **Trainable parameter count**: Number of task-specific trainable parameters used to produce the behavior being scored. Lower is better when accuracy is held fixed.
- **Generation rating**: For behavior-generation tasks, evaluator rating on the task-specific preference scale. Higher is better. This is documented for paper context but is not part of the current reproduced score.

No scored metric depends on wall-clock runtime.

## Baselines

The benchmark records:

- **Zero-shot**: The frozen model answers the prompt without task-specific adaptation.
- **Prior compact-adaptation baselines**: Paper baselines that use the same frozen model and task format.
- **Submitted method**: Any future method that writes compatible result artifacts under the evaluation input directory.

## Current Scored Experiment

The packaged score uses a scaled SST-2 setting with a fixed Qwen2.5-1.5B-Instruct base model. A method is scored from JSON artifacts containing per-configuration zero-shot and adapted accuracies. The top-level evaluator reads those artifacts and writes `scoring/scores.json`.

The visible train slice and held-out test slice use the same artifact contract:

- `scripts/evaluate_train.sh` scores the visible development artifacts and writes `scoring/scores_train.json`.
- `scripts/evaluate_test.sh` scores held-out artifacts with the same method identifiers and writes `scoring/scores_test.json`.

Both slices are lightweight artifact evaluations. They do not train models or import solution code.

## Evaluation Protocol

1. Use only the fixed datasets and splits provided by `data/`.
2. Keep the base model weights fixed.
3. Produce result JSON files under the artifact directory, typically `checkpoints/`.
4. Run `scripts/evaluate.sh` for the main score.
5. Run `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` for the benchmark train/test split.
6. Compare methods using the metrics and coefficients in `scoring/reference.json`.
