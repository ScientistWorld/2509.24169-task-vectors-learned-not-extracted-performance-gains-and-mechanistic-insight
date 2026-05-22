# Scientist Constraints

These constraints define what future scientist agents must hold fixed so improvements reflect methodology rather than extra resources.

## Model

Use the fixed base model:

- **Qwen2.5-1.5B-Instruct**
- Loaded from `data/downloads/Qwen2.5-1.5B-Instruct/`
- Recreated by `scripts/download.sh`

Do not switch to a larger or different base model to improve scores. Model changes alter the difficulty and are not comparable to the reproduced baseline.

## Data

Use only data provided by this workspace:

- `data/sst2.json` for the default scored SST-2 benchmark
- `data/downloads/trec/` for the optional TREC question-classification extension
- Synthetic exploratory tasks exposed by `data/loaders.py` when explicitly running those diagnostics

Do not add external training data, data augmentation, or replacement test sets for scored comparisons. The test split must not be used for training, validation, model selection, or prompt selection.

## Output Contract

Methods must write compatible result artifacts under the evaluation input directory. The reusable evaluators read JSON artifacts and do not import the method implementation.

For the current artifact schema, each method result should provide:

- dataset name
- evaluated configuration identifiers
- zero-shot accuracy for the same configuration
- submitted-method accuracy
- improvement over zero-shot
- task-specific trainable parameter count

## Evaluation Protocol

- Keep base model weights fixed.
- Use the provided train/test split.
- Report exact-match accuracy on the evaluation split.
- Report task-specific trainable parameter count.
- Run `scripts/evaluate.sh` for the main score.
- Run `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` for visible and held-out scoring.

## Out of Bounds

- Full-model fine-tuning for the scored comparison.
- Changing the base model.
- Using additional labeled data for the scored task.
- Hardcoding labels, predictions, or paper-reported values into outputs.
- Editing `eval/` to advantage one submitted method.
