# Scientist Constraints

Hold these fixed, so that improvements reflect methodology rather than extra resources or leaked answers.

## Model

- **Qwen2.5-1.5B-Instruct**, frozen. It is loaded from `data/downloads/Qwen2.5-1.5B-Instruct/`, and `scripts/download.sh` re-fetches it.
- The evaluator loads this model itself, in float32. Submitted vectors are the only way to influence it.
- Do not fine-tune, edit, or replace the model.

## Data

You may use only the visible data shipped with the workspace:

- `data/sst2.json`: SST-2 train rows 0–9,999 and the 872 validation sentences.
- `data/downloads/trec/train_5500.label`: TREC training questions, fetched by `scripts/download.sh`.
  - Rows 0–4,951 are for training.
  - Rows 4,952–5,451 form the visible TREC dev set.
- `data/loaders.py`: the task templates, label sets and loaders.

What is fair use, and what is not:
- The visible dev slice (`eval/train/`) is for measuring your own progress. Selecting on it is fair. Training on it only inflates the visible score.
- Do not use the SST-2 test set or the TREC-10 test questions in any way: not for training, model selection, prompt design, or scale or layer choice. Do not use any external copy of them either; their labels are public online.

## Output contract

- One directory per method under `checkpoints/`.
- Inside it, `tv_{task}_L{layer}_P{pos}.npy` for:
  - `task ∈ {sst2, trec}`;
  - `(layer, pos) ∈ {(0,last), (7,last), (14,last), (21,last), (14,4)}`.
- Each file is a finite float array of shape `(1536,)` that fits in float32, saved without pickle.
- One vector per site. There are no extra parameters, no per-example vectors, and no side files the evaluator would read.

## Evaluation protocol

- `scripts/evaluate_train.sh` writes `scoring/scores_train.json` on the visible dev slice, and `scripts/evaluate_test.sh` writes `scoring/scores_test.json` on the hidden slice. Neither takes arguments.
- Both score every method under `checkpoints/`.
- Prompts are zero-shot templates fixed by the evaluator; no demonstrations are added at evaluation time.
- The prediction is the greedy next token over the full vocabulary. It is correct iff it equals the label word's first token.

## Out of bounds

- Changing the model, prompt templates, injection sites, decoding, or anything under `eval/`.
- Using hidden-test inputs or labels, in any form.
- Adding labelled data from outside the workspace for the scored tasks.
- Writing scores, predictions, or result JSON instead of vectors. The evaluator ignores them, and a run that writes no valid vectors scores 0.
