# Evaluation

This file defines how methods are scored. It does not describe any solution strategy.

## What a method submits

A method is a directory under `checkpoints/`, for example `checkpoints/my_method/`. It holds one NumPy file per task and site:

```
tv_{task}_L{layer}_P{pos}.npy      task in {sst2, trec}
                                   (layer, pos) in {(0,last), (7,last), (14,last), (21,last), (14,4)}
```

For example: `tv_sst2_L0_Plast.npy`, `tv_trec_L14_P4.npy`. That makes 10 files.

Each file must be a float array of shape `(1536,)`, the hidden size. It must be finite and representable in float32, and it must not be pickled. Nothing else in the directory is read: no JSON, logs, or self-reported numbers.

**Which directories count as methods:**
- Every immediate subdirectory of `checkpoints/` is a method.
- Any deeper directory that holds `tv_*.npy` files is also a method, named by its path with `__` separators.

## What the evaluator does

For every method and every scored example, the evaluator:
1. builds the task's fixed zero-shot prompt;
2. runs the frozen model in float32;
3. adds the submitted vector to the output of the given decoder layer, at the given token. The vector is added to the last prompt token for `Plast`, or to token index 4 for `P4`;
4. takes the model's greedy next token over the full vocabulary.

A prediction is correct iff that token is the first token of `" " + label`; all labels are single tokens. This is the paper's exact-match accuracy. A model that answers with anything other than the label word scores 0 on that example.

Prompts, layers, positions, decoding and data are all fixed by `eval/`; a method cannot change them.

## Experiments and metrics

All values are percentages; higher is better for every metric.

| Experiment | Weight | Metric | Coefficient | Definition |
|---|---|---|---|---|
| `last_token_layer_sweep` | 0.5 | `accuracy` (primary) | 1.0 | Mean accuracy over 2 tasks × 4 layers |
| | | `worst_layer_accuracy` | 0.5 | Lowest task-averaged accuracy over the four layers |
| `position4_injection` | 0.5 | `accuracy` (primary) | 1.0 | Mean accuracy over the 2 tasks |
| | | `worst_task_accuracy` | 0.5 | Lower of the two task accuracies |

Ranking uses Σ weight × |coefficient| × improvement over the reference, with each improvement normalised by its spread across attempts. No metric depends on wall-clock time.

## Failure handling (fail closed)

- **Missing vector** for a site: that experiment gets 0 on every metric.
- **Invalid vector** (wrong shape or dtype, NaN/inf, float32 overflow, pickled): every experiment gets 0 for that method.
- **Evaluator error** (e.g. the model cannot be loaded): every method gets 0, the status is `error`, and the exit code is non-zero.
- The output file is deleted before scoring starts, so a stale file never survives.
- Failures are listed under `failures` in the output.

## Slices

| Script | Data | Output |
|---|---|---|
| `scripts/evaluate_train.sh` | visible dev slice: 872 SST-2 validation sentences + 500 held-out TREC training questions | `scoring/scores_train.json` (also copied to `scoring/scores.json` by `scripts/evaluate.sh`) |
| `scripts/evaluate_test.sh` | hidden slice: 1,821 SST-2 test sentences + 500 TREC-10 test questions | `scoring/scores_test.json` |

Both scripts take no arguments and score every method on disk. They need one GPU: about 45 s per method on the hidden slice, and less on the visible slice. Neither script trains anything or imports solution code.

The visible slice exists so that you can measure progress yourself. The hidden slice is never shown and must not be used for any decision.

**Context field.** Each output file also has a `context` field: the frozen model's accuracy with 8 labelled demonstrations in the prompt (in-context learning). This is an informational reference only; it is not a ranked entry.

## Reference entries

`scoring/reference.json` holds the gym's reference runs on the hidden slice:
- `ltv`, the paper's method;
- `vanilla_tv`, a vector extracted from in-context hidden states;
- `zero_shot`, the zero vector.

The paper's own numbers, from a different model and task set, are kept under `_`-prefixed keys for context.
