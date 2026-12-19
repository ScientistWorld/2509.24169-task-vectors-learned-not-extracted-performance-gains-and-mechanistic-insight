# Experiment Overview

This file is method-agnostic. It says what each scored experiment is meant to establish, not how any method works.

Both experiments score one submitted vector per (task, layer, position) site. Each vector is added to a frozen Qwen2.5-1.5B-Instruct running the bare zero-shot prompt. Scoring is exact-match accuracy of the model's own next token on SST-2 and TREC. The evaluator computes every number itself from the submitted vectors; it does not read self-reported results.

## last_token_layer_sweep (weight 0.5)

**Question:** can a single vector added at the final prompt token steer the model into doing the task, no matter how deep in the network it is added?

The paper's claim here is that a good task vector works at early, middle and late layers alike. Vectors read off from in-context hidden states, by contrast, help at best in a narrow band of layers.

**Sites:** layers 0, 7, 14 and 21 (of 28).

**Metrics:**
- `accuracy`: mean over both tasks and all four layers. This is the primary metric.
- `worst_layer_accuracy`: the weakest layer. It is a constraint metric, so that a method cannot buy average accuracy by giving up on one depth.

**Reference points (hidden test):**

| Entry | `accuracy` | `worst_layer_accuracy` |
|---|---|---|
| zero-shot | 38.0 | 38.0 |
| Vanilla TV (extracted) | 38.0 | 33.0 |
| reference | 81.1 | 76.2 |

For comparison, 8-shot in-context learning reaches 73.0 on average; it is reported as context and not ranked.

## position4_injection (weight 0.5)

**Question:** does the vector still work when it is added to an earlier token (index 4, inside the query) instead of the token the answer is read from? Any effect must then be carried forward by attention.

The paper's claim here is that extracted vectors collapse when moved off the last token, while a good vector keeps working.

**Site:** layer 14, token index 4.

**Metrics:**
- `accuracy`: mean over both tasks. This is the primary metric.
- `worst_task_accuracy`: the weaker task. It is a constraint metric, so that a method cannot score by fixing only the easy binary task.

**Reference points (hidden test):**

| Entry | `accuracy` | `worst_task_accuracy` |
|---|---|---|
| zero-shot | 38.0 | 0.0 |
| Vanilla TV | 38.0 | 0.0 |
| reference | 47.6 | 18.8 |

This experiment has the most headroom.

## Train and test slices

The same two experiments are computed on two slices:
- **Visible dev slice** (`scripts/evaluate_train.sh`): SST-2 validation and held-out TREC training questions.
- **Hidden test slice** (`scripts/evaluate_test.sh`): SST-2 test and TREC-10 test.

The two slices have comparable difficulty: the reference scores 77.3 / 49.5 on the dev slice and 81.1 / 47.6 on the test slice.
