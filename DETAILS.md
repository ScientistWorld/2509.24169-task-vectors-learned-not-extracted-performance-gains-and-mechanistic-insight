# Overview

- **Paper ID:** 2509.24169
- **Title:** Task Vectors, Learned Not Extracted: Performance Gains and Mechanistic Insights
- **Domain:** NLP / LLM Interpretability
- **TL;DR:** Proposes directly training task vectors via gradient descent (LTVs) for steering LLMs, achieving better accuracy and flexibility than prior extraction-based methods, and provides mechanistic analysis of how task vectors propagate through Transformer layers.

## Short Summary

Large Language Models perform in-context learning (ICL) by compressing task demonstrations into internal "task vectors" (TVs). Prior work extracts TVs from ICL hidden states, which is suboptimal. This paper proposes **Learned Task Vectors (LTVs)** — directly training a TV via gradient descent to maximize label prediction accuracy. LTVs outperform extracted TVs (Vanilla TV, Function Vectors) and match/exceed ICL performance across diverse layers, positions, and task types. The paper further provides mechanistic insights: TVs operate through attention-head OV circuits, with a small subset of "key heads" driving the effect, and TV propagation is largely linear (rotation at early layers, scaling at late layers).

## Key Results

- **Llama3.1-8B, 7-task average accuracy**: LTV achieves ~83% at baseline injection (P={-1}, L={16}), significantly outperforming Vanilla TV (37.8%) and FV (37.3%)
- **Flexibility**: LTVs work at arbitrary positions (P={4}: 78.4%), multiple positions (P={-5,...,-1}: 82.4%), multiple layers (L={0,4,8,...}: 86.4%), and even with ICL prompts (84.6%)
- **Late-layer injection**: LTVs maintain nontrivial performance at late layers where extracted TVs degrade severely
- **Generation task (Myopic)**: LTV surpasses ICL, while Vanilla TV and FV fail to match ICL
- **Mechanistic insight**: OV-circuit reconstruction recovers most TV effect; key heads identified by saliency ablation; linear transformation captures TV propagation

## This Gym's Scaled Setting

Qwen2.5-1.5B-Instruct (frozen), SST-2 + TREC. Scored settings:
- the last-token layer sweep (layers 0/7/14/21);
- injection at token index 4, layer 14.

Exact-match accuracy is measured on a hidden test slice that the evaluator scores itself from submitted vectors.

Hidden-test reference results:

| Entry | Layer sweep | Position 4 | Note |
|---|---|---|---|
| LTV | 81.1 | 47.6 | |
| Vanilla TV | 38.0 | 38.0 | |
| zero-shot | 38.0 | 38.0 | |
| 8-shot ICL | — | — | 73.0 (informational; mean of SST-2 93.6 and TREC 52.4) |

See `HARDENING.md` for the checks behind these numbers.

---

# Problem Definition

## Research Question

A frozen large language model can often do a task when it sees demonstrations in its prompt (in-context learning), but it usually fails when it gets only the bare query. The benchmark asks:

**Can a single small vector, added to the frozen model's hidden state at a prescribed layer and token position, make the model answer a task correctly from the bare (zero-shot) prompt?**

The vector is the only task-specific artifact. Model weights, prompt text, and decoding stay fixed. A method may use labelled training data from the task in any way to produce the vector. At evaluation time the model sees only the zero-shot prompt plus the vector, and it must produce the label word as its own next token.

## Why It Matters

- Task demonstrations are long. A d-dimensional vector that replaces them is a very cheap task adapter, with one hidden state's worth of parameters.
- The vector must work wherever it is placed: early, middle, or late layers, and on the final prompt token or an earlier one. This tests whether task information can be injected into the residual stream in a way the rest of the network actually uses.
- Comparing ways of obtaining such vectors shows how task behaviour is represented and propagated inside a transformer.

## Setting

- **Model:** Qwen2.5-1.5B-Instruct, frozen (28 layers, hidden size 1536).
- **Tasks:**
  - SST-2 sentiment (labels `negative` / `positive`);
  - TREC coarse question type (`abbreviation`, `entity`, `description`, `human`, `location`, `number`).
- **Prompts** (fixed by the evaluator):
  - SST-2: `"{text} Sentiment:"`
  - TREC: `"Question: {text} Type:"`
- **Injection sites:** for each task, one vector per site.
  - After layers 0, 7, 14 and 21 at the final prompt token.
  - After layer 14 at token index 4 (0-based), which is in the middle of the query rather than at its end.

## Success Criteria

A successful method:

1. Raises exact-match accuracy far above the zero-shot model at every scored site, including the late layer and the non-final position.
2. Does so on both tasks; a method that is good on one task and useless on the other is penalised.
3. Stays inside the contract: one float vector of the hidden size per (task, layer, position) site, the frozen model, and the evaluator's own prompt and decoding.

---

# Paper's Method

How the paper approaches the problem, i.e. the paper's core contributions.

## Key Contribution

The paper proposes **Learned Task Vectors (LTVs)** — directly training task vectors via gradient descent optimization, rather than extracting them from ICL hidden states. This eliminates dependence on the quality of ICL representations and enables training TVs that work at arbitrary layers and positions.

## Approach

### Core Algorithm: Training LTVs

The LTV θ is trained by minimizing the negative log-likelihood of the correct label given the zero-shot query with TV injection:

```
- log p(y_q | x_q, θ, L, P)
```

Where:
- θ is the learned task vector (a vector in the model's hidden dimension d)
- L is the set of layer indices where θ is injected
- P is the set of token positions where θ is injected

**Training details** (Appendix B):
- Optimizer: AdamW, lr=0.001, weight_decay=0.01
- Epochs: up to 10, each on 100 examples sampled from the train part, with early stopping (patience=2) on validation performance, keeping the best-validation vector
- Training split: first N examples of the task's train set (N = evaluation-set size), split 60/40 into train/val
- The TV is initialized randomly and optimized from scratch; the model stays frozen

**Implementation in this gym** (`method/ltv.py`, `method/train_ltv.py`; details the paper leaves open):
- one update per sampled example (batch size 1, i.e. 100 updates per epoch)
- validation performance = exact-match accuracy, ties broken by lower validation loss
- init N(0, 0.02^2), gradient-norm clipping 1.0, float32 frozen model
- N = 872 SST-2 train rows and 500 TREC train rows (the sizes of the visible dev sets)
- **epoch cap 20 instead of 10** (setup scale, not procedure): with the 1.5B model, 8 of the
  10 sites were still improving on validation when they hit the 10-epoch cap, so early stopping
  never ran there. `--epochs 10` restores the paper's cap (it scores lower, see `HARDENING.md`).

### Injection

At each injection layer l in L and position p in P:
```
h_p^l := h_p^l + θ
```
The modified hidden state propagates through subsequent layers to influence predictions.

### Baselines Compared

1. **Vanilla TV**: θ = h_{N, ICL}^l - h_N^l (difference between ICL and zero-shot last-token hidden states)
2. **Function Vector (FV)**: θ = Σ_{(l,k)∈I} a_{N,k,ICL}^l (sum of selected attention head outputs)
3. **Zero-shot**: No TV injection, standard prompting
4. **ICL**: Standard k-shot in-context demonstrations

In this gym: Vanilla TV (`baseline/vanilla_tv.py`, mean over 64 training queries of the 8-shot minus
zero-shot last-token state; the layer-14 vector is reused at position 4) and zero-shot (zero vectors,
`baseline/zero_shot.py`) are scored entries; 8-shot ICL is reported by the evaluator as context.
FV is not implemented.

## Main Claims

### Primary Claims
1. LTVs consistently outperform extracted TVs (Vanilla TV, FV) at all layers
2. LTVs match or exceed ICL performance, especially at early/middle layers
3. LTVs work at arbitrary layers, positions, and even with ICL prompts (flexibility)
4. LTVs serve as effective parameter-efficient fine-tuning (only d parameters)

### Secondary Claims (Mechanistic)
5. TVs interact with models primarily through attention-head OV circuits
6. Key heads (top 10% by saliency) drive most of the TV effect
7. Key heads show weaker attention sinks and more focus on final positions
8. TV propagation through layers is largely linear: rotation (early layers) + scaling (late layers)

### Tertiary Claims
9. LTVs capture consistent task representations (intra-task clustering, inter-task separation)
10. Linear reconstruction of TV effects achieves comparable accuracy

---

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

---

# Reproduction Log

### Iteration 1: MiniMax-M2.7
- **Milestone**: `method_runs` | **Status**: error
- **Working time**: 19m | **GPU**: 0.1h
- **Jobs**: 10 total (5 completed, 5 failed)

<details>
<summary>Progress Log</summary>

### [2026-04-09] - method_runs
- **ROOT CAUSES**: (1) pypackages/torch/_C directory blocked torch._C; (2) pytorch_fresh/torch/_C became directory on compute nodes (not .so); (3) uv-installed torch (pytorch_installed2) also has _C/ directory in wheel
- **KEY FIX**: Downloaded PyTorch wheels directly (with internet), uv pip installed to pytorch_installed2/, removed _C/ from pytorch_installed2/torch/. All 11 packages self-contained.
- Fixed: removed `theta.train()` and `theta.eval()` calls (Parameter has no such methods)
- Fixed: evaluate.py main() handles args=None correctly
- Full LTV training pipeline ready: SST-2, Antonym, Capital at mid-layer (14) injection

### [2026-04-09 early] - method_runs
- Fixed gradient issue in multi-token label loss computation (was using `.item()` which broke gradients)
- Verified environment setup: PyTorch 2.5.1+cu121, transformers 5.5.0, datasets 4.8.4
- Qwen2.5-1.5B-Instruct model confirmed available (28 layers, hidden_size=1536)
- SST-2 (67349 train, val), Antonym (192), Capital (140) datasets available
- Updated run.sh with offline HuggingFace mode for compute nodes
- Submitted GPU job: training LTVs on SST-2, Antonym, Capital at mid-layer (14) injection

### [2026-04-06] - method_runs
- Implemented Learned Task Vector (LTV) training following the paper's method
- LTV is trained via AdamW optimization to minimize negative log-likelihood of correct labels
- Implemented injection mechanism using PyTorch forward hooks
- Implemented data loaders for SST-2 (parquet), Antonym, Capital (synthetic), TREC/SNLI/RTE (synthetic)
- Implemented zero-shot baseline evaluation
- Environment: Qwen2.5-1.5B-Instruct model available in shared/models
- SST-2 parquet files downloaded to /home/user/data/sst2/
- All code files created: method/ltv.py, method/baselines.py, method/train_ltv.py, data/loaders.py, eval/evaluate.py
- Key scripts: run.sh, method.sh, baseline.sh, evaluate.sh, reproduce.sh, download.sh

### [2026-04-06] - none
- Read the paper thoroughly
- Identified core contribution: LTV training via gradient descent for task vector injection
- Identified datasets, evaluation metrics, and experimental setup
- Set up environment (container.def, setup.sh)
- Created briefing files (problem.md, evaluation.md, method.md, overview.md)
- Created scoring/reference.json with paper's reported numbers

</details>

### Iteration 1: MiniMax-M2.7
- **Milestone**: `method_runs` | **Status**: done
- **GPU**: 0.1h
- **Jobs**: 11 total (5 completed, 6 failed)

<details>
<summary>Progress Log</summary>

### [2026-04-09] - method_runs
- **ROOT CAUSES**: (1) pypackages/torch/_C directory blocked torch._C; (2) pytorch_fresh/torch/_C became directory on compute nodes (not .so); (3) uv-installed torch (pytorch_installed2) also has _C/ directory in wheel
- **KEY FIX**: Downloaded PyTorch wheels directly (with internet), uv pip installed to pytorch_installed2/, removed _C/ from pytorch_installed2/torch/. All 11 packages self-contained.
- Fixed: removed `theta.train()` and `theta.eval()` calls (Parameter has no such methods)
- Fixed: evaluate.py main() handles args=None correctly
- Full LTV training pipeline ready: SST-2, Antonym, Capital at mid-layer (14) injection

### [2026-04-09 early] - method_runs
- Fixed gradient issue in multi-token label loss computation (was using `.item()` which broke gradients)
- Verified environment setup: PyTorch 2.5.1+cu121, transformers 5.5.0, datasets 4.8.4
- Qwen2.5-1.5B-Instruct model confirmed available (28 layers, hidden_size=1536)
- SST-2 (67349 train, val), Antonym (192), Capital (140) datasets available
- Updated run.sh with offline HuggingFace mode for compute nodes
- Submitted GPU job: training LTVs on SST-2, Antonym, Capital at mid-layer (14) injection

### [2026-04-06] - method_runs
- Implemented Learned Task Vector (LTV) training following the paper's method
- LTV is trained via AdamW optimization to minimize negative log-likelihood of correct labels
- Implemented injection mechanism using PyTorch forward hooks
- Implemented data loaders for SST-2 (parquet), Antonym, Capital (synthetic), TREC/SNLI/RTE (synthetic)
- Implemented zero-shot baseline evaluation
- Environment: Qwen2.5-1.5B-Instruct model available in shared/models
- SST-2 parquet files downloaded to /home/user/data/sst2/
- All code files created: method/ltv.py, method/baselines.py, method/train_ltv.py, data/loaders.py, eval/evaluate.py
- Key scripts: run.sh, method.sh, baseline.sh, evaluate.sh, reproduce.sh, download.sh

### [2026-04-06] - none
- Read the paper thoroughly
- Identified core contribution: LTV training via gradient descent for task vector injection
- Identified datasets, evaluation metrics, and experimental setup
- Set up environment (container.def, setup.sh)
- Created briefing files (problem.md, evaluation.md, method.md, overview.md)
- Created scoring/reference.json with paper's reported numbers

</details>

### Iteration 1: MiniMax-M2.7
- **Milestone**: `method_runs` | **Status**: done
- **GPU**: 0.1h
- **Jobs**: 11 total (5 completed, 6 failed)

<details>
<summary>Progress Log</summary>

### [2026-04-09] - method_runs
- **ROOT CAUSES**: (1) pypackages/torch/_C directory blocked torch._C; (2) pytorch_fresh/torch/_C became directory on compute nodes (not .so); (3) uv-installed torch (pytorch_installed2) also has _C/ directory in wheel
- **KEY FIX**: Downloaded PyTorch wheels directly (with internet), uv pip installed to pytorch_installed2/, removed _C/ from pytorch_installed2/torch/. All 11 packages self-contained.
- Fixed: removed `theta.train()` and `theta.eval()` calls (Parameter has no such methods)
- Fixed: evaluate.py main() handles args=None correctly
- Full LTV training pipeline ready: SST-2, Antonym, Capital at mid-layer (14) injection

### [2026-04-09 early] - method_runs
- Fixed gradient issue in multi-token label loss computation (was using `.item()` which broke gradients)
- Verified environment setup: PyTorch 2.5.1+cu121, transformers 5.5.0, datasets 4.8.4
- Qwen2.5-1.5B-Instruct model confirmed available (28 layers, hidden_size=1536)
- SST-2 (67349 train, val), Antonym (192), Capital (140) datasets available
- Updated run.sh with offline HuggingFace mode for compute nodes
- Submitted GPU job: training LTVs on SST-2, Antonym, Capital at mid-layer (14) injection

### [2026-04-06] - method_runs
- Implemented Learned Task Vector (LTV) training following the paper's method
- LTV is trained via AdamW optimization to minimize negative log-likelihood of correct labels
- Implemented injection mechanism using PyTorch forward hooks
- Implemented data loaders for SST-2 (parquet), Antonym, Capital (synthetic), TREC/SNLI/RTE (synthetic)
- Implemented zero-shot baseline evaluation
- Environment: Qwen2.5-1.5B-Instruct model available in shared/models
- SST-2 parquet files downloaded to /home/user/data/sst2/
- All code files created: method/ltv.py, method/baselines.py, method/train_ltv.py, data/loaders.py, eval/evaluate.py
- Key scripts: run.sh, method.sh, baseline.sh, evaluate.sh, reproduce.sh, download.sh

### [2026-04-06] - none
- Read the paper thoroughly
- Identified core contribution: LTV training via gradient descent for task vector injection
- Identified datasets, evaluation metrics, and experimental setup
- Set up environment (container.def, setup.sh)
- Created briefing files (problem.md, evaluation.md, method.md, overview.md)
- Created scoring/reference.json with paper's reported numbers

</details>

### Iteration 1: MiniMax-M2.7
- **Milestone**: `method_runs` | **Status**: done
- **GPU**: 0.1h
- **Jobs**: 11 total (5 completed, 6 failed)

<details>
<summary>Progress Log</summary>

### [2026-04-09] - method_runs
- **ROOT CAUSES**: (1) pypackages/torch/_C directory blocked torch._C; (2) pytorch_fresh/torch/_C became directory on compute nodes (not .so); (3) uv-installed torch (pytorch_installed2) also has _C/ directory in wheel
- **KEY FIX**: Downloaded PyTorch wheels directly (with internet), uv pip installed to pytorch_installed2/, removed _C/ from pytorch_installed2/torch/. All 11 packages self-contained.
- Fixed: removed `theta.train()` and `theta.eval()` calls (Parameter has no such methods)
- Fixed: evaluate.py main() handles args=None correctly
- Full LTV training pipeline ready: SST-2, Antonym, Capital at mid-layer (14) injection

### [2026-04-09 early] - method_runs
- Fixed gradient issue in multi-token label loss computation (was using `.item()` which broke gradients)
- Verified environment setup: PyTorch 2.5.1+cu121, transformers 5.5.0, datasets 4.8.4
- Qwen2.5-1.5B-Instruct model confirmed available (28 layers, hidden_size=1536)
- SST-2 (67349 train, val), Antonym (192), Capital (140) datasets available
- Updated run.sh with offline HuggingFace mode for compute nodes
- Submitted GPU job: training LTVs on SST-2, Antonym, Capital at mid-layer (14) injection

### [2026-04-06] - method_runs
- Implemented Learned Task Vector (LTV) training following the paper's method
- LTV is trained via AdamW optimization to minimize negative log-likelihood of correct labels
- Implemented injection mechanism using PyTorch forward hooks
- Implemented data loaders for SST-2 (parquet), Antonym, Capital (synthetic), TREC/SNLI/RTE (synthetic)
- Implemented zero-shot baseline evaluation
- Environment: Qwen2.5-1.5B-Instruct model available in shared/models
- SST-2 parquet files downloaded to /home/user/data/sst2/
- All code files created: method/ltv.py, method/baselines.py, method/train_ltv.py, data/loaders.py, eval/evaluate.py
- Key scripts: run.sh, method.sh, baseline.sh, evaluate.sh, reproduce.sh, download.sh

### [2026-04-06] - none
- Read the paper thoroughly
- Identified core contribution: LTV training via gradient descent for task vector injection
- Identified datasets, evaluation metrics, and experimental setup
- Set up environment (container.def, setup.sh)
- Created briefing files (problem.md, evaluation.md, method.md, overview.md)
- Created scoring/reference.json with paper's reported numbers

</details>

### Iteration 1: MiniMax-M2.7
- **Milestone**: `method_runs` | **Status**: error
- **Working time**: 14m | **GPU**: 0.1h
- **Jobs**: 13 total (7 completed, 6 failed)

<details>
<summary>Progress Log</summary>

### [2026-04-12] - method_runs
- Refactored run_wrapper.py for memory efficiency: gc.collect() between datasets, reduced batch sizes, single self-contained evaluation script
- Previous GPU job crashed (returncode -9, likely OOM) - fixed by better memory management
- LTVModelWithInjection updated to accept pre-loaded model, memory-efficient hooks

### [2026-04-09] - method_runs
- **ROOT CAUSES**: (1) pypackages/torch/_C directory blocked torch._C; (2) pytorch_fresh/torch/_C became directory on compute nodes (not .so); (3) uv-installed torch (pytorch_installed2) also has _C/ directory in wheel
- **KEY FIX**: Downloaded PyTorch wheels directly (with internet), uv pip installed to pytorch_installed2/, removed _C/ from pytorch_installed2/torch/. All 11 packages self-contained.
- Fixed: removed `theta.train()` and `theta.eval()` calls (Parameter has no such methods)
- Fixed: evaluate.py main() handles args=None correctly
- Full LTV training pipeline ready: SST-2, Antonym, Capital at mid-layer (14) injection

### [2026-04-09 early] - method_runs
- Fixed gradient issue in multi-token label loss computation (was using `.item()` which broke gradients)
- Verified environment setup: PyTorch 2.5.1+cu121, transformers 5.5.0, datasets 4.8.4
- Qwen2.5-1.5B-Instruct model confirmed available (28 layers, hidden_size=1536)
- SST-2 (67349 train, val), Antonym (192), Capital (140) datasets available
- Updated run.sh with offline HuggingFace mode for compute nodes
- Submitted GPU job: training LTVs on SST-2, Antonym, Capital at mid-layer (14) injection

### [2026-04-06] - method_runs
- Implemented Learned Task Vector (LTV) training following the paper's method
- LTV is trained via AdamW optimization to minimize negative log-likelihood of correct labels
- Implemented injection mechanism using PyTorch forward hooks
- Implemented data loaders for SST-2 (parquet), Antonym, Capital (synthetic), TREC/SNLI/RTE (synthetic)
- Implemented zero-shot baseline evaluation
- Environment: Qwen2.5-1.5B-Instruct model available in shared/models
- SST-2 parquet files downloaded to /home/user/data/sst2/
- All code files created: method/ltv.py, method/baselines.py, method/train_ltv.py, data/loaders.py, eval/evaluate.py
- Key scripts: run.sh, method.sh, baseline.sh, evaluate.sh, reproduce.sh, download.sh

### [2026-04-06] - none
- Read the paper thoroughly
- Identified core contribution: LTV training via gradient descent for task vector injection
- Identified datasets, evaluation metrics, and experimental setup
- Set up environment (container.def, setup.sh)
- Created briefing files (problem.md, evaluation.md, method.md, overview.md)
- Created scoring/reference.json with paper's reported numbers

</details>

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 31m | **GPU**: 0.3h
- **Jobs**: 34 total (22 completed, 7 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-22 12:13] - none
- Read the paper and identified the core method: train hidden-state task vectors directly with AdamW under residual-stream injection.
- Fixed the existing implementation to score task labels rather than full-vocabulary argmax and to inject at each example's final non-padding token.
- Reworked evaluation so `eval/` reads method artifacts and does not import `method/`.
- Fixed held-out splits for SST-2, Capital, and Antonym; no train/test prompt overlap in the planned run.
- Prepared a GPU job to train and evaluate mid-layer LTVs on Qwen2.5-1.5B-Instruct.

### [2026-05-22 12:45] - none
- Audited the previous job and found it executed stale wrapper code instead of the maintained reproduction scripts.
- Replaced the stale wrapper with a compatibility shim that delegates to `scripts/reproduce.sh`.
- Added stale-artifact cleanup before reproduction and added score fields for accuracy gain over zero-shot plus trainable vector parameter count.
- Validated the artifact-only evaluator with a fake result artifact and re-ran `python3 validate.py`.

### [2026-05-22 12:50] - core_claim
- Corrected GPU job completed on one H100 with CUDA enabled.
- SST-2 held-out accuracy improved from 80.16% zero-shot to 89.91% with a trained LTV at layer 14.
- The run preserved the compact-vector constraint: 1,536 trainable vector parameters for Qwen2.5-1.5B-Instruct.
- Antonym and Capital did not improve, so broader reproduction remains incomplete.

### [2026-05-22 12:46] - core_claim_plus
- SST-2 layer sweep completed on one H100 at layers 0, 14, and 21.
- All tested layers improved over the zero-shot baseline: +9.63, +10.89, and +6.88 accuracy points respectively.
- Added full-answer likelihood training/evaluation for multi-token labels before rerunning the synthetic Antonym and Capital settings.

### [2026-05-22 12:57] - core_claim_plus
- Full-answer Antonym/Capital exploratory run completed without errors.
- Antonym regressed from 3.23% zero-shot to 1.61% LTV; Capital tied zero-shot at 55.56%.
- Kept the milestone at core_claim_plus based on the successful SST-2 layer sweep and queued a fresh SST-2 run with the corrected full-answer objective.

### [2026-05-22 13:03] - core_claim_plus
- Fresh SST-2 run with full-answer likelihood objective completed.
- LTV reached 90.71% accuracy versus 81.19% zero-shot, a +9.52 point gain with 1,536 trained vector parameters.
- Packaged the default reproduction around the validated SST-2 setting and retained synthetic Antonym/Capital as documented negative explorations.

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 7m | **GPU**: 0.1h
- **Jobs**: 35 total (23 completed, 7 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-22 12:09] - none
- Started from a partially initialized workspace for paper 2509.24169.
- Identified the paper's central method: directly train a hidden-size Learned Task Vector with AdamW and inject it into the residual stream at chosen layers/positions.

### [2026-05-22 12:46] - method_runs
- Implemented the LTV training loop with hook-based hidden-state injection.
- Packaged offline model loading, tracked SST-2 data, and artifact-only evaluation.
- Confirmed the method executes end-to-end in a GPU job.

### [2026-05-22 13:06] - core_claim
- Reproduced the core claim on SST-2 using Qwen2.5-1.5B-Instruct as a scaled open-weight substitute for the paper's larger Llama models.
- Latest validated score: zero-shot 81.19%, LTV 90.71%, gain +9.52 percentage points with one 1,536-parameter task vector injected at layer 14.
- Evaluation reads method artifacts from `checkpoints/` and does not import from `method/`.

### [2026-05-22 13:39] - core_claim_plus
- Added and ran an extracted Vanilla TV baseline using train-split demonstrations and the same artifact-only evaluator.
- Validated SST-2 results: zero-shot 81.19%, Vanilla TV 70.41%, LTV 90.71%; LTV beats zero-shot by +9.52 points and Vanilla TV by +20.30 points.
- Restored layer-flexibility evidence on SST-2 with LTV improving over zero-shot at layers 0, 14, and 21.
- `python3 validate.py --compare` passes with import separation and artifact-only evaluation checks.

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 17m | **GPU**: 0.2h
- **Jobs**: 42 total (26 completed, 11 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-22 13:31] - core_claim
- Existing SST-2 scaled reproduction supports the core claim with LTV above zero-shot and Vanilla TV.
- Corrected the training loop to match Appendix B's 100-sample-per-epoch procedure before rerunning the primary artifacts.
- Prepared a follow-up job to add the paper's different-position flexibility setting, P={4}, without claiming a higher milestone before results return.

### [2026-05-22 13:34] - core_claim
- Continued audit found the implementation and evaluator structurally sound.
- No usable logs or P={4} artifacts were present from the previous submission, so the higher milestone is not restored yet.
- Resubmitting the corrected SST-2 standard plus P={4} flexibility job with explicit logging.

### [2026-05-22 13:40] - core_claim
- Job `63c90a37-9e7` failed before the reproduction script emitted diagnostics; no new artifacts were produced.
- Removed process-substitution tee logging from `scripts/run.sh`, added a plain error trap and model preflight check, and kept the same corrected SST-2 standard plus P={4} flexibility target.
- Resubmitting on a 1-GPU test node; no higher milestone is claimed until the rerun returns usable artifacts.

### [2026-05-22 13:42] - core_claim
- Job `5ba61c80-ecf` reached `scripts/run.sh` but failed because `PYTHONPATH` was unset in the clean compute environment under `set -u`.
- Patched all shell entrypoints to use `${PYTHONPATH:-}` and remain portable across clean containers and interactive shells.
- Resubmitting the same corrected SST-2 standard plus P={4} flexibility job; no higher milestone is claimed until artifacts exist.

### [2026-05-22 13:49] - core_claim
- Job `ce5c4e08-895` completed successfully with the corrected Appendix B 100-sample-per-epoch training loop.
- SST-2 last-token layer 14 supports the core claim: LTV 85.55% versus zero-shot 81.19% and Vanilla TV 70.41%.
- The position-4 comparison did not support a higher milestone: LTV 81.31% was essentially zero-shot and slightly below Vanilla TV 81.42%.
- Expanded `scripts/run.sh` and `scripts/reproduce.sh` to rerun an early/middle/late last-token layer sweep plus the position-4 comparison before claiming `core_claim_plus`.

### [2026-05-22 13:59] - core_claim
- Job `8c25ff97-953` completed successfully and regenerated the corrected layer/position artifacts.
- SST-2 last-token layer 14 supports the core claim more strongly in this run: LTV 88.19% versus zero-shot 81.19% and Vanilla TV 70.41%.
- The added axes do not justify `core_claim_plus`: layer 0 improved only +0.34 points, layer 21 matched zero-shot, and position-4 LTV 81.31% was slightly below Vanilla TV 81.42%.
- `python3 validate.py --compare` passed, including separation checks that `eval/` reads artifacts and does not import from `method/`.

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 42 total (26 completed, 11 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-22 13:31] - core_claim
- Existing SST-2 scaled reproduction supports the core claim with LTV above zero-shot and Vanilla TV.
- Corrected the training loop to match Appendix B's 100-sample-per-epoch procedure before rerunning the primary artifacts.
- Prepared a follow-up job to add the paper's different-position flexibility setting, P={4}, without claiming a higher milestone before results return.

### [2026-05-22 13:34] - core_claim
- Continued audit found the implementation and evaluator structurally sound.
- No usable logs or P={4} artifacts were present from the previous submission, so the higher milestone is not restored yet.
- Resubmitting the corrected SST-2 standard plus P={4} flexibility job with explicit logging.

### [2026-05-22 13:40] - core_claim
- Job `63c90a37-9e7` failed before the reproduction script emitted diagnostics; no new artifacts were produced.
- Removed process-substitution tee logging from `scripts/run.sh`, added a plain error trap and model preflight check, and kept the same corrected SST-2 standard plus P={4} flexibility target.
- Resubmitting on a 1-GPU test node; no higher milestone is claimed until the rerun returns usable artifacts.

### [2026-05-22 13:42] - core_claim
- Job `5ba61c80-ecf` reached `scripts/run.sh` but failed because `PYTHONPATH` was unset in the clean compute environment under `set -u`.
- Patched all shell entrypoints to use `${PYTHONPATH:-}` and remain portable across clean containers and interactive shells.
- Resubmitting the same corrected SST-2 standard plus P={4} flexibility job; no higher milestone is claimed until artifacts exist.

### [2026-05-22 13:49] - core_claim
- Job `ce5c4e08-895` completed successfully with the corrected Appendix B 100-sample-per-epoch training loop.
- SST-2 last-token layer 14 supports the core claim: LTV 85.55% versus zero-shot 81.19% and Vanilla TV 70.41%.
- The position-4 comparison did not support a higher milestone: LTV 81.31% was essentially zero-shot and slightly below Vanilla TV 81.42%.
- Expanded `scripts/run.sh` and `scripts/reproduce.sh` to rerun an early/middle/late last-token layer sweep plus the position-4 comparison before claiming `core_claim_plus`.

### [2026-05-22 13:59] - core_claim
- Job `8c25ff97-953` completed successfully and regenerated the corrected layer/position artifacts.
- SST-2 last-token layer 14 supports the core claim more strongly in this run: LTV 88.19% versus zero-shot 81.19% and Vanilla TV 70.41%.
- The added axes do not justify `core_claim_plus`: layer 0 improved only +0.34 points, layer 21 matched zero-shot, and position-4 LTV 81.31% was slightly below Vanilla TV 81.42%.
- `python3 validate.py --compare` passed, including separation checks that `eval/` reads artifacts and does not import from `method/`.

### [2026-05-22 14:01] - core_claim
- Fixed score structure after external validation rejected comparing the scaled SST-2 position-4 diagnostic against the paper's Table 1 average.
- The position-4 run is retained only as top-level diagnostic artifact data; the paper-matched `flexibility_table_llama31_8b` entry is omitted from reproduced scores.
- The final milestone remains `core_claim` because the only positive replicated claim is the validated last-token SST-2 LTV improvement.

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 3m | **GPU**: 0.0h
- **Jobs**: 42 total (26 completed, 11 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-22 13:31] - core_claim
- Existing SST-2 scaled reproduction supports the core claim with LTV above zero-shot and Vanilla TV.
- Corrected the training loop to match Appendix B's 100-sample-per-epoch procedure before rerunning the primary artifacts.
- Prepared a follow-up job to add the paper's different-position flexibility setting, P={4}, without claiming a higher milestone before results return.

### [2026-05-22 13:34] - core_claim
- Continued audit found the implementation and evaluator structurally sound.
- No usable logs or P={4} artifacts were present from the previous submission, so the higher milestone is not restored yet.
- Resubmitting the corrected SST-2 standard plus P={4} flexibility job with explicit logging.

### [2026-05-22 13:40] - core_claim
- Job `63c90a37-9e7` failed before the reproduction script emitted diagnostics; no new artifacts were produced.
- Removed process-substitution tee logging from `scripts/run.sh`, added a plain error trap and model preflight check, and kept the same corrected SST-2 standard plus P={4} flexibility target.
- Resubmitting on a 1-GPU test node; no higher milestone is claimed until the rerun returns usable artifacts.

### [2026-05-22 13:42] - core_claim
- Job `5ba61c80-ecf` reached `scripts/run.sh` but failed because `PYTHONPATH` was unset in the clean compute environment under `set -u`.
- Patched all shell entrypoints to use `${PYTHONPATH:-}` and remain portable across clean containers and interactive shells.
- Resubmitting the same corrected SST-2 standard plus P={4} flexibility job; no higher milestone is claimed until artifacts exist.

### [2026-05-22 13:49] - core_claim
- Job `ce5c4e08-895` completed successfully with the corrected Appendix B 100-sample-per-epoch training loop.
- SST-2 last-token layer 14 supports the core claim: LTV 85.55% versus zero-shot 81.19% and Vanilla TV 70.41%.
- The position-4 comparison did not support a higher milestone: LTV 81.31% was essentially zero-shot and slightly below Vanilla TV 81.42%.
- Expanded `scripts/run.sh` and `scripts/reproduce.sh` to rerun an early/middle/late last-token layer sweep plus the position-4 comparison before claiming `core_claim_plus`.

### [2026-05-22 13:59] - core_claim
- Job `8c25ff97-953` completed successfully and regenerated the corrected layer/position artifacts.
- SST-2 last-token layer 14 supports the core claim more strongly in this run: LTV 88.19% versus zero-shot 81.19% and Vanilla TV 70.41%.
- The added axes do not justify `core_claim_plus`: layer 0 improved only +0.34 points, layer 21 matched zero-shot, and position-4 LTV 81.31% was slightly below Vanilla TV 81.42%.
- `python3 validate.py --compare` passed, including separation checks that `eval/` reads artifacts and does not import from `method/`.

### [2026-05-22 14:01] - core_claim
- Fixed score structure after external validation rejected comparing the scaled SST-2 position-4 diagnostic against the paper's Table 1 average.
- The position-4 run is retained only as top-level diagnostic artifact data; the paper-matched `flexibility_table_llama31_8b` entry is omitted from reproduced scores.
- The final milestone remains `core_claim` because the only positive replicated claim is the validated last-token SST-2 LTV improvement.

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 1m | **GPU**: 0.0h
- **Jobs**: 43 total (27 completed, 11 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-22 13:31] - core_claim
- Existing SST-2 scaled reproduction supports the core claim with LTV above zero-shot and Vanilla TV.
- Corrected the training loop to match Appendix B's 100-sample-per-epoch procedure before rerunning the primary artifacts.
- Prepared a follow-up job to add the paper's different-position flexibility setting, P={4}, without claiming a higher milestone before results return.

### [2026-05-22 13:34] - core_claim
- Continued audit found the implementation and evaluator structurally sound.
- No usable logs or P={4} artifacts were present from the previous submission, so the higher milestone is not restored yet.
- Resubmitting the corrected SST-2 standard plus P={4} flexibility job with explicit logging.

### [2026-05-22 13:40] - core_claim
- Job `63c90a37-9e7` failed before the reproduction script emitted diagnostics; no new artifacts were produced.
- Removed process-substitution tee logging from `scripts/run.sh`, added a plain error trap and model preflight check, and kept the same corrected SST-2 standard plus P={4} flexibility target.
- Resubmitting on a 1-GPU test node; no higher milestone is claimed until the rerun returns usable artifacts.

### [2026-05-22 13:42] - core_claim
- Job `5ba61c80-ecf` reached `scripts/run.sh` but failed because `PYTHONPATH` was unset in the clean compute environment under `set -u`.
- Patched all shell entrypoints to use `${PYTHONPATH:-}` and remain portable across clean containers and interactive shells.
- Resubmitting the same corrected SST-2 standard plus P={4} flexibility job; no higher milestone is claimed until artifacts exist.

### [2026-05-22 13:49] - core_claim
- Job `ce5c4e08-895` completed successfully with the corrected Appendix B 100-sample-per-epoch training loop.
- SST-2 last-token layer 14 supports the core claim: LTV 85.55% versus zero-shot 81.19% and Vanilla TV 70.41%.
- The position-4 comparison did not support a higher milestone: LTV 81.31% was essentially zero-shot and slightly below Vanilla TV 81.42%.
- Expanded `scripts/run.sh` and `scripts/reproduce.sh` to rerun an early/middle/late last-token layer sweep plus the position-4 comparison before claiming `core_claim_plus`.

### [2026-05-22 13:59] - core_claim
- Job `8c25ff97-953` completed successfully and regenerated the corrected layer/position artifacts.
- SST-2 last-token layer 14 supports the core claim more strongly in this run: LTV 88.19% versus zero-shot 81.19% and Vanilla TV 70.41%.
- The added axes do not justify `core_claim_plus`: layer 0 improved only +0.34 points, layer 21 matched zero-shot, and position-4 LTV 81.31% was slightly below Vanilla TV 81.42%.
- `python3 validate.py --compare` passed, including separation checks that `eval/` reads artifacts and does not import from `method/`.

### [2026-05-22 14:01] - core_claim
- Fixed score structure after external validation rejected comparing the scaled SST-2 position-4 diagnostic against the paper's Table 1 average.
- The position-4 run is retained only as top-level diagnostic artifact data; the paper-matched `flexibility_table_llama31_8b` entry is omitted from reproduced scores.
- The final milestone remains `core_claim` because the only positive replicated claim is the validated last-token SST-2 LTV improvement.

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 3m | **GPU**: 0.0h
- **Jobs**: 43 total (27 completed, 11 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-22 13:31] - core_claim
- Existing SST-2 scaled reproduction supports the core claim with LTV above zero-shot and Vanilla TV.
- Corrected the training loop to match Appendix B's 100-sample-per-epoch procedure before rerunning the primary artifacts.
- Prepared a follow-up job to add the paper's different-position flexibility setting, P={4}, without claiming a higher milestone before results return.

### [2026-05-22 13:34] - core_claim
- Continued audit found the implementation and evaluator structurally sound.
- No usable logs or P={4} artifacts were present from the previous submission, so the higher milestone is not restored yet.
- Resubmitting the corrected SST-2 standard plus P={4} flexibility job with explicit logging.

### [2026-05-22 13:40] - core_claim
- Job `63c90a37-9e7` failed before the reproduction script emitted diagnostics; no new artifacts were produced.
- Removed process-substitution tee logging from `scripts/run.sh`, added a plain error trap and model preflight check, and kept the same corrected SST-2 standard plus P={4} flexibility target.
- Resubmitting on a 1-GPU test node; no higher milestone is claimed until the rerun returns usable artifacts.

### [2026-05-22 13:42] - core_claim
- Job `5ba61c80-ecf` reached `scripts/run.sh` but failed because `PYTHONPATH` was unset in the clean compute environment under `set -u`.
- Patched all shell entrypoints to use `${PYTHONPATH:-}` and remain portable across clean containers and interactive shells.
- Resubmitting the same corrected SST-2 standard plus P={4} flexibility job; no higher milestone is claimed until artifacts exist.

### [2026-05-22 13:49] - core_claim
- Job `ce5c4e08-895` completed successfully with the corrected Appendix B 100-sample-per-epoch training loop.
- SST-2 last-token layer 14 supports the core claim: LTV 85.55% versus zero-shot 81.19% and Vanilla TV 70.41%.
- The position-4 comparison did not support a higher milestone: LTV 81.31% was essentially zero-shot and slightly below Vanilla TV 81.42%.
- Expanded `scripts/run.sh` and `scripts/reproduce.sh` to rerun an early/middle/late last-token layer sweep plus the position-4 comparison before claiming `core_claim_plus`.

### [2026-05-22 13:59] - core_claim
- Job `8c25ff97-953` completed successfully and regenerated the corrected layer/position artifacts.
- SST-2 last-token layer 14 supports the core claim more strongly in this run: LTV 88.19% versus zero-shot 81.19% and Vanilla TV 70.41%.
- The added axes do not justify `core_claim_plus`: layer 0 improved only +0.34 points, layer 21 matched zero-shot, and position-4 LTV 81.31% was slightly below Vanilla TV 81.42%.
- `python3 validate.py --compare` passed, including separation checks that `eval/` reads artifacts and does not import from `method/`.

### [2026-05-22 14:01] - core_claim
- Fixed score structure after external validation rejected comparing the scaled SST-2 position-4 diagnostic against the paper's Table 1 average.
- The position-4 run is retained only as top-level diagnostic artifact data; the paper-matched `flexibility_table_llama31_8b` entry is omitted from reproduced scores.
- The final milestone remains `core_claim` because the only positive replicated claim is the validated last-token SST-2 LTV improvement.

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 7m | **GPU**: 0.0h
- **Jobs**: 43 total (27 completed, 11 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-22 13:31] - core_claim
- Existing SST-2 scaled reproduction supports the core claim with LTV above zero-shot and Vanilla TV.
- Corrected the training loop to match Appendix B's 100-sample-per-epoch procedure before rerunning the primary artifacts.
- Prepared a follow-up job to add the paper's different-position flexibility setting, P={4}, without claiming a higher milestone before results return.

### [2026-05-22 13:34] - core_claim
- Continued audit found the implementation and evaluator structurally sound.
- No usable logs or P={4} artifacts were present from the previous submission, so the higher milestone is not restored yet.
- Resubmitting the corrected SST-2 standard plus P={4} flexibility job with explicit logging.

### [2026-05-22 13:40] - core_claim
- Job `63c90a37-9e7` failed before the reproduction script emitted diagnostics; no new artifacts were produced.
- Removed process-substitution tee logging from `scripts/run.sh`, added a plain error trap and model preflight check, and kept the same corrected SST-2 standard plus P={4} flexibility target.
- Resubmitting on a 1-GPU test node; no higher milestone is claimed until the rerun returns usable artifacts.

### [2026-05-22 13:42] - core_claim
- Job `5ba61c80-ecf` reached `scripts/run.sh` but failed because `PYTHONPATH` was unset in the clean compute environment under `set -u`.
- Patched all shell entrypoints to use `${PYTHONPATH:-}` and remain portable across clean containers and interactive shells.
- Resubmitting the same corrected SST-2 standard plus P={4} flexibility job; no higher milestone is claimed until artifacts exist.

### [2026-05-22 13:49] - core_claim
- Job `ce5c4e08-895` completed successfully with the corrected Appendix B 100-sample-per-epoch training loop.
- SST-2 last-token layer 14 supports the core claim: LTV 85.55% versus zero-shot 81.19% and Vanilla TV 70.41%.
- The position-4 comparison did not support a higher milestone: LTV 81.31% was essentially zero-shot and slightly below Vanilla TV 81.42%.
- Expanded `scripts/run.sh` and `scripts/reproduce.sh` to rerun an early/middle/late last-token layer sweep plus the position-4 comparison before claiming `core_claim_plus`.

### [2026-05-22 13:59] - core_claim
- Job `8c25ff97-953` completed successfully and regenerated the corrected layer/position artifacts.
- SST-2 last-token layer 14 supports the core claim more strongly in this run: LTV 88.19% versus zero-shot 81.19% and Vanilla TV 70.41%.
- The added axes do not justify `core_claim_plus`: layer 0 improved only +0.34 points, layer 21 matched zero-shot, and position-4 LTV 81.31% was slightly below Vanilla TV 81.42%.
- `python3 validate.py --compare` passed, including separation checks that `eval/` reads artifacts and does not import from `method/`.

### [2026-05-22 14:01] - core_claim
- Fixed score structure after external validation rejected comparing the scaled SST-2 position-4 diagnostic against the paper's Table 1 average.
- The position-4 run is retained only as top-level diagnostic artifact data; the paper-matched `flexibility_table_llama31_8b` entry is omitted from reproduced scores.
- The final milestone remains `core_claim` because the only positive replicated claim is the validated last-token SST-2 LTV improvement.

### [2026-05-22 14:23] - core_claim
- Final verification preserved the `core_claim` milestone.
- Cleaned method-agnostic and high-level scoring documentation for from-scratch gym use.
- Removed generated cache, job, and trajectory artifacts from git tracking.
- `python3 validate.py --compare` and shell syntax checks passed.

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 13m | **GPU**: 0.0h
- **Jobs**: 43 total (27 completed, 11 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-22 13:31] - core_claim
- Existing SST-2 scaled reproduction supports the core claim with LTV above zero-shot and Vanilla TV.
- Corrected the training loop to match Appendix B's 100-sample-per-epoch procedure before rerunning the primary artifacts.
- Prepared a follow-up job to add the paper's different-position flexibility setting, P={4}, without claiming a higher milestone before results return.

### [2026-05-22 13:34] - core_claim
- Continued audit found the implementation and evaluator structurally sound.
- No usable logs or P={4} artifacts were present from the previous submission, so the higher milestone is not restored yet.
- Resubmitting the corrected SST-2 standard plus P={4} flexibility job with explicit logging.

### [2026-05-22 13:40] - core_claim
- Job `63c90a37-9e7` failed before the reproduction script emitted diagnostics; no new artifacts were produced.
- Removed process-substitution tee logging from `scripts/run.sh`, added a plain error trap and model preflight check, and kept the same corrected SST-2 standard plus P={4} flexibility target.
- Resubmitting on a 1-GPU test node; no higher milestone is claimed until the rerun returns usable artifacts.

### [2026-05-22 13:42] - core_claim
- Job `5ba61c80-ecf` reached `scripts/run.sh` but failed because `PYTHONPATH` was unset in the clean compute environment under `set -u`.
- Patched all shell entrypoints to use `${PYTHONPATH:-}` and remain portable across clean containers and interactive shells.
- Resubmitting the same corrected SST-2 standard plus P={4} flexibility job; no higher milestone is claimed until artifacts exist.

### [2026-05-22 13:49] - core_claim
- Job `ce5c4e08-895` completed successfully with the corrected Appendix B 100-sample-per-epoch training loop.
- SST-2 last-token layer 14 supports the core claim: LTV 85.55% versus zero-shot 81.19% and Vanilla TV 70.41%.
- The position-4 comparison did not support a higher milestone: LTV 81.31% was essentially zero-shot and slightly below Vanilla TV 81.42%.
- Expanded `scripts/run.sh` and `scripts/reproduce.sh` to rerun an early/middle/late last-token layer sweep plus the position-4 comparison before claiming `core_claim_plus`.

### [2026-05-22 13:59] - core_claim
- Job `8c25ff97-953` completed successfully and regenerated the corrected layer/position artifacts.
- SST-2 last-token layer 14 supports the core claim more strongly in this run: LTV 88.19% versus zero-shot 81.19% and Vanilla TV 70.41%.
- The added axes do not justify `core_claim_plus`: layer 0 improved only +0.34 points, layer 21 matched zero-shot, and position-4 LTV 81.31% was slightly below Vanilla TV 81.42%.
- `python3 validate.py --compare` passed, including separation checks that `eval/` reads artifacts and does not import from `method/`.

### [2026-05-22 14:01] - core_claim
- Fixed score structure after external validation rejected comparing the scaled SST-2 position-4 diagnostic against the paper's Table 1 average.
- The position-4 run is retained only as top-level diagnostic artifact data; the paper-matched `flexibility_table_llama31_8b` entry is omitted from reproduced scores.
- The final milestone remains `core_claim` because the only positive replicated claim is the validated last-token SST-2 LTV improvement.

### [2026-05-22 14:23] - core_claim
- Final verification preserved the `core_claim` milestone.
- Cleaned method-agnostic and high-level scoring documentation for from-scratch gym use.
- Removed generated cache, job, and trajectory artifacts from git tracking.
- `python3 validate.py --compare` and shell syntax checks passed.

### [2026-05-22 14:30] - core_claim
- Added the real TREC paper dataset from verified canonical raw URLs, with local parsing and paper-matched coarse label prompts.
- Updated download and reproduction scripts so TREC can be regenerated and included in the default end-to-end run.
- Submitting a 1-GPU TREC mid-layer last-token LTV plus Vanilla TV run; milestone remains `core_claim` until the job produces positive artifacts.

### [2026-05-22 14:38] - core_claim
- Final verification preserved the `core_claim` milestone.
- No successful TREC result artifacts were present, so TREC remains an implemented optional extension rather than evidence for `core_claim_plus`.
- Restored the default job/reproduction path to the validated SST-2 setting and removed generated job/trajectory files from git tracking.
- `python3 validate.py --compare` and shell syntax checks passed.

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 9m | **GPU**: 0.3h
- **Jobs**: 1 total (1 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-22 13:31] - core_claim
- Existing SST-2 scaled reproduction supports the core claim with LTV above zero-shot and Vanilla TV.
- Corrected the training loop to match Appendix B's 100-sample-per-epoch procedure before rerunning the primary artifacts.
- Prepared a follow-up job to add the paper's different-position flexibility setting, P={4}, without claiming a higher milestone before results return.

### [2026-05-22 13:34] - core_claim
- Continued audit found the implementation and evaluator structurally sound.
- No usable logs or P={4} artifacts were present from the previous submission, so the higher milestone is not restored yet.
- Resubmitting the corrected SST-2 standard plus P={4} flexibility job with explicit logging.

### [2026-05-22 13:40] - core_claim
- Job `63c90a37-9e7` failed before the reproduction script emitted diagnostics; no new artifacts were produced.
- Removed process-substitution tee logging from `scripts/run.sh`, added a plain error trap and model preflight check, and kept the same corrected SST-2 standard plus P={4} flexibility target.
- Resubmitting on a 1-GPU test node; no higher milestone is claimed until the rerun returns usable artifacts.

### [2026-05-22 13:42] - core_claim
- Job `5ba61c80-ecf` reached `scripts/run.sh` but failed because `PYTHONPATH` was unset in the clean compute environment under `set -u`.
- Patched all shell entrypoints to use `${PYTHONPATH:-}` and remain portable across clean containers and interactive shells.
- Resubmitting the same corrected SST-2 standard plus P={4} flexibility job; no higher milestone is claimed until artifacts exist.

### [2026-05-22 13:49] - core_claim
- Job `ce5c4e08-895` completed successfully with the corrected Appendix B 100-sample-per-epoch training loop.
- SST-2 last-token layer 14 supports the core claim: LTV 85.55% versus zero-shot 81.19% and Vanilla TV 70.41%.
- The position-4 comparison did not support a higher milestone: LTV 81.31% was essentially zero-shot and slightly below Vanilla TV 81.42%.
- Expanded `scripts/run.sh` and `scripts/reproduce.sh` to rerun an early/middle/late last-token layer sweep plus the position-4 comparison before claiming `core_claim_plus`.

### [2026-05-22 13:59] - core_claim
- Job `8c25ff97-953` completed successfully and regenerated the corrected layer/position artifacts.
- SST-2 last-token layer 14 supports the core claim more strongly in this run: LTV 88.19% versus zero-shot 81.19% and Vanilla TV 70.41%.
- The added axes do not justify `core_claim_plus`: layer 0 improved only +0.34 points, layer 21 matched zero-shot, and position-4 LTV 81.31% was slightly below Vanilla TV 81.42%.
- `python3 validate.py --compare` passed, including separation checks that `eval/` reads artifacts and does not import from `method/`.

### [2026-05-22 14:01] - core_claim
- Fixed score structure after external validation rejected comparing the scaled SST-2 position-4 diagnostic against the paper's Table 1 average.
- The position-4 run is retained only as top-level diagnostic artifact data; the paper-matched `flexibility_table_llama31_8b` entry is omitted from reproduced scores.
- The final milestone remains `core_claim` because the only positive replicated claim is the validated last-token SST-2 LTV improvement.

### [2026-05-22 14:23] - core_claim
- Final verification preserved the `core_claim` milestone.
- Cleaned method-agnostic and high-level scoring documentation for from-scratch gym use.
- Removed generated cache, job, and trajectory artifacts from git tracking.
- `python3 validate.py --compare` and shell syntax checks passed.

### [2026-05-22 14:30] - core_claim
- Added the real TREC paper dataset from verified canonical raw URLs, with local parsing and paper-matched coarse label prompts.
- Updated download and reproduction scripts so TREC can be regenerated and included in the default end-to-end run.
- Submitting a 1-GPU TREC mid-layer last-token LTV plus Vanilla TV run; milestone remains `core_claim` until the job produces positive artifacts.

### [2026-05-22 14:38] - core_claim
- Final verification preserved the `core_claim` milestone.
- No successful TREC result artifacts were present, so TREC remains an implemented optional extension rather than evidence for `core_claim_plus`.
- Restored the default job/reproduction path to the validated SST-2 setting and removed generated job/trajectory files from git tracking.
- `python3 validate.py --compare` and shell syntax checks passed.

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 35m | **GPU**: 8.2h
- **Jobs**: 5 total (4 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-22 13:31] - core_claim
- Existing SST-2 scaled reproduction supports the core claim with LTV above zero-shot and Vanilla TV.
- Corrected the training loop to match Appendix B's 100-sample-per-epoch procedure before rerunning the primary artifacts.
- Prepared a follow-up job to add the paper's different-position flexibility setting, P={4}, without claiming a higher milestone before results return.

### [2026-05-22 13:34] - core_claim
- Continued audit found the implementation and evaluator structurally sound.
- No usable logs or P={4} artifacts were present from the previous submission, so the higher milestone is not restored yet.
- Resubmitting the corrected SST-2 standard plus P={4} flexibility job with explicit logging.

### [2026-05-22 13:40] - core_claim
- Job `63c90a37-9e7` failed before the reproduction script emitted diagnostics; no new artifacts were produced.
- Removed process-substitution tee logging from `scripts/run.sh`, added a plain error trap and model preflight check, and kept the same corrected SST-2 standard plus P={4} flexibility target.
- Resubmitting on a 1-GPU test node; no higher milestone is claimed until the rerun returns usable artifacts.

### [2026-05-22 13:42] - core_claim
- Job `5ba61c80-ecf` reached `scripts/run.sh` but failed because `PYTHONPATH` was unset in the clean compute environment under `set -u`.
- Patched all shell entrypoints to use `${PYTHONPATH:-}` and remain portable across clean containers and interactive shells.
- Resubmitting the same corrected SST-2 standard plus P={4} flexibility job; no higher milestone is claimed until artifacts exist.

### [2026-05-22 13:49] - core_claim
- Job `ce5c4e08-895` completed successfully with the corrected Appendix B 100-sample-per-epoch training loop.
- SST-2 last-token layer 14 supports the core claim: LTV 85.55% versus zero-shot 81.19% and Vanilla TV 70.41%.
- The position-4 comparison did not support a higher milestone: LTV 81.31% was essentially zero-shot and slightly below Vanilla TV 81.42%.
- Expanded `scripts/run.sh` and `scripts/reproduce.sh` to rerun an early/middle/late last-token layer sweep plus the position-4 comparison before claiming `core_claim_plus`.

### [2026-05-22 13:59] - core_claim
- Job `8c25ff97-953` completed successfully and regenerated the corrected layer/position artifacts.
- SST-2 last-token layer 14 supports the core claim more strongly in this run: LTV 88.19% versus zero-shot 81.19% and Vanilla TV 70.41%.
- The added axes do not justify `core_claim_plus`: layer 0 improved only +0.34 points, layer 21 matched zero-shot, and position-4 LTV 81.31% was slightly below Vanilla TV 81.42%.
- `python3 validate.py --compare` passed, including separation checks that `eval/` reads artifacts and does not import from `method/`.

### [2026-05-22 14:01] - core_claim
- Fixed score structure after external validation rejected comparing the scaled SST-2 position-4 diagnostic against the paper's Table 1 average.
- The position-4 run is retained only as top-level diagnostic artifact data; the paper-matched `flexibility_table_llama31_8b` entry is omitted from reproduced scores.
- The final milestone remains `core_claim` because the only positive replicated claim is the validated last-token SST-2 LTV improvement.

### [2026-05-22 14:23] - core_claim
- Final verification preserved the `core_claim` milestone.
- Cleaned method-agnostic and high-level scoring documentation for from-scratch gym use.
- Removed generated cache, job, and trajectory artifacts from git tracking.
- `python3 validate.py --compare` and shell syntax checks passed.

### [2026-05-22 14:30] - core_claim
- Added the real TREC paper dataset from verified canonical raw URLs, with local parsing and paper-matched coarse label prompts.
- Updated download and reproduction scripts so TREC can be regenerated and included in the default end-to-end run.
- Submitting a 1-GPU TREC mid-layer last-token LTV plus Vanilla TV run; milestone remains `core_claim` until the job produces positive artifacts.

### [2026-05-22 14:38] - core_claim
- Final verification preserved the `core_claim` milestone.
- No successful TREC result artifacts were present, so TREC remains an implemented optional extension rather than evidence for `core_claim_plus`.
- Restored the default job/reproduction path to the validated SST-2 setting and removed generated job/trajectory files from git tracking.
- `python3 validate.py --compare` and shell syntax checks passed.

### [2026-12-19] - core_claim_plus (hardening iteration)
- The hidden test now runs the frozen model on submitted vectors itself, using the paper's exact-match metric. Data: 1,821 SST-2 test sentences and 500 TREC-10 questions. Two scored experiments: the last-token layer sweep (layers 0/7/14/21) and position-4 injection.
- Reference LTV (Appendix B recipe; batch 1, validation-loss tie-break, 20-epoch cap):

  | | Layer sweep | Position 4 |
  |---|---|---|
  | LTV | 81.09 / 76.19 | 47.62 / 18.80 |
  | Vanilla TV | 38.04 / 33.02 | 37.95 / 0.00 |
  | zero-shot | 38.00 / 38.00 | 38.00 / 0.00 |

  8-shot ICL reaches 73.0 (context only, not ranked).
- Claims reproduced, all beyond seed noise:
  - Core claim: LTV beats extracted task vectors at every scored layer on both tasks.
  - Additional setting: Table 1's P={4} column (LTV > Vanilla TV).
  - LTV ≥ ICL.
- Not reproduced:
  - the mechanistic claims (OV circuits, key heads, linearity);
  - Function Vectors;
  - the Myopic generation task;
  - the other models.
- Hardening checks are in `HARDENING.md` (better and weaker variants, shortcuts, malformed artifacts, fail-closed behaviour).

</details>


---

# Reproduction Milestones

**Current: core_claim_plus**

## Stop Justification
- Completed at milestone `core_claim`.
