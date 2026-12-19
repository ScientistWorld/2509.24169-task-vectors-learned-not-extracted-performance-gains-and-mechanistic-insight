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

---

# Problem Definition

## Research Question

Large Language Models (LLMs) can adapt to new tasks from a small amount of task-specific information while keeping the base model weights fixed. The benchmark asks:

**Can a method produce a compact, reusable task adaptation that improves a frozen LLM's predictions on downstream tasks without changing the model weights or relying on full prompt demonstrations at evaluation time?**

The core problem is to convert task supervision into a lightweight artifact that can be applied to new zero-shot prompts from the same task. A successful artifact should improve task accuracy, remain small compared with the base model, and work under fixed model and data conditions.

## Why It Matters

This problem tests whether task behavior can be controlled without expensive full-model fine-tuning or large prompt contexts. A strong solution gives future systems:

- Better parameter efficiency for task adaptation
- A reusable way to compare frozen-model steering methods
- Clear accuracy and parameter-count trade-offs
- A controlled setting for studying task behavior in LLMs

## Success Criteria

A successful method should:

1. Improve exact-match task accuracy over zero-shot prompting on the same frozen model.
2. Use far fewer trainable parameters than full-model fine-tuning.
3. Preserve the fixed evaluation protocol: same model, same datasets, same train/test separation.
4. Produce reusable output artifacts that the evaluator can score without importing the method implementation.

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

**Training details** (from paper):
- Optimizer: AdamW, lr=0.001, weight_decay=0.01
- Epochs: up to 10, with early stopping (patience=2)
- Batch: 100 examples per epoch (or entire split if smaller)
- Training split: first N examples from train set (where N = test set size), split 60/40 into train/val
- The TV is initialized randomly and optimized from scratch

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


---

# Reproduction Milestones

**Current: core_claim**

## Stop Justification
- Completed at milestone `core_claim`.
