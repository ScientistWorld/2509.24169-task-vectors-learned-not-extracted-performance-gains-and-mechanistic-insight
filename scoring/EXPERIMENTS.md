# Experiment Overview

This file is method-agnostic. It describes what each scored experiment is intended to establish, not how any method works internally.

## ltv_layer_sweeping_llama31_8b

This experiment tests whether a compact task-specific adaptation improves frozen-model classification accuracy over zero-shot prompting under fixed model and data conditions.

The current reproduced score is a scaled version of the paper's main accuracy comparison: it uses Qwen2.5-1.5B-Instruct on SST-2 and reports accuracy, gain over zero-shot, and task-specific trainable parameter count. The metric combination rewards real accuracy gains while discouraging improvements that come only from increasing task-specific parameter count.

The same experiment key is also used by the train/test split:

- The train slice scores the visible development artifacts.
- The held-out test slice scores separate artifacts with the same method identifiers.

Configuration-specific entries outside `experiments` are diagnostics only; they are not separate scored experiments.
