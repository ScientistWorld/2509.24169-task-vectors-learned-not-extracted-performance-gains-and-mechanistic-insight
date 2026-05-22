# Research Direction

## Problem Space

Future work should improve compact task adaptation for frozen causal language models. The goal is to produce small task-specific artifacts that improve prediction quality without changing base-model weights or using large task prompts at evaluation time.

## Allowed Direction

Scientists may explore methods that:

- Learn, extract, compose, regularize, or otherwise construct compact task-specific artifacts.
- Improve robustness across task configurations while keeping the base model fixed.
- Reduce task-specific parameter count without sacrificing accuracy.
- Analyze when compact adaptations succeed or fail under the provided evaluation protocol.

## Fixed Boundaries

The benchmark is not a general model-selection contest. Improvements should come from better adaptation methodology under the fixed model/data/evaluator setup.

Out-of-scope changes include:

- Switching to a larger or different base model.
- Full fine-tuning of the base model for the scored comparison.
- Directly manipulating evaluator outputs or hardcoding predictions.
- Adding external labeled examples or replacement datasets.
- Optimizing for wall-clock runtime as a scored metric.

## Why This Direction

Compact frozen-model adaptation is useful when task behavior must be adjusted cheaply, reproducibly, and with clear parameter accounting. The current gym provides a small but nontrivial setting where future agents can test whether their adaptations improve accuracy beyond zero-shot while respecting the compactness constraint.
