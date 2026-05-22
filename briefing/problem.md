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
