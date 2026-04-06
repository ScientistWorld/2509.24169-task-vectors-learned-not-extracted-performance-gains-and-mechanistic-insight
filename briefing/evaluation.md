# Evaluation

How success is measured. Describe only the metrics, targets, and evaluation procedure — do NOT describe the paper's method or how they achieved these results. Think of this as a general evaluation protocol for other scientists trying to solve the same problem, where they should not see this paper's solution.

## Metrics

- **Accuracy**: For classification tasks (SST-2, TREC, SNLI, RTE, Capital, Capitalize, Antonym), the primary metric is exact-match accuracy of the predicted label against the ground truth label. Higher is better.
- **Generation rating**: For generation tasks (Myopic), responses are rated on a 10-point scale for how well they reflect the myopic/far-sighted choice. Higher is better.
- **Cosine similarity**: For measuring task vector clustering/separability, average cosine similarity between same-task vs different-task vectors. Higher intra-task similarity and lower inter-task similarity is better.

## Baselines and Targets

### Reference Performance Levels

- **Zero-shot**: LLM prediction with no demonstrations (baseline, typically low accuracy)
- **ICL (in-context learning)**: LLM prediction with k-shot demonstrations (ground truth target)
- **Vanilla TV**: Task vector = difference between ICL and zero-shot last-token hidden states (prior work)
- **Function Vector (FV)**: Task vector = sum of selected attention head outputs from ICL runs (prior work)

For Llama3.1-8B on 7 tasks (SST-2, TREC, SNLI, RTE, Capital, Capitalize, Antonym):
- Zero-shot accuracy: ~50-65% depending on task
- ICL accuracy: ~75-90% depending on task
- Vanilla TV: modest improvement over zero-shot, degrades at late layers
- Function Vector: better than Vanilla TV, but still below ICL
- Trained Task Vector target: match or exceed ICL accuracy

## Evaluation Protocol

1. **Training**: Split each dataset into train/test portions as described in the paper (e.g., SST-2: first 10k train for demonstrations, first 1k test for evaluation; Capital: first 120 for training, remaining 97 for testing).
2. **TV Training**: Train the task vector on the training split, optimize for label prediction accuracy on a validation subset (early stopping with patience=2).
3. **Injection**: Inject the trained TV into specified layers/positions of zero-shot prompts and evaluate accuracy.
4. **Layer Sweeping**: For primary results, sweep across all model layers and report the average or best accuracy.
5. **Multiple Runs**: Report mean accuracy across all test examples. For key experiments, train with multiple random seeds and report average ± std.
6. **Datasets**: SST-2, TREC, SNLI, RTE (HuggingFace), Capital, Capitalize, Antonym, Myopic (synthetic or external sources as available).
