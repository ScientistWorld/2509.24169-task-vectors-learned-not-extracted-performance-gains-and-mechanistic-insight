# Progress

## What Works

- LTV training implementation following the paper's algorithm (AdamW, lr=0.001, weight_decay=0.01)
- Hidden state injection via PyTorch forward hooks
- Zero-shot evaluation baseline
- Candidate-label scoring for task accuracy, matching label-probability evaluation rather than unconstrained vocabulary argmax
- Artifact-only evaluator in `eval/` that does not import from `method/`
- Data loaders for SST-2 (parquet), Antonym, Capital, TREC, SNLI, RTE
- Evaluation script computing accuracy on test splits
- All scripts (run.sh, method.sh, baseline.sh, evaluate.sh, reproduce.sh, download.sh)
- Environment setup (container.def, setup.sh)
- Qwen2.5-1.5B-Instruct model is used through `data/downloads/Qwen2.5-1.5B-Instruct`

## Results

<!-- Reproduced numbers compared to the paper's reported numbers. -->
Pending: awaiting GPU job completion.

## Remaining

- Run GPU job to train LTVs and evaluate on held-out SST-2, Antonym, Capital
- Compare LTV accuracy vs zero-shot baseline
- Validate that LTV significantly outperforms zero-shot (core claim)
- Potentially expand to more datasets and layer configurations

## Issues

- Root filesystem (64M fuse) is full, limiting pip install locations
- Solved by installing to /home/user/pytorch_lib/ and using PYTHONPATH
- TREC/SNLI/RTE are not part of the first submitted run.
- SST-2 is stored as tracked JSON for offline compute use.

## Deviations from Paper

- **Model**: Paper uses Llama3.1-8B (main) and other Llama/Yi/Qwen models. We use **Qwen2.5-1.5B-Instruct** because it is a smaller open-weight causal LM that is tractable within the GPU budget.
- **Datasets**: Paper uses 7 accuracy datasets plus Myopic. The first submitted run uses SST-2 plus small Capital and Antonym task sets to validate the core computation under the budget.
- **Scale**: Paper reports Llama3.1-8B as the main model. The first run uses Qwen2.5-1.5B-Instruct, a smaller open-weight causal LM, with the same trained-vector injection procedure.

ACCEPTABLE deviations (milestones still valid):
- Used smaller model of the same architecture family (Qwen2 instead of Llama3)
- Used synthetic substitutes for unavailable datasets
- Reduced training epochs for initial validation

UNACCEPTABLE deviations (would invalidate milestones):
- Replaced the training algorithm with a fundamentally different approach
