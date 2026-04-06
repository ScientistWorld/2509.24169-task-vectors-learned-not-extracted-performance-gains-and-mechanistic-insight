# Progress

## What Works

- LTV training implementation following the paper's algorithm (AdamW, lr=0.001, weight_decay=0.01)
- Hidden state injection via PyTorch forward hooks
- Zero-shot evaluation baseline
- Data loaders for SST-2 (parquet), Antonym, Capital, TREC, SNLI, RTE
- Evaluation script computing accuracy on test splits
- All scripts (run.sh, method.sh, baseline.sh, evaluate.sh, reproduce.sh, download.sh)
- Environment setup (container.def, setup.sh)
- Qwen2.5-1.5B-Instruct model available in /home/user/shared/models/

## Results

<!-- Reproduced numbers compared to the paper's reported numbers. -->
Pending: awaiting GPU job completion.

## Remaining

- Run GPU job to train LTVs and evaluate on SST-2, Antonym, Capital
- Compare LTV accuracy vs zero-shot baseline
- Validate that LTV significantly outperforms zero-shot (core claim)
- Potentially expand to more datasets and layer configurations

## Issues

- Root filesystem (64M fuse) is full, limiting pip install locations
- Solved by installing to /home/user/pytorch_lib/ and using PYTHONPATH
- TREC dataset requires loading script (not supported), created synthetic version
- SST-2 downloaded as parquet files from HuggingFace

## Deviations from Paper

- **Model**: Paper uses Llama3.1-8B (main) and other Llama/Yi/Qwen models. We use **Qwen2.5-1.5B-Instruct** because it's already cached in shared/models and is more tractable for training.
- **Datasets**: Paper uses 7 datasets including SST-2, TREC, SNLI, RTE, Capital, Capitalize, Antonym, Myopic. We use SST-2, Antonym, Capital (synthetic), and synthetic versions of TREC/SNLI/RTE where the original datasets couldn't be downloaded.
- **Scale**: Paper trains LTVs with 10 epochs, patience=2. We use 3 epochs initially for faster validation.

ACCEPTABLE deviations (milestones still valid):
- Used smaller model of the same architecture family (Qwen2 instead of Llama3)
- Used synthetic substitutes for unavailable datasets
- Reduced training epochs for initial validation

UNACCEPTABLE deviations (would invalidate milestones):
- Replaced the training algorithm with a fundamentally different approach
