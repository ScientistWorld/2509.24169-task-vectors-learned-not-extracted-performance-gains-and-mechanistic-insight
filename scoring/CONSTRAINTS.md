# Scientist Constraints

A scientist agent will attempt to improve on your reproduced results.
These constraints define what the scientist must hold fixed, so that
any improvement reflects genuine methodological innovation — not just
throwing more resources at the problem.

## Model

The scientist must use **Qwen2.5-1.5B-Instruct** (or its weights) as the base model.
The model weights are loaded from `data/downloads/Qwen2.5-1.5B-Instruct/`, repopulated by `scripts/download.sh`.
- Architecture: Qwen2 (causal decoder-only Transformer)
- Parameters: ~1.5B
- Hidden dimension: 1536
- Num layers: 28
- Num attention heads: 12
- The scientist may NOT swap to a different model (e.g., Llama-3.2-3B, Qwen2.5-3B, etc.). Model switching does not demonstrate methodological improvement.

**Reasoning**: The paper's contribution is about the TV training method itself, not about model selection. Different models will naturally give different results; keeping the model fixed ensures comparisons reflect methodological improvements.

## Data

The scientist must use only the datasets provided in the evaluation:
- **SST-2**: Binary sentiment classification (positive/negative). JSON file at `data/sst2.json`.
- **Antonym** (exploratory only): Word-to-antonym transformation. Synthetic dataset created by the data loader.
- **Capital** (exploratory only): Country-to-capital mapping. Synthetic dataset created by the data loader.
- **TREC** (optional): 6-class question type classification. Synthetic dataset if used.
- **SNLI** (optional): Natural language inference. Synthetic dataset if used.
- **RTE** (optional): Textual entailment. Synthetic dataset if used.

No external datasets, no additional training data, no data augmentation.
The test split must not be used for training or validation.

**Reasoning**: The paper establishes baseline performance levels on these datasets. Using different datasets makes comparison meaningless.

## Training Procedure

TV training must follow the paper's optimization setup:
- Optimizer: AdamW
- Learning rate: 0.001
- Weight decay: 0.01
- Early stopping with patience ≥ 2
- Training/validation split following the paper's protocol (first N = test_size examples, 60% train, 40% val)

## Evaluation Protocol

- Evaluation on the test split only
- Accuracy = exact-match between predicted label and ground truth
- Report per-dataset accuracy and average across the datasets selected for the run; the packaged default run scores SST-2.
- Injection layer: mid-layer (50% of total layers = layer 14 for Qwen2.5-1.5B)
- Injection position: last token (position -1) unless testing flexibility

## Compliance Checklist

- [ ] Model is Qwen2.5-1.5B-Instruct (1.5B params), not a larger variant
- [ ] No external datasets beyond the provided ones
- [ ] Test split not used for training or validation
- [ ] AdamW optimizer with lr=0.001, weight_decay=0.01
- [ ] Early stopping with patience ≥ 2
- [ ] Accuracy reported on test split only
- [ ] No full fine-tuning or LoRA — only TV injection methods
