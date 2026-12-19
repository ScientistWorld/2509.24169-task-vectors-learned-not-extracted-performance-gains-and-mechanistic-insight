# Train/Test Evaluation Design Notes (current)

- **Visible slice** (`eval/train/`):
  - 872 SST-2 validation sentences;
  - TREC train_5500 rows 4,952–5,451 (500 questions, disjoint from the vector-training rows 0–499);
  - an ICL demonstration pool from training rows 1,000–1,999, used only for the informational 8-shot context number.
- **Hidden slice** (`eval/test/`):
  - SST-2 test, 1,821 labelled sentences (SetFit/sst2);
  - TREC-10 test, 500 questions.
  - The labels exist only in `eval/test/data/`.
- **Shared protocol.** Both evaluators use the same protocol, but each has its own copy of the code. `eval/train/evaluate.py` is generated from the test file by string substitution, changing only the slice name, data files and output path.
- **Artifact contract.** One `(1536,)` float vector per (task, layer, position) site. Sites are fixed by the evaluator: layers 0/7/14/21 at the last token, plus layer 14 at token index 4.
- **Ranked metrics.**
  - Primary: `accuracy` in each experiment.
  - Constraints: `worst_layer_accuracy` and `worst_task_accuracy`, coefficient 0.5.
  - Parameter count is a gate, not a metric.
- **Paper numbers.** They are in `scoring/reference.json` under `_paper_results` and `_paper_reported`, because they are on a different scale (Llama-3.1-8B, 9 tasks).
- **Further detail.** See `HARDENING.md` for the checks, and `briefing/evaluation.md` for the scientist-facing contract.
