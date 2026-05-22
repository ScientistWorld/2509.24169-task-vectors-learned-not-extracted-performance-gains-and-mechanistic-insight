# Train/Test Evaluation Design Notes

## Checked

- Reviewed `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` side by side. The train wrapper calls `eval/train/evaluate.py` and writes `scoring/scores_train.json`; the test wrapper calls `eval/test/evaluate.py` and writes `scoring/scores_test.json`.
- Checked for hardcoded method defaults. The evaluators discover artifact roots from `checkpoints/` and immediate subdirectories rather than scoring a fixed method name.
- Checked leakage patterns. The test evaluator duplicates the small parser and does not import from `eval/train/`; the train evaluator does not import from `eval/test/`.
- Checked for paper-agreement metrics in `scoring/reference.json`. None of the active metrics are shaped as deviation from published values.
- Checked that `scoring/scores_train.json` and `scoring/scores_test.json` are absent.
- The paper path in the prompt was stale; the local copy used for context is `paper/2509.24169.md`.

## Changed

- Fixed a design weakness where both train and test collapsed the available artifacts to a single middle layer. The train slice now scores all available last-token layer-sweep artifacts for the visible configuration, which better matches the paper's layer-sweep claim and makes visible metric gaming against one layer less useful.
- Applied the same all-matching-artifacts scoring rule to the held-out position-4 test slice. This preserves the artifact-only method interface while letting future runs include more held-out layers without evaluator changes.
- Updated train/test score metadata descriptions to describe the actual slice semantics.
- Added required `description` fields to all nonzero metric entries in `scoring/reference.json`.

## Runtime Concerns for Next Iteration

- The current checked-in held-out position-4 artifacts contain only one scored layer, while the visible last-token artifacts contain multiple layers. The evaluator now supports multiple held-out layers if future method runs produce them, but the next runner should watch whether this imbalance makes the test slice noisier than the train slice.
- The train/test evaluators are intentionally artifact-only. If a future method changes the artifact schema, it must still emit `results_*.json` files with zero-shot and method accuracies for each scored dataset/layer/position.
- `eval/evaluate.py` remains the original single-score evaluator and is outside this iteration's train/test split edits. It still contains older mid-layer diagnostic logic; the split wrappers do not call it.
