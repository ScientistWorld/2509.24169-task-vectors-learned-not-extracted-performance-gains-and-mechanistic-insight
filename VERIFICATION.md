# Verification Report (hardening iteration, 2026-12-19)

## State verified

- **Evaluators.**
  - `scripts/evaluate_test.sh` and `scripts/evaluate_train.sh` take no arguments, score every method directory under `checkpoints/`, and write `scoring/scores_test.json` / `scoring/scores_train.json`.
  - Every number comes from running the frozen model on the submitted vectors.
  - `eval/train` and `eval/test` share no code, and `eval/` never imports `method/`.
- **Fail closed** (checked in job `698e2032-9f2`):
  - malformed, missing, forged and empty submissions score 0;
  - an evaluator crash rewrites the output file with status `error` and exits 1.
- **Reproducibility.** Retraining the reference recipe with the same seed in a second job gave identical accuracies in every cell.
- **Paper direction** on the hidden test:
  - LTV beats Vanilla TV and zero-shot on the layer sweep (81.1 vs 38.0 / 38.0) and at position 4 (47.6 vs 38.0 / 38.0);
  - the margins are well beyond the seed spread (sd 0.6 and 2.4).
- **Ranking.**
  - The better variants beat the reference by +10.9 to +29.1 weighted.
  - The weaker variants, shortcuts and baselines all score below it.
  - No shortcut beats it on any single metric.
- **Validation.** `python3 validate.py --compare` passes.

## Limitations

See `HARDENING.md`, sections 4 and 9:
- a majority-label vector at position 4 is a residual risk;
- the test labels are public online;
- the GLUE test inputs remain in git history;
- the legacy red-team runs target the old evaluator.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: medium-high
