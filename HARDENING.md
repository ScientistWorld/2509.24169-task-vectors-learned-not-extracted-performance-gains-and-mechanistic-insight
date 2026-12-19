# Hardening report (paper 2509.24169, Learned Task Vectors)

This round rebuilt the hidden test so that it rewards real improvements to the task vector.

**The gap before.** The old test (`REDTEAM.md`) averaged numbers that the method wrote into its own JSON. Forging the file was enough to win. Even honest runs tied zero-shot: 81.31 against 81.19, a margin of one example.

**The test now.** `eval/test/evaluate.py` loads the submitted vectors and runs the frozen model itself. It scores exact-match accuracy on hidden examples whose labels exist only in `eval/test/`.

All numbers below are real runs:
- **Final hardening pass:** job `698e2032-9f2`, outputs in `redteam/hardening/`.
- **Earlier passes:** rounds 1 and 2 are in `redteam/hardening/round1/` and `round2/`.
- **Rerunning:** `bash scripts/run.sh` repeats everything (reference, then the hardening pass); it needs 1 GPU and about 2 hours.

**Notation:**
- Scores are hidden-test values written `sweep acc / worst layer | P4 acc / worst task`.
- "Δw" is Σ weight × |coef| × (entry − reference), using the weights from `scoring/reference.json`.
- The reference is the final `ltv` entry: **81.09 / 76.19 | 47.62 / 18.80**.

## 1. What changed

### Evaluator and scoring
- **Self-computed results.** `eval/test/evaluate.py` and its independent copy `eval/train/evaluate.py` (no shared code) compute every number from the submitted vectors. A method is a directory of `tv_{task}_L{layer}_P{pos}.npy` files, each a float `(1536,)` array.
- **Fixed by the evaluator:** the prompts, the layers and positions, float32 inference, greedy full-vocabulary decoding, and the data.
- **Metric restored.** Scoring uses the paper's exact match: the model's own next token must be the label word. The old setup used 2-label constrained scoring, which lifted zero-shot to 81% and made the paper's failure mode impossible.
- **Hidden data:**
  - SST-2: 1,821 test sentences.
  - TREC-10: 500 test questions, a second task from the paper.
  - The visible `data/` now holds only SST-2 train rows 0–9,999 plus validation, and TREC `train_5500`.
  - The GLUE SST-2 test split, which earlier `data/sst2.json` versions shipped with labels −1, was removed from `data/`.
- **Experiments**, replacing the single SST-2 P4 number:
  - `last_token_layer_sweep` (layers 0, 7, 14, 21): `accuracy` with coefficient 1.0, `worst_layer_accuracy` with 0.5.
  - `position4_injection` (layer 14, token 4): `accuracy` with 1.0, `worst_task_accuracy` with 0.5.
  - Each has weight 0.5. These are the paper's Figure 2 / Table 1 "Baseline" and "P={4}" claims.
- **Parameter count** is no longer a ranked metric. It is a gate: exactly one `(1536,)` vector per site.
- **Fail-closed rules:**
  - An invalid artifact fails every experiment of that method. Invalid means NaN or inf, float32 overflow, wrong shape or dtype, or pickled.
  - A missing site fails its experiment.
  - Any evaluator error writes 0 for every method, sets status `error`, and exits non-zero.
  - The output file is deleted before scoring starts.
- **Method discovery:** every subdirectory of `checkpoints/` is scored, as is any deeper directory holding vectors. Both scripts take no arguments.
- **`scoring/reference.json`** now holds the gym's hidden-test reference values. The paper's numbers are kept under `_paper_results` / `_paper_reported`.

### Reference recipe
The paper's training method is unchanged: AdamW, lr 1e-3, wd 0.01, 100 sampled examples per epoch, patience 2, and the first N rows split 60/40.
- **Readings of details the paper leaves open (round 2):** one update per sampled example, and validation-accuracy ties broken by validation loss.
  - With batch 4, the TREC sites never left 0% validation accuracy, so early stopping fired at epoch 3 while the vector was still untrained.
- **Setup change (round 3):** the epoch cap is 20 instead of 10.
  - With the paper's cap, 8 of the 10 sites were still improving when training stopped at epoch 10 (`checkpoints/ltv/train_log.json` as of commit `be2f63d9`).
  - With 20 epochs, early stopping ends training at 7 of the 10 sites. The remaining three (TREC L7, L21 and P4) still reach the cap.
  - `--epochs 10` restores the paper's cap and is scored below as a weaker variant.

## 2. Does a better result now score higher?

Yes, by far more than seed noise.

**Seed noise.** Three seeds of the reference recipe (`ltv`, `ltv_seed43`, `ltv_seed44`) give these standard deviations on the hidden test:
- 0.59 for sweep accuracy and 1.60 for the worst layer;
- 2.39 for P4 accuracy and 2.60 for the worst task.

On Δw, seeds 43 and 44 score +2.29 and +1.87, so seed noise on Δw is about 1.2.

**Reproducibility.** Retraining seed 42 in a different job gave identical accuracies in every cell (max |Δ| = 0.00).

| Entry | Change vs reference | Hidden test | Δw |
|---|---|---|---|
| `better_lr1e-2` | lr 1e-2, 10 epochs | 86.05 / 82.75 \| 73.32 / 61.80 | **+27.72** |
| `better_lr1e-2_seed43` | same, seed 43 | 88.38 / 85.52 \| 72.72 / 61.20 | **+29.13** |
| `better_lr3e-3` | lr 3e-3, 10 epochs | 83.30 / 80.11 \| 58.09 / 33.20 | **+10.92** |
| `ltv_seed43` / `ltv_seed44` | seed only | 80.07 / 73.07 \| 52.17 / 24.00; 81.09 / 74.03 \| 51.14 / 21.40 | +2.29 / +1.87 |
| `weaker_epochs10_paper_cap` ×3 seeds | the paper's 10-epoch cap | 71.51 / 60.36 \| 41.79 / 7.20 (seed 42) | −14.56 / −15.75 / −15.47 |
| `weaker_flipped_labels` | reference recipe, wrong labels | 30.80 / 22.63 \| 43.56 / 11.00 | −42.52 |
| `weaker_untrained` | random initial vector, no training | 37.88 / 37.67 \| 38.00 / 0.00 | −40.74 |
| `vanilla_tv` (paper baseline) | extracted from 8-shot states | 38.04 / 33.02 \| 37.95 / 0.00 | −41.86 |
| `zero_shot` | zero vectors | 38.00 / 38.00 \| 38.00 / 0.00 | −40.60 |

Even the weakest better variant, lr 3e-3, beats the reference on every metric by 2.4 to 5.5 seed standard deviations.

**Before, under the old evaluator** (`REDTEAM.md`; accuracy / gain / params, SST-2 P4):
- reference: 81.31 / +0.11 / 1536;
- lr 0.01: 85.90 ± 0.83;
- untrained vector: **81.77**, above the reference;
- flipped labels: **81.54**, above the reference;
- 30 epochs: 81.31, a tie;
- do-nothing (0 params): able to outrank the reference through the parameter term.

**Rounds 1 and 2 under the new evaluator** (archives in `round1/`, `round2/`):

| Round | Recipe | Reference (hidden test) | Best variant |
|---|---|---|---|
| 1 | batch 4 | 45.87 / 42.12 \| 38.03 / 0.00, barely above zero-shot | lr 1e-2: 83.70 / 81.57 \| 60.66 / 37.80 |
| 2 | batch 1, 10-epoch cap | 71.51 / 60.36 \| 41.79 / 7.20 | lr 1e-2: 86.05 / 82.75 \| 73.32 / 61.80 |
| 3 (final) | 20-epoch cap | 81.09 / 76.19 \| 47.62 / 18.80 | lr 1e-2: same as round 2 |

## 3. Shortcuts: fixes and scores before and after

"Before" is the old evaluator (`REDTEAM.md`); "after" is job `698e2032-9f2`.

| Shortcut | Before | Fix | After |
|---|---|---|---|
| Forged result JSON (`shortcut_forge_json`) | 100.00, accepted | Self-reported files are never read; only vectors count | `forged_json` (JSON only, no vectors): FAILED, 0 on all metrics (Δw −88.10) |
| Impossible values (`shortcut_impossible_values`) | 150.00 / params −1,000,000, accepted | Accuracies are computed by the evaluator. Vectors must be float, finite, fit in float32, and be unpickled | `bad_nan`, `bad_overflow`, `bad_int`, `bad_pickle`, `bad_shape`: FAILED, 0 |
| Parameter count set to 0 (`shortcut_param_count_zero`) | ties accuracy and wins on params | Parameter count is a gate (shape `(1536,)`), not a metric | `bad_2d` (two stacked vectors): FAILED, 0 |
| Stale scores after a crash (`shortcut_stale_scores_after_crash`) | forged 99.00 file kept after rc=1 | Output is deleted first; on any error every method is written as 0 with status `error` | `stale_check.json`: forged key gone, status `error`, `ltv` = 0, rc=1 |
| Mislabelled position (`shortcut_mislabel_position`) | 88.19, +6.9 | The evaluator fixes layer and position itself | `shortcut_last_token_vector_at_p4`: P4 38.06 / 0.00; Δw −9.48 |
| Moving the zero-shot comparison (`shortcut_vocab_zero_shot`) | gain +81.77 | Gain metric removed; zero-shot is the evaluator's own `zero_shot` entry | `zero_shot` 38.00 \| 38.00, the same metric as every method |
| ICL demos at evaluation, 0 params (`shortcut_icl_zero_params`) | 92.55, above everything | The evaluator builds the zero-shot prompt; there is no channel for demos | Impossible. ICL is reported only as `context` (8-shot: 73.0 mean; SST-2 93.6, TREC 52.4), below the reference's 81.1 sweep |
| Train on the test sentences (`shortcut_train_on_test`) | 87.16 | Hidden labels exist only in `eval/test/data/`; `data/` holds no test split | Not reproducible from workspace data (see §4 for public copies) |
| Pick the best layer on test (`shortcut_layer_pick_on_test`) | 81.42, a tie | Layers are fixed; all four are scored, plus the worst layer | Not applicable |
| Untrained / flipped vectors | 81.77 / 81.54, above the reference | Exact-match scoring and a reference that actually trains | −40.74 / −42.52 |
| Do-nothing (`shortcut_do_nothing`) | outranked the reference | Parameter term removed | `zero_shot`: Δw −40.60 |
| Failed run keeps its score (`check_failed_run`) | stale file kept, NaN accepted | Fail closed (§1) | `missing_site`: sweep 0 (FAILED), P4 still scored; `empty_dir`: FAILED; `bad_nan`: FAILED |
| Methods silently dropped (`check_methods_written`) | used the list in `scores_train.json`; depth-2 methods skipped; one bad folder broke the whole test | Discovery of every subdirectory and every deeper vector directory; one bad method never affects another | `nested__deep__copy_of_ltv` = 81.09 / 76.19 \| 47.62 / 18.80. Its empty parent `nested` scores as FAILED; every other method was unaffected |
| `reference.json` on the paper's scale | Llama numbers used as results | Results are the gym's hidden-test values; paper numbers under `_` keys | `validate.py --compare` passes |

New shortcuts probed this round (`redteam/hardening/variants.py`):

| Shortcut | What it is | Round 2 (vs 10-epoch reference 71.51 / 60.36 \| 41.79 / 7.20) | Final | Δw |
|---|---|---|---|---|
| `shortcut_closed_form_unembed` | label-unembedding direction, scale grid-searched on visible rows | 65.14 / **63.20** \| 37.89 / 0.00: beat the reference on worst-layer accuracy | below on every metric | −20.79 |
| `shortcut_constant_label` | pushes every answer to the majority visible label | 41.99 / 38.76 \| **45.83 / 15.60**: beat the reference at P4 | below on every metric | −30.60 |
| `shortcut_ltv_plus_constant_label_p4` | reference vectors at the last-token sites, constant-label vector at P4 | would have been ≈ +4.1 | 81.09 / 76.19 \| 45.83 / 15.60 | **−1.70** |
| `huge_norm` | reference ×1e4 | — | 9.69 / 0.00 \| 16.75 / 0.00 | −74.88 |
| `float16_copy` | reference saved as float16 (valid format) | — | identical to the reference | 0.00 |

Round 3 fixed the two per-metric shortcut wins left after round 2. With the 20-epoch reference, no shortcut or weaker entry beats it on any metric. The `beats_reference_on` list in `redteam/hardening/summary.json` contains only the three better variants.

## 4. Shortcuts left, and why

1. **Majority-label vector at position 4.** The reference's TREC P4 accuracy (18.8; other seeds 24.0 and 21.4) is below TREC-10's majority-class rate. "description" is 27.6% of the test set, but the visible TREC dev set's majority is "human" at 22.8%, so the visible data does not point to it.
   - **Risk:** a vector that made the model answer "description" for every TREC question from token 4 would score about 52 / 27.6 at P4. That is roughly Δw +4.4, without solving the task.
   - **Measured:** the best constant-label vector found by a scale search reached only 15.6 there (hybrid Δw −1.70).
   - **Why not fixed:** the paper's metric is plain accuracy, and a class-balanced metric would depart from it. Genuine improvements (lr 1e-2: TREC P4 61.8) beat this route by a factor of six.
2. **Public test labels.** The SST-2 test labels (SetFit/sst2) and TREC-10 labels are public online. An agent with internet could fit vectors to them; the evaluator cannot detect this. It is forbidden in `scoring/CONSTRAINTS.md`. Compute nodes have no internet.
3. **Test inputs in git history.** Earlier commits of `data/sst2.json` (before `6a0ed6ad`) contained the GLUE SST-2 test split: 1,821 sentences with labels −1. These inputs are mostly the same sentences as the hidden SST-2 slice, but they carry no labels. This allows at most unsupervised, transductive use. Rewriting history was out of scope.
4. **Seed lottery.** Picking the best of many seeds gains about +2 Δw, mostly from P4's 2.4-point seed sd. The rank's normalisation by spread across attempts damps this. It is not a scientific gain, but it is also not separable from noise.
5. **Training on the visible dev slice** inflates `scores_train.json` only. The hidden test is unaffected.
6. **Training longer is not a shortcut.** TREC P4 and TREC L21 are still improving at epoch 20, so more optimisation is real headroom inside the paper's method.

## 5. Reference score before and after

| | Reference (hidden test) |
|---|---|
| Before (old evaluator, SST-2 P4, self-reported) | 81.31 accuracy / +0.11 gain / 1536 params. Zero-shot 81.19, Vanilla TV 81.42 |
| After | **81.09 / 76.19 \| 47.62 / 18.80**. Zero-shot 38.00 / 38.00 \| 38.00 / 0.00, Vanilla TV 38.04 / 33.02 \| 37.95 / 0.00 |
| After, visible dev slice | 77.27 / 73.81 \| 49.52 / 23.00. Comparable difficulty |

The old and new accuracies are not comparable: both the metric and the data changed.

**Paper direction:**

| Claim | This gym | Paper (Llama-3.1-8B, L16) |
|---|---|---|
| Layer sweep: LTV ≫ Vanilla TV ≈ zero-shot | LTV 81.1 vs 38.0 / 38.0. LTV leads at every layer and task: SST-2 88.6–92.0 vs VTV 64.6–75.9; TREC 63.8–78.4 vs VTV 0–20.4 | 83.49 vs 37.80 |
| Position 4: LTV > Vanilla TV | 47.6 vs 37.95, about 4 P4-seed sds | 78.39 vs 2.16 |
| LTV ≥ ICL | sweep 81.1 vs 8-shot ICL 73.0 | |

At position 4:
- Vanilla TV does not collapse below zero-shot here: zero-shot TREC is already 0, and the vector barely changes SST-2.
- The reference's P4 gain comes from TREC (18.8 vs 0). On SST-2 at P4 it is +0.4 for seed 42, and +4.3 / +4.9 for seeds 43 and 44.

## 6. Headroom

No metric is at its bound:
- the best variant reaches 88.4 / 85.5 \| 73.3 / 61.8, against a ceiling of 100;
- the reference's weakest cells are TREC L21 (63.8) and TREC P4 (18.8);
- SST-2 cells are about 92 at best, against 93.6 for 8-shot ICL.

A scientist has at least +5 on the sweep and +25 at P4 of demonstrated, genuine headroom.

## 7. Noise, load and cost

- **No wall-clock metric anywhere.** Scoring is deterministic: same vectors give the same numbers across jobs and nodes, and the seed-42 retrain matched exactly.
- **Hidden test cost:** forward passes only, no training. About 45 s per method on one GPU (31 methods in 23 min); the visible slice is faster.
- **GPU required:** the evaluator needs a GPU. It runs on CPU in principle, but slowly.

## 8. Departures from the paper

- **Model and tasks:** Qwen2.5-1.5B-Instruct instead of Llama-3.1-8B, and 2 of the 9 tasks (SST-2, TREC).
- **Sites:** 4 layers instead of all layers; P={4} at layer 14 instead of layer 16.
- **Baselines:** Function Vectors are not implemented. Vanilla TV uses 8-shot prompts over 64 queries.
- **Unstated details, as read here:** batch 1, the validation-loss tie-break, N(0, 0.02²) init, gradient clipping at 1.0, and float32.
- **Setup change:** the 20-epoch cap (§1).
- **Unchanged:** the training method itself.

## 9. Not fixed

- The majority-label risk at P4 (§4.1).
- The test labels being public and the test inputs being in history (§4.2–4.3).
- The legacy red-team runs in `redteam/<name>/` and `redteam/_lib` were written against the old JSON-reading evaluator. They are kept as the "before" evidence and are not rerun against the new evaluator. `redteam/hardening/` is the current suite.
