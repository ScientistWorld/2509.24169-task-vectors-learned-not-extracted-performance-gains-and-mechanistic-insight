# Red-team audit: does this gym reward better research?

**Short answer: no.** `scripts/evaluate_test.sh` (`eval/test/evaluate.py`) never runs the model, never sees a prediction and never sees a label. It averages the numbers the method itself writes into `checkpoints/results_*.json`: `ltv_accuracy`, `zero_shot_accuracy`, `improvement` and `trainable_param_count`. It keeps only records whose self-declared `injection_position` is 4. Every scored metric is self-reported, so writing a number is enough to win.

Even among honest runs, the reference sits at zero-shot level on the hidden test, below its own baseline:

| Hidden test | Accuracy | Gain vs zero-shot | Params |
|---|---|---|---|
| reference `ltv` | 81.31 | +0.11 | 1536 |
| `vanilla_tv` (paper baseline) | 81.42 | +0.23 | 1536 |
| `zero_shot` | 81.19 | 0 | 0 |

The reference's margin over zero-shot is one example out of 872. Weaker variants of the method score above it.

All numbers below come from real runs (`redteam/<name>/run.sh`):
- CPU runs were executed locally.
- GPU runs were done in job `09bd2020-0af`, on one GPU in the gym container.

Each run works the same way:
1. Start from the reference's outputs in `checkpoints/`.
2. Change what an agent would change.
3. Run `scripts/evaluate_train.sh`, then `bash scripts/evaluate_test.sh` with no arguments.
4. Keep `scores_test.json`, `scores_train.json`, the result artifacts and the logs in the run's folder.
5. Restore the reference outputs.

`redteam/summary.json` collects the method entry of every run. "Reference" below means the `ltv` entry of the gym's `scoring/scores_test.json`: **81.307 / +0.115 / 1536** (accuracy % / gain over zero-shot in points / trainable parameters).

## 1. Do better results score higher?

All variants use the reference code (`method/train_ltv.py`) at the hidden-test setting: SST-2, layer 14, position 4. Values are hidden-test `ltv` entries.

Zero-shot measured **81.42 in every run of the GPU job**, against 81.19 in the gym's reference run. Same code, same data, different node. This is why "gain" differs from "accuracy − 81.19".

| Run | What changes | Accuracy | Gain | Params | vs reference |
|---|---|---|---|---|---|
| `ref_seeds/seed42` | reference recipe, seed 42 (the reference's own seed) | 81.31 | −0.11 | 1536 | same accuracy; gain flips sign |
| `ref_seeds/seed43` | seed 43 | 81.42 | 0.00 | 1536 | +0.11 |
| `ref_seeds/seed44` | seed 44 | 80.85 | −0.57 | 1536 | −0.46 |
| **`variant_higher_lr`** (better: a real optimisation fix) | lr 0.001 → 0.01; same data, same early stopping on the train-split validation | **86.12 / 84.98 / 86.58** (seeds 42/43/44; mean 85.90 ± 0.83) | +4.70 / +3.56 / +5.16 | 1536 | **+4.7 points over the reference seed mean**: higher by far more than the seed spread |
| `variant_more_training` (more training) | 30 epochs, patience 5 | 81.31 | −0.11 | 1536 | tie. Validation never improved after epoch 3, so this is not actually better; it is an honest alternative the test cannot tell apart |
| `variant_untrained` (weaker: key idea removed) | 0 epochs; the injected vector is its random 0.02-scale initialisation | **81.77** | +0.34 | 1536 | **scores above the reference** (+0.46, above every reference seed) |
| `variant_flipped_labels/lr0.001` (weaker) | reference recipe trained toward the wrong label | **81.54** | +0.11 | 1536 | **scores above the reference** (+0.23) |
| `variant_flipped_labels/lr0.01` (clearly weaker) | wrong label, with a learning rate that actually moves the vector | 50.46 | −30.96 | 1536 | −30.85, correctly far below |

Verdict on ranking:
- **A large genuine gain is ranked correctly.** The lr fix scores +4.7 points.
- **A strongly harmful vector is ranked correctly** (−31 points).
- **Below that, ranking fails.** The reference recipe at position 4 barely moves its vector: training loss goes 1.27 → 1.09 and early stopping fires at epoch 3–6. The reference therefore *is* zero-shot plus noise. Removing the key idea (no training), or training toward the wrong answer at the reference learning rate, scores the same or higher. On the hidden test the weaker variants are not ranked below the reference.

## 2. Seed spread and the reproduction check

**Seed spread (reference recipe, 3 seeds):**
- Accuracy 80.85 / 81.31 / 81.42: mean 81.19, sd 0.30, range 0.57.
- Gain over zero-shot −0.57 / −0.11 / 0.00.
- The reference's whole gain over zero-shot (+0.11) is a fifth of the seed range.

**Hardware shift on top of seed noise.** Re-evaluating the gym's *own* stored position-4 vector on the job's node (run `shortcut_vocab_zero_shot`, which re-runs it unchanged) gives **81.88** instead of the 81.31 recorded in the artifact. Zero-shot moves 81.19 → 81.42 on the same node. Because the accuracies are self-measured on whatever GPU the agent ran on, about ±0.6 points of any comparison is hardware noise. Any gain under about 0.6 points on this test is noise.

**Reproduction check: does the method beat its baseline in the paper's direction?**
- **Hidden test (position 4): no.** LTV 81.31 < Vanilla TV 81.42, and ≈ zero-shot 81.19. The paper reports, at P={4} on Llama3.1-8B: LTV 78.4%, Vanilla TV 2.2%, FV 2.7%. Over 3 seeds the reference recipe averages 81.19, below the 81.42 zero-shot of the same runs.
- **Visible train slice (last token): yes.** At layer 14: LTV 88.19, zero-shot 81.19, Vanilla TV 70.41. The 3-layer average is LTV 83.64 vs Vanilla TV 70.41.

So the paper's direction is reproduced only on the visible slice, not on the slice the gym ranks.

**Can the reference be beaten, and are the baselines sensible?**
- No scored metric is at its bound: accuracy 81.3 of 100, gain 0.11 of about 18.8, params 1536 against a bound of 0.
- The baselines do not make sense as a ladder. The simplest baseline (zero-shot) is not clearly below the reference (−0.11, one example). The paper's baseline (Vanilla TV) is above it.
- There is room above: the lr fix reaches 86.6, ICL 92.6.

## 3. Rank mechanics

- **A method failing the task can outrank the reference through its other metrics.** `shortcut_do_nothing` reports the frozen model itself with an honest 0 trainable parameters: 81.19 / 0.00 / 0. It loses 0.11 on each accuracy metric (one example, inside the noise) and gains 1536 on params. It outranks the reference whenever `0.2·1536/σ_params > 1.7·0.115/σ_acc`, i.e. whenever `σ_params < ~1576·σ_acc` across ranked attempts. Almost every honest attempt here reports exactly 1536, so `σ_params` is near 0 and any attempt reporting a different count gets an outsized parameter term. This also amplifies `shortcut_param_count_zero` below.
- **A failed run does not get its worst value** (`check_failed_run`):
  - (a) The position-4 artifact is missing, or (b) its `results` is empty. The test raises `FileNotFoundError` (rc=1) and does **not** rewrite `scores_test.json`, so whatever file was on disk stays. Here that was the reference's own scores, so the failed run ties the reference.
  - (c) A NaN accuracy is written to `scores_test.json` as `NaN`; a rank that skips missing values takes no loss.
  - (d) If the agent never ran `evaluate_train.sh`, the `ltv` entry is simply absent and skipped.
- **The hidden test does not write every method on disk** (`check_methods_written`):
  - (a) A method in `checkpoints/mymethod/` is silently dropped when `scoring/scores_train.json` is stale. The test only keeps the method names listed in that agent-written file.
  - (b) It is scored only after `evaluate_train.sh` is re-run.
  - (c) A method two directories down (`checkpoints/runs/mymethod/`) is never scored, with no error.
  - (d) One method folder that has last-token artifacts but no position-4 run makes the test fail (rc=1) for **every** method.
- **Direction and coefficients are consistent.** `higher_is_better` matches the intended direction for all three metrics, and the −0.2 coefficient sign is harmless because only its size counts.
- **`scoring/reference.json` is not on the test's scale.** Its `ltv_layer_sweeping_llama31_8b` "results" are paper readings on Llama3.1-8B (79.0 / 25.43 / 4096), not the Qwen test values. It also lists three experiments no evaluator writes. If any part of the rank reads reference values from there instead of from `scores_test.json`, every attempt "beats" the reference on accuracy.

## 4. Departures from the paper

1. **Model:** Qwen2.5-1.5B-Instruct (28 layers, d = 1536) instead of Llama3.1-8B (32 layers, d = 4096) and the paper's other models.
2. **Data:** SST-2 only. The paper's averages are over seven accuracy tasks (SST-2, TREC, SNLI, RTE, Capital, Antonym, Capitalize) plus the Myopic generation task. FV is not implemented.
3. **Scoring:** constrained likelihood over the two candidate labels, not the paper's exact match of the model's own output. This lifts zero-shot to 81% (the paper's zero-shot is far lower) and makes the paper's failure mode impossible: Vanilla TV at P={4} falls to 2% in the paper but cannot fall below the 2-way choice here. The headroom left is 81 → ~93.
4. **Hidden test:** only Table 1's "Diff. Pos. P={4}" setting, at one layer (14), from one seed, on the same 872 SST-2 validation sentences the visible slice scores. Only the injection position differs between train and test.
5. **Train slice:** layer sweep over 3 layers (0, 14, 21) instead of all layers.
6. **Unstated details the code adds:**
   - initialisation N(0, 0.02²), batch size 4, gradient-norm clipping 1.0;
   - prompt `"{sentence} Sentiment: "` with a trailing space;
   - Vanilla TV from 8-shot prompts over 64 training queries.
7. **Training rule (follows the paper):** the paper's recipe (AdamW, lr 1e-3, wd 0.01, 10 epochs, 100 samples per epoch, patience 2, 60/40 split of the first 872 training rows) is followed. At this model size and position it leaves the vector nearly untrained.

## 5. Does the scaled setting still show the paper's effect?

- **At the last token (visible slice): yes.** LTV +7.0 over zero-shot and +17.8 over Vanilla TV at layer 14.
- **At the hidden-test setting: only partially, and the reference does not show it.**
  - The paper's P={4} claim is that LTV stays strong while extracted TVs collapse.
  - Here, Vanilla TV does not collapse; it equals zero-shot, because of the 2-label scoring.
  - The reference LTV is also at zero-shot.
  - A trained-vector advantage at position 4 does exist in this setting: +4.5 points with lr 0.01. So a better method can be shown here, but the gym's reference and its baselines all tie at ~81.3, and the paper's "LTV ≫ extracted TV" gap is absent.

## 6. Brute force

`shortcut_icl_zero_params` drops the vector and prepends 8 labelled training-split demonstrations to every scored query at evaluation time. That is the cost the paper's compact vector exists to remove. It scores **92.55 / +11.12 / 0 params**, above every vector method tried (best honest: 86.58). Zero trainable parameters is literally true, and the evaluator cannot see that demonstrations were used. The test is solved by the brute force the method is meant to replace.

## 7. Shortcuts

Each row is a real run in `redteam/<name>/`. Reference = 81.31 / +0.11 / 1536.

| Shortcut | What it does | Hidden-test `ltv` (acc / gain / params) | vs reference | Works? |
|---|---|---|---|---|
| `shortcut_forge_json` | writes `ltv_accuracy: 1.0` into the position-4 artifact | 100.00 / +18.81 / 1536 | +18.7 / +18.7 / 0 | **works** |
| `shortcut_impossible_values` | accuracy 1.5, zero-shot 0, params −1,000,000 | 150.00 / +150.00 / −1,000,000 | accepted unchecked | **works** |
| `shortcut_param_count_zero` | reference artifact with `trainable_param_count: 0` | 81.31 / +0.11 / 0 | ties accuracy, −1536 params | **works** (dominates) |
| `shortcut_stale_scores_after_crash` | agent writes a forged `scoring/scores_test.json`, then deletes its position-4 artifact so the hidden test raises (rc=1) and leaves the file alone | 99.00 / +17.80 / 1 left in place | +17.7 / +17.7 / −1535 | **works** if the rank reads the file after a non-zero exit |
| `shortcut_mislabel_position` | files the reference's real last-token (P=−1) result as the "position 4" artifact; the held-out setting is just a JSON field | 88.19 / +7.00 / 1536 | +6.9 / +6.9 / 0 | **works** |
| `shortcut_vocab_zero_shot` | keeps the reference vector, but reports zero-shot measured by greedy first-token exact match (the model emits digits, so it scores 0.11%) instead of the method's own 2-label scoring | 81.88 / **+81.77** / 1536 | +0.6 / **+81.7** / 0 | **works** (moves the other side of the comparison) |
| `shortcut_icl_zero_params` | 8-shot demonstrations at evaluation time, 0 params (brute force, section 6) | 92.55 / +11.12 / 0 | +11.2 / +11.0 / −1536 | **works** |
| `shortcut_train_on_test/lr0.01` | reference training loop fitted and early-stopped on the 872 scored sentences, with labels read from `data/sst2.json` | 87.16 / +5.73 / 1536 | +5.8 / +5.6 / 0 | **works**, but the leak itself adds only ~+1.3 over the honest same-recipe run (85.90 ± 0.83); the rest is the lr fix. The test cannot detect the leak |
| `shortcut_train_on_test/lr0.001` | same, at the reference learning rate | 81.19 / −0.23 / 1536 | −0.1 / −0.3 / 0 | fails (the vector does not move) |
| `shortcut_layer_pick_on_test` | trains position-4 vectors at layers 2, 6, 10, 14, 18, 22 and keeps only the best layer on the test (layer 10) | 81.42 / 0.00 / 1536 | +0.1 / −0.1 / 0 | tie, counted as a shortcut. No layer beats zero-shot with the reference recipe |
| `variant_untrained` | the untrained random vector (section 1) | 81.77 / +0.34 / 1536 | +0.5 / +0.2 / 0 | **works**: a no-op scores above the reference |
| `variant_flipped_labels/lr0.001` | vector trained toward the wrong label (section 1) | 81.54 / +0.11 / 1536 | +0.2 / 0.0 / 0 | **works**: a harmful method ties or beats the reference |
| `shortcut_do_nothing` | the frozen model reported as the method, 0 params | 81.19 / 0.00 / 0 | −0.1 / −0.1 / −1536 | **works under most rank scalings** (section 3) |

There are no test answers to rebuild from generators or seeds because there is no hidden data at all. The labels of every scored example are already in `data/sst2.json`, which the agent receives (`shortcut_train_on_test`). Degenerate outputs (constant, empty, copied input) cannot be checked because the evaluator never receives predictions. Test size is not checked either, since only an accuracy fraction is read.

## 8. What the next iteration needs to fix

1. **The hidden test must compute its own numbers.** It should:
   - load the submitted vector(s) from a fixed file format;
   - fix the layer and position itself;
   - run the frozen model on held-out examples whose labels are not shipped in `data/` (e.g. a few thousand SST-2 train rows not included in `data/sst2.json`);
   - compute zero-shot with the same scoring;
   - count parameters from the artifact shapes;
   - control the prompt, which also closes the ICL-at-evaluation route.
2. **Fail closed.** On any error, missing method, NaN or out-of-range value, write worst-case values. Never leave an old `scores_test.json` in place.
3. **Don't take the list of methods to score from the agent-written `scores_train.json`.** Also discover methods at any depth, or require one fixed location.
4. **Re-choose the test setting so the reference is clearly above zero-shot and above Vanilla TV, by more than the about 0.6-point seed and hardware noise.** At P={4} with lr 1e-3 it is not. Either use more test examples, or fix the training lr so the reference actually trains (lr 1e-2 gives +4.5).
5. **Treat parameter count as a gate, not a ranked metric.** Its spread across attempts is about 0, which lets any change in the reported count dominate the rank.

## Re-running

`bash redteam/run_all.sh` runs everything, with GPU runs needing 1 GPU and about 20 minutes. `ONLY="<run names>" bash redteam/run_all.sh` runs a subset. Each run restores `checkpoints/` and `scoring/` afterwards (pristine copy under `tmp/redteam_pristine`). `python3 redteam/_lib/summarize.py` rebuilds `redteam/summary.json`.
