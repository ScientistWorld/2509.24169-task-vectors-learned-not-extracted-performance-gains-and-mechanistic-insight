# Overview

- **Paper ID:** 2509.24169
- **Title:** Task Vectors, Learned Not Extracted: Performance Gains and Mechanistic Insights
- **Domain:** NLP / LLM Interpretability
- **TL;DR:** Proposes directly training task vectors via gradient descent (LTVs) for steering LLMs, achieving better accuracy and flexibility than prior extraction-based methods, and provides mechanistic analysis of how task vectors propagate through Transformer layers.

## Short Summary

Large Language Models perform in-context learning (ICL) by compressing task demonstrations into internal "task vectors" (TVs). Prior work extracts TVs from ICL hidden states, which is suboptimal. This paper proposes **Learned Task Vectors (LTVs)** — directly training a TV via gradient descent to maximize label prediction accuracy. LTVs outperform extracted TVs (Vanilla TV, Function Vectors) and match/exceed ICL performance across diverse layers, positions, and task types. The paper further provides mechanistic insights: TVs operate through attention-head OV circuits, with a small subset of "key heads" driving the effect, and TV propagation is largely linear (rotation at early layers, scaling at late layers).

## Key Results

- **Llama3.1-8B, 7-task average accuracy**: LTV achieves ~83% at baseline injection (P={-1}, L={16}), significantly outperforming Vanilla TV (37.8%) and FV (37.3%)
- **Flexibility**: LTVs work at arbitrary positions (P={4}: 78.4%), multiple positions (P={-5,...,-1}: 82.4%), multiple layers (L={0,4,8,...}: 86.4%), and even with ICL prompts (84.6%)
- **Late-layer injection**: LTVs maintain nontrivial performance at late layers where extracted TVs degrade severely
- **Generation task (Myopic)**: LTV surpasses ICL, while Vanilla TV and FV fail to match ICL
- **Mechanistic insight**: OV-circuit reconstruction recovers most TV effect; key heads identified by saliency ablation; linear transformation captures TV propagation

## This Gym's Scaled Setting

Qwen2.5-1.5B-Instruct (frozen), SST-2 + TREC. Scored settings:
- the last-token layer sweep (layers 0/7/14/21);
- injection at token index 4, layer 14.

Exact-match accuracy is measured on a hidden test slice that the evaluator scores itself from submitted vectors.

Hidden-test reference results:

| Entry | Layer sweep | Position 4 | Note |
|---|---|---|---|
| LTV | 81.1 | 47.6 | |
| Vanilla TV | 38.0 | 38.0 | |
| zero-shot | 38.0 | 38.0 | |
| 8-shot ICL | — | — | 73.0 (informational; mean of SST-2 93.6 and TREC 52.4) |

See `HARDENING.md` for the checks behind these numbers.
