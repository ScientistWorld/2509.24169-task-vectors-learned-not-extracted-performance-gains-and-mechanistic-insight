# Task Vectors, Learned Not Extracted: Performance Gains and Mechanistic Insight

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2509.24169"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2509.24169-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2509.24169](https://arxiv.org/abs/2509.24169) |
|:---|:---|
| **Domain** | NLP / LLM Interpretability |
| **TL;DR** | Proposes directly training task vectors via gradient descent (LTVs) for steering LLMs, achieving better accuracy and flexibility than prior extraction-based methods, and provides mechanistic analysis of how task vectors propagate through Transformer layers. |

## Summary

Large Language Models perform in-context learning (ICL) by compressing task demonstrations into internal "task vectors" (TVs). Prior work extracts TVs from ICL hidden states, which is suboptimal. This paper proposes **Learned Task Vectors (LTVs)** — directly training a TV via gradient descent to maximize label prediction accuracy. LTVs outperform extracted TVs (Vanilla TV, Function Vectors) and match/exceed ICL performance across diverse layers, positions, and task types. The paper further provides mechanistic insights: TVs operate through attention-head OV circuits, with a small subset of "key heads" driving the effect, and TV propagation is largely linear (rotation at early layers, scaling at late layers).

## Problem

Large Language Models (LLMs) can adapt to new tasks from a small amount of task-specific information while keeping the base model weights fixed. The benchmark asks:

**Can a method produce a compact, reusable task adaptation that improves a frozen LLM's predictions on downstream tasks without changing the model weights or relying on full prompt demonstrations at evaluation time?**

The core problem is to convert task supervision into a lightweight artifact that can be applied to new zero-shot prompts from the same task. A successful artifact should improve task accuracy, remain small compared with the base model, and work under fixed model and data conditions.

## The paper's method

The paper proposes **Learned Task Vectors (LTVs)** — directly training task vectors via gradient descent optimization, rather than extracting them from ICL hidden states. This eliminates dependence on the quality of ICL representations and enables training TVs that work at arbitrary layers and positions.

## Key results of the paper

- **Llama3.1-8B, 7-task average accuracy**: LTV achieves ~83% at baseline injection (P={-1}, L={16}), significantly outperforming Vanilla TV (37.8%) and FV (37.3%)
- **Flexibility**: LTVs work at arbitrary positions (P={4}: 78.4%), multiple positions (P={-5,...,-1}: 82.4%), multiple layers (L={0,4,8,...}: 86.4%), and even with ICL prompts (84.6%)
- **Late-layer injection**: LTVs maintain nontrivial performance at late layers where extracted TVs degrade severely
- **Generation task (Myopic)**: LTV surpasses ICL, while Vanilla TV and FV fail to match ICL
- **Mechanistic insight**: OV-circuit reconstruction recovers most TV effect; key heads identified by saliency ablation; linear transformation captures TV propagation

## Run it

```bash
pip install sciworld
sw research 2509.24169 --mode innovate --agent claude-code
sw evaluate 2509.24169
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

