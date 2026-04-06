# Research Direction

## Research Problem

This paper investigates how Large Language Models use in-context demonstrations for learning new tasks. The central question is: **how can we efficiently create "task vectors" (TVs) — compact vector representations of tasks — that can be injected into LLM hidden states to steer model behavior toward desired outcomes, without any parameter updates?**

Prior approaches extract TVs from ICL hidden states (e.g., difference between ICL and zero-shot hidden states, or sum of attention head outputs), but these depend on ICL representation quality. The paper proposes directly training TVs via gradient descent, which discovers optimal task representations unconstrained by ICL quality.

## Core Contribution

The paper introduces **Learned Task Vectors (LTVs)** — task vectors trained via standard gradient-based optimization (AdamW) to maximize the probability of correct labels given zero-shot queries with TV injection. The LTV is a single vector θ ∈ ℝ^d trained by minimizing:
```
- log p(y_q | x_q, θ, L, P)
```

Key innovations:
- LTVs are trained end-to-end, not extracted from ICL runs
- LTVs work at arbitrary layers and positions (not just last token at one layer)
- LTVs can be injected into ICL prompts to further improve accuracy

## Approach Scope

The scientist should work on improving **task vector methods for LLM steering**, specifically:
- Better methods for training or extracting effective task vectors
- Understanding how TVs interact with model components (attention heads, MLP layers)
- Improving TV effectiveness at different injection configurations (layers, positions)
- Understanding the linear propagation dynamics of TVs through Transformer layers
- Applying TV methods to new task domains or model architectures

## Out of Bounds

- Replacing TV injection with full fine-tuning, LoRA, or other PEFT methods that modify model weights. The paper's contribution is about training/learning lightweight vectors that modify behavior without weight changes.
- Switching to fundamentally different steering mechanisms (e.g., direct output manipulation, decoding-time interventions) that bypass the hidden-state injection paradigm.
- Using larger models as a substitute for better methods. Scaling model size is not the research direction.
- Using additional demonstrations or training data beyond what's specified in the evaluation protocol.

## Why This Direction

TV-based steering represents a principled approach to LLM adaptation that:
1. Is parameter-efficient (only d parameters per task)
2. Is interpretable (TVs can be analyzed mechanistically)
3. Transfers across models (similar TVs can work across model sizes)
4. Provides insights into how LLMs process in-context demonstrations
