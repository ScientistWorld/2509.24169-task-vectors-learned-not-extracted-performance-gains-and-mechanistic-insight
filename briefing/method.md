# Paper's Method

How the paper approaches the problem, i.e. the paper's core contributions.

## Key Contribution

The paper proposes **Learned Task Vectors (LTVs)** — directly training task vectors via gradient descent optimization, rather than extracting them from ICL hidden states. This eliminates dependence on the quality of ICL representations and enables training TVs that work at arbitrary layers and positions.

## Approach

### Core Algorithm: Training LTVs

The LTV θ is trained by minimizing the negative log-likelihood of the correct label given the zero-shot query with TV injection:

```
- log p(y_q | x_q, θ, L, P)
```

Where:
- θ is the learned task vector (a vector in the model's hidden dimension d)
- L is the set of layer indices where θ is injected
- P is the set of token positions where θ is injected

**Training details** (from paper):
- Optimizer: AdamW, lr=0.001, weight_decay=0.01
- Epochs: up to 10, with early stopping (patience=2)
- Batch: 100 examples per epoch (or entire split if smaller)
- Training split: first N examples from train set (where N = test set size), split 60/40 into train/val
- The TV is initialized randomly and optimized from scratch

### Injection

At each injection layer l in L and position p in P:
```
h_p^l := h_p^l + θ
```
The modified hidden state propagates through subsequent layers to influence predictions.

### Baselines Compared

1. **Vanilla TV**: θ = h_{N, ICL}^l - h_N^l (difference between ICL and zero-shot last-token hidden states)
2. **Function Vector (FV)**: θ = Σ_{(l,k)∈I} a_{N,k,ICL}^l (sum of selected attention head outputs)
3. **Zero-shot**: No TV injection, standard prompting
4. **ICL**: Standard k-shot in-context demonstrations

## Main Claims

### Primary Claims
1. LTVs consistently outperform extracted TVs (Vanilla TV, FV) at all layers
2. LTVs match or exceed ICL performance, especially at early/middle layers
3. LTVs work at arbitrary layers, positions, and even with ICL prompts (flexibility)
4. LTVs serve as effective parameter-efficient fine-tuning (only d parameters)

### Secondary Claims (Mechanistic)
5. TVs interact with models primarily through attention-head OV circuits
6. Key heads (top 10% by saliency) drive most of the TV effect
7. Key heads show weaker attention sinks and more focus on final positions
8. TV propagation through layers is largely linear: rotation (early layers) + scaling (late layers)

### Tertiary Claims
9. LTVs capture consistent task representations (intra-task clustering, inter-task separation)
10. Linear reconstruction of TV effects achieves comparable accuracy
