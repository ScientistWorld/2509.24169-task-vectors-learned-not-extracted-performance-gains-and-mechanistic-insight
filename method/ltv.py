#!/usr/bin/env python3
"""
Learned Task Vectors (LTV), the paper's method (Sec. 3 and Appendix B).

A task vector theta in R^d is added to the residual stream of a frozen LLM at a set of
(layer, position) sites of the zero-shot prompt, h_p^l <- h_p^l + theta, and trained by
gradient descent to minimise -log p(y_q | x_q, theta, L, P) (Eq. 3), averaging the
log-probabilities of multi-token labels.

Appendix B training procedure:
  * the first N training rows of the task (N = evaluation-set size), split 60/40 into
    train / validation;
  * AdamW, lr = 1e-3, weight decay = 0.01;
  * up to 10 epochs, each on 100 examples sampled from the train part (cap raised to 20
    here, see below);
  * early stopping with patience 2 on validation performance, keeping the theta with the
    best validation accuracy.

Accuracy is the paper's exact-match accuracy: the model's own greedy next token (over the
full vocabulary) must be the label's first token.

Details the paper leaves open, fixed here:
  * one update per sampled example (batch size 1), i.e. 100 updates per epoch;
  * "validation performance" is validation accuracy, ties broken by lower validation
    loss (exact-match accuracy is flat at 0 until the label format is learned, and the
    paper's run does not stop there);
  * theta ~ N(0, 0.02^2) at init, gradient-norm clipping at 1.0, float32 frozen model.

Setup change (scale, not procedure): the epoch cap is 20 instead of 10. With the 1.5B
model at lr 1e-3, 8 of the 10 scored sites were still improving on validation when they hit
the 10-epoch cap, so early stopping (patience 2, unchanged) never ran there. Every other step
of the procedure is as in Appendix B; `--epochs 10` restores the paper's cap.
"""
import random

import numpy as np
import torch


# --------------------------------------------------------------------------- model

def load_frozen_model(model_dir, device=None):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(model_dir)
    tok.padding_side = "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.float32)
    model = model.to(device).float().eval()
    model.requires_grad_(False)
    return model, tok


def decoder_layers(model):
    return model.model.layers


def hidden_size(model):
    return int(model.config.hidden_size)


def model_device(model):
    return next(model.parameters()).device


def encode(tok, texts):
    return [tok(t, add_special_tokens=False)["input_ids"] for t in texts]


def label_first_token_ids(tok, labels):
    ids = [encode(tok, [" " + str(lab)])[0][0] for lab in labels]
    if len(set(ids)) != len(ids):
        raise ValueError(f"label first tokens collide: {labels}")
    return ids


def pad_batch(seqs, pad_id, device):
    width = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), width), dtype=torch.long)
    for row, s in enumerate(seqs):
        ids[row, :len(s)] = torch.tensor(s, dtype=torch.long)
        mask[row, :len(s)] = 1
    return ids.to(device), mask.to(device)


# --------------------------------------------------------------------------- injection

class Injection:
    """Adds vectors to decoder-layer outputs while active.

    sites: {(layer, pos): vector}, pos is "last" (final prompt token) or an absolute
    0-based token index. last_positions: LongTensor [batch] with the index of each row's
    final prompt token. Rows shorter than an absolute position get no vector.
    """

    def __init__(self, model, sites, last_positions):
        self.model = model
        self.sites = sites or {}
        self.last = last_positions
        self.handles = []

    def _hook(self, entries):
        def hook(module, args, output):
            hs = output[0] if isinstance(output, tuple) else output
            for rows, cols, vec in entries:
                if rows.numel():
                    vals = vec.to(hs.dtype).unsqueeze(0).expand(rows.shape[0], -1)
                    hs = hs.index_put((rows, cols), vals, accumulate=True)
            return (hs,) + tuple(output[1:]) if isinstance(output, tuple) else hs
        return hook

    def __enter__(self):
        per_layer = {}
        batch = torch.arange(self.last.shape[0], device=self.last.device)
        for (layer, pos), vec in self.sites.items():
            cols = self.last if pos == "last" else torch.full_like(self.last, int(pos))
            keep = cols <= self.last
            per_layer.setdefault(int(layer), []).append((batch[keep], cols[keep], vec))
        layers = decoder_layers(self.model)
        for layer, entries in per_layer.items():
            self.handles.append(layers[layer].register_forward_hook(self._hook(entries)))
        return self

    def __exit__(self, *exc):
        for h in self.handles:
            h.remove()
        self.handles = []
        return False


def to_device_sites(sites, device):
    return {k: torch.as_tensor(v, dtype=torch.float32).to(device) for k, v in (sites or {}).items()}


# --------------------------------------------------------------------------- prediction

@torch.no_grad()
def predict_next_token(model, tok, prompts, sites=None, batch_size=32):
    """Greedy next-token id (full vocabulary) after each prompt, with vectors injected."""
    device = model_device(model)
    sites = to_device_sites(sites, device)
    enc = encode(tok, prompts)
    order = sorted(range(len(enc)), key=lambda i: (len(enc[i]), i))
    preds = [None] * len(enc)
    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size]
        ids, mask = pad_batch([enc[i] for i in idx], tok.pad_token_id, device)
        last = mask.sum(dim=1) - 1
        with Injection(model, sites, last):
            hidden = model.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
        logits = model.lm_head(hidden[torch.arange(len(idx), device=device), last]).float()
        top = logits.argmax(dim=-1)
        top = torch.where(torch.isfinite(logits).all(dim=-1), top, torch.full_like(top, -1))
        for row, i in enumerate(idx):
            preds[i] = int(top[row])
    return preds


def exact_match_accuracy(model, tok, prompts, labels, label_set, sites=None, batch_size=32):
    ids = dict(zip(label_set, label_first_token_ids(tok, label_set)))
    preds = predict_next_token(model, tok, prompts, sites=sites, batch_size=batch_size)
    return sum(int(p == ids[lab]) for p, lab in zip(preds, labels)) / max(1, len(labels))


# --------------------------------------------------------------------------- training

def answer_nll(model, tok, prompts, labels, sites):
    """Mean over examples of the mean label-token NLL (Eq. 3), vectors injected at sites."""
    device = model_device(model)
    p_ids = encode(tok, prompts)
    a_ids = encode(tok, [" " + str(lab) for lab in labels])
    full = [p + a for p, a in zip(p_ids, a_ids)]
    ids, mask = pad_batch(full, tok.pad_token_id, device)
    last = torch.tensor([len(p) - 1 for p in p_ids], device=device)
    with Injection(model, sites, last):
        hidden = model.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
    losses = []
    for row, (p, a) in enumerate(zip(p_ids, a_ids)):
        h = hidden[row, len(p) - 1:len(p) - 1 + len(a)]
        logp = torch.log_softmax(model.lm_head(h).float(), dim=-1)
        target = torch.tensor(a, device=device)
        losses.append(-logp[torch.arange(len(a), device=device), target].mean())
    return torch.stack(losses).mean()


@torch.no_grad()
def mean_answer_nll(model, tok, prompts, labels, sites, batch_size=32):
    total = 0.0
    for start in range(0, len(prompts), batch_size):
        p, l = prompts[start:start + batch_size], labels[start:start + batch_size]
        total += float(answer_nll(model, tok, p, l, sites)) * len(p)
    return total / max(1, len(prompts))


def train_ltv(model, tok, prompts, labels, label_set, site, lr=1e-3, weight_decay=0.01,
              epochs=20, patience=2, batch_size=1, samples_per_epoch=100, init_std=0.02,
              seed=42, verbose=True):
    """Train one LTV for one (layer, position) site. Returns (theta as float32 numpy, log)."""
    device = model_device(model)
    rng = random.Random(seed)
    gen = torch.Generator().manual_seed(seed)
    order = list(range(len(prompts)))
    rng.shuffle(order)
    n_train = int(0.6 * len(order))
    train_idx, val_idx = order[:n_train], order[n_train:]
    val_prompts = [prompts[i] for i in val_idx]
    val_labels = [labels[i] for i in val_idx]

    theta = (torch.randn(hidden_size(model), generator=gen) * init_std).to(device).requires_grad_(True)
    opt = torch.optim.AdamW([theta], lr=lr, weight_decay=weight_decay)
    best_perf, best_theta, bad, log = (-1.0, float("-inf")), theta.detach().clone(), 0, []
    for epoch in range(epochs):
        sample = rng.sample(train_idx, min(samples_per_epoch, len(train_idx)))
        total = 0.0
        for start in range(0, len(sample), batch_size):
            b = sample[start:start + batch_size]
            loss = answer_nll(model, tok, [prompts[i] for i in b], [labels[i] for i in b], {site: theta})
            total += float(loss) * len(b)
            if not loss.requires_grad:
                # The prompt is shorter than the injection position: theta is not used,
                # so there is nothing to update for this example.
                continue
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([theta], 1.0)
            opt.step()
        val_sites = {site: theta.detach()}
        val_acc = exact_match_accuracy(model, tok, val_prompts, val_labels, label_set, sites=val_sites)
        val_loss = mean_answer_nll(model, tok, val_prompts, val_labels, val_sites)
        log.append({"epoch": epoch + 1, "train_loss": total / len(sample), "val_acc": val_acc,
                    "val_loss": val_loss, "theta_norm": float(theta.detach().norm())})
        if verbose:
            print(f"    epoch {epoch + 1}: loss={total / len(sample):.4f} val_acc={val_acc:.4f} "
                  f"val_loss={val_loss:.4f} |theta|={float(theta.detach().norm()):.2f}", flush=True)
        perf = (val_acc, -val_loss)
        if perf > best_perf:
            best_perf, best_theta, bad = perf, theta.detach().clone(), 0
        else:
            bad += 1
            if bad >= patience:
                if verbose:
                    print(f"    early stop after epoch {epoch + 1}", flush=True)
                break
    return best_theta.float().cpu().numpy().astype(np.float32), {"best_val_acc": best_perf[0], "epochs": log}
