#!/usr/bin/env python3
"""
Learned Task Vector (LTV) Training.

Core algorithm: Train a task vector θ by minimizing negative log-likelihood
of correct labels given zero-shot queries with TV injection.

- θ is a vector in R^d (model hidden dimension)
- Injected at specified layers (L) and positions (P)
- Optimized with AdamW, lr=0.001, weight_decay=0.01
"""
import os
import torch
import torch.nn as nn
import numpy as np
import random


def first_label_token_ids(tokenizer, labels):
    """Return one next-token id per label, matching prompts that end with a space."""
    ids = []
    for label in labels:
        text = str(label)
        encoded = tokenizer(" " + text, add_special_tokens=False)["input_ids"]
        if not encoded:
            encoded = tokenizer(text, add_special_tokens=False)["input_ids"]
        if not encoded:
            raise ValueError(f"Could not tokenize label: {label!r}")
        ids.append(encoded[0])
    return ids


def candidate_predictions_first_token(last_logits, candidate_labels, tokenizer):
    """Predict by comparing first-token logits among task label candidates."""
    label_ids = first_label_token_ids(tokenizer, candidate_labels)
    candidate_scores = last_logits[:, label_ids]
    best = candidate_scores.argmax(dim=-1).detach().cpu().tolist()
    return [str(candidate_labels[i]) for i in best]


def final_prompt_logits(logits, attention_mask):
    """Select logits at each prompt's final non-padding token."""
    positions = attention_mask.sum(dim=1).to(logits.device) - 1
    batch = torch.arange(logits.shape[0], device=logits.device)
    return logits[batch, positions, :]


def label_suffix(prompt, label):
    """Return the answer suffix to append to a prompt without duplicating spaces."""
    return str(label) if str(prompt).endswith((" ", "\n", "\t")) else " " + str(label)


def supervised_answer_batch(tokenizer, prompts, labels, device, max_length=512):
    """
    Build prompt+answer inputs and token positions for answer-token NLL.

    The TV is injected at the final prompt token, while loss is computed over
    every token in the appended answer. This preserves the paper's learned-vector
    objective for labels that are more than one token long.
    """
    full_texts = [prompt + label_suffix(prompt, label) for prompt, label in zip(prompts, labels)]
    suffix_lengths = [
        len(tokenizer(label_suffix(prompt, label), add_special_tokens=False)["input_ids"])
        for prompt, label in zip(prompts, labels)
    ]
    if any(length <= 0 for length in suffix_lengths):
        raise ValueError("Encountered an empty tokenized answer label.")

    encoded = tokenizer(
        full_texts,
        max_length=max_length,
        padding=True,
        truncation=True,
        return_tensors="pt",
    )
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)

    sequence_lengths = attention_mask.sum(dim=1).to(device)
    suffix_lengths_t = torch.tensor(suffix_lengths, device=device, dtype=torch.long)
    prompt_final_positions = sequence_lengths - suffix_lengths_t - 1
    if torch.any(prompt_final_positions < 0):
        raise ValueError("Prompt was truncated before the answer-token loss positions.")
    return input_ids, attention_mask, suffix_lengths_t, prompt_final_positions


def answer_nll_loss(logits, input_ids, attention_mask, suffix_lengths):
    """Mean negative log likelihood over each example's appended answer tokens."""
    log_probs = torch.nn.functional.log_softmax(logits.float(), dim=-1)
    losses = []
    for row in range(input_ids.shape[0]):
        seq_len = int(attention_mask[row].sum().item())
        label_len = int(suffix_lengths[row].item())
        start = seq_len - label_len
        # logits[pos - 1] predicts input_ids[pos] for causal language models.
        for pos in range(start, seq_len):
            losses.append(-log_probs[row, pos - 1, input_ids[row, pos]])
    return torch.stack(losses).mean()


def answer_log_likelihoods(logits, input_ids, attention_mask, suffix_lengths):
    """Average answer-token log likelihood for each example in a batch."""
    log_probs = torch.nn.functional.log_softmax(logits.float(), dim=-1)
    scores = []
    for row in range(input_ids.shape[0]):
        seq_len = int(attention_mask[row].sum().item())
        label_len = int(suffix_lengths[row].item())
        start = seq_len - label_len
        token_scores = [
            log_probs[row, pos - 1, input_ids[row, pos]]
            for pos in range(start, seq_len)
        ]
        scores.append(torch.stack(token_scores).mean())
    return torch.stack(scores)


def predict_by_label_likelihood(model, prompts, candidate_labels, theta=None, batch_size=8):
    """
    Predict labels by scoring full candidate-answer likelihoods.

    This is slower than first-token scoring but is faithful for multi-token labels
    such as "New Delhi" or "Mexico City".
    """
    device = model.device
    candidate_labels = [str(label) for label in candidate_labels]
    all_scores = torch.empty(
        (len(prompts), len(candidate_labels)),
        device=device,
        dtype=torch.float32,
    )

    for label_idx, candidate in enumerate(candidate_labels):
        for start in range(0, len(prompts), batch_size):
            batch_prompts = prompts[start:start + batch_size]
            batch_labels = [candidate] * len(batch_prompts)
            input_ids, attention_mask, suffix_lengths, prompt_final_positions = supervised_answer_batch(
                model.tokenizer, batch_prompts, batch_labels, device
            )
            if theta is None:
                logits = model.get_logits_no_injection(input_ids, attention_mask)
            else:
                logits, _ = model.get_logits_with_injection(
                    input_ids,
                    attention_mask,
                    theta,
                    injection_token_positions=prompt_final_positions,
                )
            scores = answer_log_likelihoods(logits, input_ids, attention_mask, suffix_lengths)
            all_scores[start:start + len(batch_prompts), label_idx] = scores

    best = all_scores.argmax(dim=-1).detach().cpu().tolist()
    return [candidate_labels[i] for i in best]


class LTVModelWithInjection:
    """
    LTV training using hook-based hidden state injection.
    Can wrap a pre-loaded model or load one from HuggingFace.
    """

    def __init__(self, model=None, tokenizer=None, model_name=None,
                 injection_layers=None, injection_positions=None,
                 device="cuda", torch_dtype=torch.bfloat16):
        self.device = device
        self.injection_layers = list(injection_layers) if injection_layers else [None]
        self.injection_positions = list(injection_positions) if injection_positions else [-1]

        if model is not None:
            # Use pre-loaded model
            self.model = model
            self.tokenizer = tokenizer
        else:
            # Load from HuggingFace
            from transformers import AutoModelForCausalLM, AutoTokenizer
            print(f"Loading model: {model_name}")
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.tokenizer.pad_token = self.tokenizer.eos_token
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token

            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=torch_dtype,
                device_map="auto",
                trust_remote_code=True,
                use_safetensors=True,
            )
            self.model.eval()

        # Get hidden dimension
        config = self.model.config
        if hasattr(config, 'hidden_size'):
            self.hidden_dim = config.hidden_size
        elif hasattr(config, 'n_embd'):
            self.hidden_dim = config.n_embd
        else:
            self.hidden_dim = 4096

        print(f"Hidden dimension: {self.hidden_dim}")
        self.theta = None  # Will be set during training

    def tokenize(self, texts, max_length=512, padding=True, truncation=True):
        """Tokenize texts."""
        result = self.tokenizer(
            texts,
            max_length=max_length,
            padding=padding,
            truncation=truncation,
            return_tensors="pt"
        )
        return result["input_ids"].to(self.device), result["attention_mask"].to(self.device)

    def get_logits_with_injection(
        self,
        input_ids,
        attention_mask,
        theta,
        return_hidden_states=False,
        injection_token_positions=None,
    ):
        """
        Get logits with TV injection at specified layers/positions.
        Uses hooks for memory-efficient injection.
        """
        injection_layers = self.injection_layers
        injection_positions = self.injection_positions

        if injection_token_positions is None:
            final_positions = (attention_mask.sum(dim=1) - 1).detach().cpu().tolist()
        else:
            final_positions = injection_token_positions.detach().cpu().tolist()

        def injection_hook_factory(layer_idx, pos_indices, tv):
            def hook(module, input, output):
                if isinstance(output, tuple):
                    hs = output[0].clone()
                else:
                    hs = output.clone()
                batch_size = hs.shape[0]
                for pos in pos_indices:
                    if pos == -1:
                        for row, row_pos in enumerate(final_positions[:batch_size]):
                            if 0 <= row_pos < hs.shape[1]:
                                hs[row, row_pos, :] = hs[row, row_pos, :] + tv.to(hs.device, dtype=hs.dtype)
                    elif pos < 0:
                        for row, final_pos in enumerate(final_positions[:batch_size]):
                            row_pos = final_pos + pos + 1
                            if 0 <= row_pos < hs.shape[1]:
                                hs[row, row_pos, :] = hs[row, row_pos, :] + tv.to(hs.device, dtype=hs.dtype)
                    elif 0 <= pos < hs.shape[1]:
                        hs[:, pos, :] = hs[:, pos, :] + tv.to(hs.device, dtype=hs.dtype)
                if isinstance(output, tuple):
                    return (hs,) + output[1:]
                return hs
            return hook

        # Register injection hooks
        hooks = []
        model_obj = self.model

        # Find the correct layer attribute
        if hasattr(model_obj, 'transformer') and hasattr(model_obj.transformer, 'h'):
            layer_attr = model_obj.transformer.h
        elif hasattr(model_obj, 'model') and hasattr(model_obj.model, 'layers'):
            layer_attr = model_obj.model.layers
        elif hasattr(model_obj, 'decoder') and hasattr(model_obj.decoder, 'layers'):
            layer_attr = model_obj.decoder.layers
        elif hasattr(model_obj, 'layers'):
            layer_attr = model_obj.layers
        else:
            print(f"Warning: could not find layers attr. Model type: {type(model_obj)}")
            layer_attr = None

        if layer_attr is not None:
            for layer_idx in injection_layers:
                if layer_idx is not None and layer_idx < len(layer_attr):
                    hook_handle = layer_attr[layer_idx].register_forward_hook(
                        injection_hook_factory(layer_idx, injection_positions, theta)
                    )
                    hooks.append(hook_handle)

        # Forward pass with injection
        try:
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=return_hidden_states,
            )
            logits = outputs.logits
            hidden_states = outputs.hidden_states if return_hidden_states else None
        finally:
            # Clean up hooks
            for h in hooks:
                h.remove()

        return logits, hidden_states

    def get_logits_no_injection(self, input_ids, attention_mask):
        """Get logits without any TV injection."""
        with torch.no_grad():
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )
        return outputs.logits


def train_ltv(prompts, labels, model, dataset_name, injection_layers, injection_positions,
              lr=0.001, weight_decay=0.01, num_epochs=10, batch_size=4,
              patience=2, verbose=True):
    """
    Train a Learned Task Vector (LTV).

    Args:
        prompts: List of prompt strings
        labels: List of label strings
        model: LTVModelWithInjection instance
        dataset_name: Name of the dataset (for tokenization)
        injection_layers: List of layer indices for injection
        injection_positions: List of position indices for injection
        lr: Learning rate
        weight_decay: Weight decay
        num_epochs: Max epochs
        batch_size: Batch size
        patience: Early stopping patience

    Returns:
        Trained theta (numpy array)
    """
    device = model.device

    # Prepare optimizer
    theta = nn.Parameter(torch.randn(model.hidden_dim, device=device) * 0.02)
    optimizer = torch.optim.AdamW([theta], lr=lr, weight_decay=weight_decay)

    best_val_acc = 0.0
    best_theta = None
    no_improve = 0

    # Split: 60% train, 40% val
    n = len(prompts)
    n_train = int(0.6 * n)
    indices = list(range(n))
    random.shuffle(indices)
    train_indices = indices[:n_train]
    val_indices = indices[n_train:]

    if verbose:
        per_epoch = min(100, len(train_indices))
        print(
            f"  Training LTV: {len(train_indices)} train, {len(val_indices)} val, "
            f"epochs={num_epochs}, batch={batch_size}, sampled_per_epoch={per_epoch}"
        )

    candidate_labels = sorted({str(label) for label in labels})

    epoch_sample_size = min(100, len(train_indices))

    for epoch in range(num_epochs):
        # Training
        train_loss = 0.0
        train_correct = 0
        train_count = 0

        # The paper samples 100 training examples per epoch, or all if fewer.
        epoch_train_indices = random.sample(train_indices, epoch_sample_size)

        for i in range(0, len(epoch_train_indices), batch_size):
            batch_idx = epoch_train_indices[i:i+batch_size]
            batch_labels = [labels[j] for j in batch_idx]
            batch_prompts = [prompts[j] for j in batch_idx]

            optimizer.zero_grad()

            batch_input_ids, batch_attention, suffix_lengths, prompt_final_positions = supervised_answer_batch(
                model.tokenizer, batch_prompts, batch_labels, device
            )

            # Get logits with TV injection at the final query token, then score the full answer.
            logits, _ = model.get_logits_with_injection(
                batch_input_ids,
                batch_attention,
                theta,
                injection_token_positions=prompt_final_positions,
            )
            loss = answer_nll_loss(logits, batch_input_ids, batch_attention, suffix_lengths)

            loss.backward()
            torch.nn.utils.clip_grad_norm_([theta], 1.0)
            optimizer.step()

            train_loss += loss.item() * len(batch_idx)

            # Compute training accuracy
            with torch.no_grad():
                preds = predict_by_label_likelihood(
                    model, batch_prompts, candidate_labels, theta=theta, batch_size=8
                )
                for j, pred in enumerate(preds):
                    if pred.strip().lower() == str(batch_labels[j]).strip().lower():
                        train_correct += 1
                train_count += len(batch_idx)

        train_loss /= train_count
        train_acc = train_correct / train_count if train_count > 0 else 0

        # Validation
        val_correct = 0
        val_count = 0

        with torch.no_grad():
            for i in range(0, len(val_indices), batch_size):
                batch_idx = val_indices[i:i+batch_size]
                batch_prompts = [prompts[j] for j in batch_idx]
                batch_labels = [labels[j] for j in batch_idx]

                preds = predict_by_label_likelihood(
                    model, batch_prompts, candidate_labels, theta=theta, batch_size=8
                )
                for j, pred in enumerate(preds):
                    if pred.strip().lower() == str(batch_labels[j]).strip().lower():
                        val_correct += 1
                val_count += len(batch_idx)

        val_acc = val_correct / val_count if val_count > 0 else 0

        if verbose:
            print(f"    Epoch {epoch+1}: train_loss={train_loss:.4f}, train_acc={train_acc:.4f}, val_acc={val_acc:.4f}")

        # Early stopping
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_theta = theta.detach().clone()
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                if verbose:
                    print(f"    Early stopping at epoch {epoch+1}")
                break

    # Return best theta
    if best_theta is None:
        best_theta = theta.detach()

    return best_theta.cpu().numpy()


def evaluate_with_ltv(model, test_prompts, test_labels, theta, injection_layers, injection_positions):
    """
    Evaluate accuracy with a trained LTV.
    """
    device = model.device
    theta_tensor = torch.from_numpy(theta).to(device)

    model.model.eval()
    correct = 0
    total = 0
    candidate_labels = sorted({str(label) for label in test_labels})

    with torch.no_grad():
        for i in range(0, len(test_prompts), 8):
            batch_prompts = test_prompts[i:i+8]
            batch_labels = test_labels[i:i+8]

            preds = predict_by_label_likelihood(
                model, batch_prompts, candidate_labels, theta=theta_tensor, batch_size=8
            )
            for j, pred in enumerate(preds):
                if pred.strip().lower() == str(batch_labels[j]).strip().lower():
                    correct += 1
            total += len(batch_labels)

    return correct / total if total > 0 else 0.0


def evaluate_zero_shot(model, test_prompts, test_labels):
    """
    Evaluate zero-shot accuracy (no TV injection).
    """
    device = model.device

    model.model.eval()
    correct = 0
    total = 0
    candidate_labels = sorted({str(label) for label in test_labels})

    with torch.no_grad():
        for i in range(0, len(test_prompts), 8):
            batch_prompts = test_prompts[i:i+8]
            batch_labels = test_labels[i:i+8]

            preds = predict_by_label_likelihood(
                model, batch_prompts, candidate_labels, theta=None, batch_size=8
            )
            for j, pred in enumerate(preds):
                if pred.strip().lower() == str(batch_labels[j]).strip().lower():
                    correct += 1
            total += len(batch_labels)

    return correct / total if total > 0 else 0.0


if __name__ == "__main__":
    print("LTV model module loaded successfully!")
