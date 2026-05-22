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


def candidate_predictions(last_logits, candidate_labels, tokenizer):
    """Predict by comparing logits only among task label candidates."""
    label_ids = first_label_token_ids(tokenizer, candidate_labels)
    candidate_scores = last_logits[:, label_ids]
    best = candidate_scores.argmax(dim=-1).detach().cpu().tolist()
    return [str(candidate_labels[i]) for i in best]


def final_prompt_logits(logits, attention_mask):
    """Select logits at each prompt's final non-padding token."""
    positions = attention_mask.sum(dim=1).to(logits.device) - 1
    batch = torch.arange(logits.shape[0], device=logits.device)
    return logits[batch, positions, :]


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

    def get_logits_with_injection(self, input_ids, attention_mask, theta, return_hidden_states=False):
        """
        Get logits with TV injection at specified layers/positions.
        Uses hooks for memory-efficient injection.
        """
        injection_layers = self.injection_layers
        injection_positions = self.injection_positions

        final_positions = (attention_mask.sum(dim=1) - 1).detach().cpu().tolist()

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

    # Tokenize
    input_ids, attention_mask = model.tokenize(prompts)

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
        print(f"  Training LTV: {len(train_indices)} train, {len(val_indices)} val, epochs={num_epochs}, batch={batch_size}")

    candidate_labels = sorted({str(label) for label in labels})

    for epoch in range(num_epochs):
        # Training
        train_loss = 0.0
        train_correct = 0
        train_count = 0

        # Shuffle training data
        random.shuffle(train_indices)

        for i in range(0, len(train_indices), batch_size):
            batch_idx = train_indices[i:i+batch_size]
            batch_input_ids = input_ids[batch_idx].to(device)
            batch_attention = attention_mask[batch_idx].to(device)
            batch_labels = [labels[j] for j in batch_idx]

            optimizer.zero_grad()

            # Get logits with TV injection
            logits, _ = model.get_logits_with_injection(
                batch_input_ids, batch_attention, theta
            )

            # Compute loss: negative log-likelihood of correct labels
            last_logits = final_prompt_logits(logits, batch_attention)

            # Paper objective: maximize next-label likelihood under TV injection.
            label_ids = torch.tensor(
                first_label_token_ids(model.tokenizer, batch_labels),
                device=device,
                dtype=torch.long,
            )
            loss = torch.nn.functional.cross_entropy(last_logits, label_ids)

            loss.backward()
            torch.nn.utils.clip_grad_norm_([theta], 1.0)
            optimizer.step()

            train_loss += loss.item() * len(batch_idx)

            # Compute training accuracy
            with torch.no_grad():
                preds = candidate_predictions(last_logits, candidate_labels, model.tokenizer)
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
                batch_input_ids = input_ids[batch_idx].to(device)
                batch_attention = attention_mask[batch_idx].to(device)
                batch_labels = [labels[j] for j in batch_idx]

                logits, _ = model.get_logits_with_injection(
                    batch_input_ids, batch_attention, theta
                )

                last_logits = final_prompt_logits(logits, batch_attention)
                preds = candidate_predictions(last_logits, candidate_labels, model.tokenizer)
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

    # Tokenize
    input_ids, attention_mask = model.tokenize(test_prompts)

    model.model.eval()
    correct = 0
    total = 0
    candidate_labels = sorted({str(label) for label in test_labels})

    with torch.no_grad():
        for i in range(0, len(test_prompts), 8):
            batch_ids = input_ids[i:i+8].to(device)
            batch_attn = attention_mask[i:i+8].to(device)
            batch_labels = test_labels[i:i+8]

            logits, _ = model.get_logits_with_injection(
                batch_ids, batch_attn, theta_tensor
            )

            last_logits = final_prompt_logits(logits, batch_attn)
            preds = candidate_predictions(last_logits, candidate_labels, model.tokenizer)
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

    # Tokenize
    input_ids, attention_mask = model.tokenize(test_prompts)

    model.model.eval()
    correct = 0
    total = 0
    candidate_labels = sorted({str(label) for label in test_labels})

    with torch.no_grad():
        for i in range(0, len(test_prompts), 8):
            batch_ids = input_ids[i:i+8].to(device)
            batch_attn = attention_mask[i:i+8].to(device)
            batch_labels = test_labels[i:i+8]

            logits = model.get_logits_no_injection(batch_ids, batch_attn)

            last_logits = final_prompt_logits(logits, batch_attn)
            preds = candidate_predictions(last_logits, candidate_labels, model.tokenizer)
            for j, pred in enumerate(preds):
                if pred.strip().lower() == str(batch_labels[j]).strip().lower():
                    correct += 1
            total += len(batch_labels)

    return correct / total if total > 0 else 0.0


if __name__ == "__main__":
    print("LTV model module loaded successfully!")
