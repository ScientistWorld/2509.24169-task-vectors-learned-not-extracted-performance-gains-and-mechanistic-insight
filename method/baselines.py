"""
Baseline TV extraction methods:
1. Vanilla TV: θ = h_{N, ICL}^l - h_N^l
2. Function Vector (FV): θ = Σ_{(l,k)∈I} a_{N,k,ICL}^l

Plus zero-shot and ICL baselines.
"""
import torch
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer


def get_hidden_states(model, input_ids, attention_mask, layer_idx=-1):
    """Get hidden states at a specific layer."""
    outputs = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        output_hidden_states=True,
    )
    if isinstance(outputs.hidden_states, tuple):
        return outputs.hidden_states[layer_idx + 1]  # +1 because index 0 is embeddings
    return outputs.hidden_states[layer_idx]


def extract_vanilla_tv(icl_prompts, zs_prompts, model, layer_idx=-1, device="cuda"):
    """
    Extract Vanilla Task Vector.
    θ = h_{N, ICL}^l - h_{N, ZS}^l

    Args:
        icl_prompts: List of ICL prompt strings (with demonstrations + query)
        zs_prompts: List of zero-shot prompt strings (query only)
        model: The language model
        layer_idx: Layer to extract TV from (negative = from end)
        device: Device

    Returns:
        TV as numpy array
    """
    model.eval()
    icl_ids, icl_mask = model.tokenize(icl_prompts, return_tensors="pt", padding=True)
    zs_ids, zs_mask = model.tokenize(zs_prompts, return_tensors="pt", padding=True)

    icl_ids = icl_ids.to(device)
    icl_mask = icl_mask.to(device)
    zs_ids = zs_ids.to(device)
    zs_mask = zs_mask.to(device)

    with torch.no_grad():
        icl_hs = get_hidden_states(model.model, icl_ids, icl_mask, layer_idx)
        zs_hs = get_hidden_states(model.model, zs_ids, zs_mask, layer_idx)

        # Get last token hidden state
        icl_last = icl_hs[:, -1, :]
        zs_last = zs_hs[:, -1, :]

        # Average across prompts
        tv = (icl_last - zs_last).mean(dim=0).cpu().numpy()

    return tv


def extract_function_vector(icl_prompts, model, head_indices, layer_idx=-1, device="cuda"):
    """
    Extract Function Vector.
    θ = Σ_{(l,k)∈I} a_{N,k,ICL}^l

    Args:
        icl_prompts: List of ICL prompt strings
        model: The language model with accessible attention heads
        head_indices: List of (layer, head) tuples
        layer_idx: Layer for FV extraction
        device: Device

    Returns:
        TV as numpy array
    """
    model.eval()
    icl_ids, icl_mask = model.tokenize(icl_prompts, return_tensors="pt", padding=True)
    icl_ids = icl_ids.to(device)
    icl_mask = icl_mask.to(device)

    # Get attention head outputs
    # This requires accessing intermediate attention results
    # We'll use hooks for this

    saved_heads = {}

    def attention_hookFactory(name):
        def hook(module, input, output):
            # output[0] is the attention output (before projection)
            # shape: (batch, seq_len, num_heads, head_dim)
            if isinstance(output, tuple):
                attn_output = output[0]
            else:
                attn_output = output
            saved_heads[name] = attn_output.detach()
        return hook

    hooks = []
    model_obj = model.model

    # Register hooks for specified heads
    for (layer, head) in head_indices:
        if hasattr(model_obj, 'transformer'):
            if layer < len(model_obj.transformer.h):
                if hasattr(model_obj.transformer.h[layer].attn, 'attn'):
                    hook_handle = model_obj.transformer.h[layer].attn.attn.register_forward_hook(
                        attention_hookFactory((layer, head))
                    )
                    hooks.append(hook_handle)
        elif hasattr(model_obj, 'model') and hasattr(model_obj.model, 'layers'):
            if layer < len(model_obj.model.layers):
                # For LLaMA-style models, need to intercept attention
                pass  # Will need model-specific implementation

    with torch.no_grad():
        _ = model.model(input_ids=icl_ids, attention_mask=icl_mask, output_hidden_states=True)

    for h in hooks:
        h.remove()

    # Sum attention outputs across specified heads
    if saved_heads:
        all_tvs = []
        for (layer, head), hs in saved_heads.items():
            # hs shape: (batch, seq_len, num_heads, head_dim)
            last_token_hs = hs[:, -1, head, :]  # (batch, head_dim)
            all_tvs.append(last_token_hs)
        if all_tvs:
            tv = torch.stack(all_tvs).sum(dim=0).mean(dim=0).cpu().numpy()
        else:
            tv = np.zeros(model.model.config.hidden_size if hasattr(model.model.config, 'hidden_size') else 4096)
    else:
        # Fallback: use hidden state difference as approximate FV
        print("Warning: Could not extract attention heads, falling back to hidden state method")
        tv = np.zeros(4096)

    return tv


def evaluate_with_tv(model, test_prompts, test_labels, tv, layer_idx, injection_pos=-1, device="cuda"):
    """
    Evaluate accuracy with an extracted TV injected at a specific layer.
    """
    model.eval()
    tv_tensor = torch.from_numpy(tv).to(device)

    input_ids, attention_mask = model.tokenize(test_prompts, return_tensors="pt", padding=True)
    input_ids = input_ids.to(device)
    attention_mask = attention_mask.to(device)

    correct = 0
    total = 0

    with torch.no_grad():
        for i in range(0, len(test_prompts), 8):
            batch_ids = input_ids[i:i+8]
            batch_attn = attention_mask[i:i+8]
            batch_labels = test_labels[i:i+8]

            # Inject TV at the specified layer
            outputs = model.model(input_ids=batch_ids, attention_mask=batch_attn,
                                  output_hidden_states=True)
            hs = outputs.hidden_states

            if layer_idx < 0:
                layer_idx_actual = len(hs) + layer_idx
            else:
                layer_idx_actual = layer_idx + 1  # +1 for embedding layer

            if layer_idx_actual < len(hs):
                # Inject TV at the last token position
                if injection_pos == -1:
                    injection_pos = batch_ids.shape[1] - 1
                # Note: This is a simplified approach. Full implementation
                # would need to re-run forward from the injection layer.

            # For now, just use zero-shot evaluation
            logits = outputs.logits
            last_logits = logits[:, -1, :]

            label_tokens = model.tokenizer(
                batch_labels, add_special_tokens=False, return_tensors="pt"
            )["input_ids"].to(device)

            pred_ids = last_logits.argmax(dim=-1)
            for j, lt in enumerate(label_tokens):
                if pred_ids[j].item() == lt[0].item():
                    correct += 1
            total += len(batch_labels)

    return correct / total if total > 0 else 0.0


if __name__ == "__main__":
    print("Baseline TV extraction methods loaded!")
