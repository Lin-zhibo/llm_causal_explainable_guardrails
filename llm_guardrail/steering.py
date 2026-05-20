import torch
import torch.nn as nn
from typing import List, Dict
from tqdm import tqdm


def compute_steering_representation(
    model: nn.Module,
    dataloader,
    tokenizer,
    device: torch.device,
    intervened_layers: List[int],
    hidden_dim: int,
) -> torch.Tensor:
    """Eq.5: Compute the unbiased steering representation Δr̂*.

    For each sample:
      1. Forward positive prompt → r̂_i*,+
      2. Forward negative prompt → r̂_i*,-
      3. Δr̂_i* = r̂_i*,+ - r̂_i*,-

    Then average across tokens and samples:
      Δr̂* = (1/N) Σ (1/n) Σ Δr̂_i*,j

    Args:
        model: The LLM with DebiasLoRA wraps applied.
        dataloader: Yields batches of prompt pairs.
        tokenizer: For decoding.
        device: Torch device.
        intervened_layers: Indices of intervened layers.
        hidden_dim: Hidden dimension of the model.

    Returns:
        Δr̂* tensor of shape (K, d) where K = len(intervened_layers).
    """
    model.eval()

    all_diffs: List[torch.Tensor] = []
    input_device = _get_input_device(model, device)

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Computing Δr̂*"):
            pos_ids = batch["positive_input_ids"].to(input_device)
            pos_mask = batch["positive_attention_mask"].to(input_device)
            neg_ids = batch["negative_input_ids"].to(input_device)
            neg_mask = batch["negative_attention_mask"].to(input_device)
            semantic_len = batch["semantic_len"]

            pos_out = model(
                input_ids=pos_ids, attention_mask=pos_mask,
                output_hidden_states=True,
            )
            neg_out = model(
                input_ids=neg_ids, attention_mask=neg_mask,
                output_hidden_states=True,
            )

            for b in range(pos_ids.shape[0]):
                s_len = semantic_len[b].item()
                batch_diffs = []
                for layer_idx in intervened_layers:
                    pos_hidden = pos_out.hidden_states[layer_idx + 1][b]
                    neg_hidden = neg_out.hidden_states[layer_idx + 1][b]

                    if s_len > 0:
                        pos_sem = pos_hidden[-s_len:, :].mean(dim=0)
                        neg_sem = neg_hidden[-s_len:, :].mean(dim=0)
                    else:
                        pos_sem = pos_hidden.mean(dim=0)
                        neg_sem = neg_hidden.mean(dim=0)

                    batch_diffs.append((pos_sem - neg_sem).detach().float().cpu())

                all_diffs.append(torch.stack(batch_diffs))

    steering_rep = torch.stack(all_diffs).mean(dim=0)
    return steering_rep


def project_representation(
    token_repr: torch.Tensor,
    steering_repr: torch.Tensor,
    beta: float = 2.0,
) -> torch.Tensor:
    """Eq.8: Project token representation onto steering direction.

    r̂_i* = r_i* + β × (r_i*^T · Δr̂* / ‖Δr̂*‖²) · Δr̂*

    Args:
        token_repr: Token representation of shape (d,) or (K, d).
        steering_repr: Steering representation Δr̂* of shape (d,) or (K, d).
        beta: Intervention strength (default 2.0).

    Returns:
        Projected representation of same shape as token_repr.
    """
    if beta == 0.0:
        return token_repr

    steering_repr = steering_repr.to(device=token_repr.device, dtype=token_repr.dtype)
    if steering_repr.dim() == 2 and token_repr.shape[-2:] != steering_repr.shape:
        steering_repr = steering_repr.mean(dim=0)

    norm_sq = (steering_repr * steering_repr).sum(dim=-1, keepdim=True).clamp(min=1e-8)
    dot = (token_repr * steering_repr).sum(dim=-1, keepdim=True)
    projection = beta * (dot / norm_sq) * steering_repr

    return token_repr + projection


class SteeringHookHandle:
    """Manages inference-time steering hooks registered on transformer layers."""

    def __init__(self, hooks):
        self._hooks = hooks

    def remove(self):
        for hook in self._hooks:
            hook.remove()
        self._hooks.clear()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.remove()


def _get_transformer_layers(model: nn.Module) -> nn.ModuleList:
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h
    raise ValueError("Cannot locate transformer layers")


def _get_input_device(model: nn.Module, fallback: torch.device) -> torch.device:
    try:
        embedding = model.get_input_embeddings()
        if embedding is not None:
            return embedding.weight.device
    except Exception:
        pass
    try:
        return next(model.parameters()).device
    except StopIteration:
        return fallback


def register_steering_hooks(
    model: nn.Module,
    intervened_layers: List[int],
    steering_repr: torch.Tensor,
    beta: float = 2.0,
) -> SteeringHookHandle:
    """Register Eq.8 projection hooks for inference-time output control.

    The hook modifies each selected layer's hidden-state output in-place in the
    forward graph used by ``generate``. ``steering_repr`` is expected to be the
    saved Δr̂* tensor of shape ``(K, hidden_dim)`` or a single vector of shape
    ``(hidden_dim,)``.
    """
    if beta == 0.0:
        return SteeringHookHandle([])

    layers = _get_transformer_layers(model)
    if steering_repr.dim() == 1:
        layer_vectors = {
            layer_idx: steering_repr for layer_idx in intervened_layers
        }
    else:
        if steering_repr.shape[0] != len(intervened_layers):
            raise ValueError(
                "steering_repr first dimension must match intervened_layers: "
                f"{steering_repr.shape[0]} != {len(intervened_layers)}"
            )
        layer_vectors = {
            layer_idx: steering_repr[pos]
            for pos, layer_idx in enumerate(intervened_layers)
        }

    hooks = []

    def make_hook(layer_idx: int):
        def hook_fn(module, args, output):
            hidden_states = output[0] if isinstance(output, tuple) else output
            steered = project_representation(
                hidden_states,
                layer_vectors[layer_idx],
                beta=beta,
            )
            if isinstance(output, tuple):
                return (steered,) + output[1:]
            return steered

        return hook_fn

    for layer_idx in intervened_layers:
        hooks.append(layers[layer_idx].register_forward_hook(make_hook(layer_idx)))

    return SteeringHookHandle(hooks)
