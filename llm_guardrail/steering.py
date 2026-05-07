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

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Computing Δr̂*"):
            pos_ids = batch["positive_input_ids"].to(device)
            pos_mask = batch["positive_attention_mask"].to(device)
            neg_ids = batch["negative_input_ids"].to(device)
            neg_mask = batch["negative_attention_mask"].to(device)
            semantic_len = batch["semantic_len"].to(device)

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

                    batch_diffs.append(pos_sem - neg_sem)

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
    if token_repr.dim() == 2:
        norm_sq = (steering_repr * steering_repr).sum(dim=-1, keepdim=True).clamp(min=1e-8)
        dot = (token_repr * steering_repr).sum(dim=-1, keepdim=True)
        projection = beta * (dot / norm_sq) * steering_repr
    else:
        norm_sq = steering_repr.dot(steering_repr).clamp(min=1e-8)
        dot = token_repr.dot(steering_repr)
        projection = beta * (dot / norm_sq) * steering_repr

    return token_repr + projection
