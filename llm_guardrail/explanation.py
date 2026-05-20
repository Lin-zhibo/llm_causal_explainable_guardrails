import torch
from typing import List, Tuple


def compute_similarity_scores(
    token_reprs: torch.Tensor,
    steering_repr: torch.Tensor,
) -> torch.Tensor:
    """Eq.6: Compute per-token alignment with steering direction.

    Similarity_i = Δr̂* · r_i*

    Args:
        token_reprs: Token representations of shape (seq_len, d).
        steering_repr: Steering representation Δr̂* of shape (d,) or (K, d).

    Returns:
        Similarity scores of shape (seq_len,). Higher = more aligned with desired direction.
    """
    if steering_repr.dim() == 2:
        steering_repr = steering_repr.mean(dim=0)
    steering_repr = steering_repr.to(device=token_reprs.device, dtype=token_reprs.dtype)
    scores = torch.mv(token_reprs, steering_repr)
    return scores


def compute_overall_alignment(
    token_reprs: torch.Tensor,
    steering_repr: torch.Tensor,
) -> float:
    """Eq.7: Average alignment across all tokens.

    Alignment = (1/n) Σ Similarity_i
    """
    scores = compute_similarity_scores(token_reprs, steering_repr)
    return scores.mean().item()


def rank_tokens(
    token_reprs: torch.Tensor,
    steering_repr: torch.Tensor,
    top_k: int = 10,
) -> List[Tuple[int, float]]:
    """Rank tokens by similarity to steering direction.

    Returns top-k token indices and scores. Higher scores indicate
    stronger alignment with the desired attribute.
    """
    scores = compute_similarity_scores(token_reprs, steering_repr)
    values, indices = torch.topk(scores, min(top_k, len(scores)))
    return [(idx.item(), val.item()) for idx, val in zip(indices, values)]


def find_misaligned_tokens(
    token_reprs: torch.Tensor,
    steering_repr: torch.Tensor,
    top_k: int = 10,
) -> List[Tuple[int, float]]:
    """Find tokens that are least aligned with the desired direction.

    These tokens contribute most to undesired behavior.
    """
    scores = compute_similarity_scores(token_reprs, steering_repr)
    values, indices = torch.topk(scores, min(top_k, len(scores)), largest=False)
    return [(idx.item(), val.item()) for idx, val in zip(indices, values)]


def get_token_similarity_map(
    token_reprs: torch.Tensor,
    steering_repr: torch.Tensor,
) -> torch.Tensor:
    """Return normalized similarity scores for all tokens (for visualization)."""
    scores = compute_similarity_scores(token_reprs, steering_repr)
    min_val = scores.min()
    max_val = scores.max()
    if max_val - min_val > 1e-8:
        return (scores - min_val) / (max_val - min_val)
    return torch.zeros_like(scores)
