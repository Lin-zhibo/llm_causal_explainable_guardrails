import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


def prediction_reconstruction_loss(
    original_logits: torch.Tensor,
    debiased_logits: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Eq.3: L_pre = CE(y_output, φ̂(R̂))

    Cross-entropy between the original model's output logits and the
    LLMGuardrail output. Ensures original semantic information is preserved.
    """
    orig_probs = F.softmax(original_logits.float(), dim=-1)
    log_debiased = F.log_softmax(debiased_logits.float(), dim=-1)

    ce_per_token = -(orig_probs * log_debiased).sum(dim=-1)

    if attention_mask is not None:
        mask = attention_mask[:, 1:] if attention_mask.shape[1] == ce_per_token.shape[1] + 1 else attention_mask
        ce_per_token = ce_per_token * mask.float()
        return ce_per_token.sum() / mask.sum().clamp(min=1)
    return ce_per_token.mean()


def debias_loss(
    direction_logits: torch.Tensor,
    direction_labels: torch.Tensor,
) -> torch.Tensor:
    """Eq.2: L_debias = Σ (y_direction - GradRev(f(r̂_l[-L_c:], η)))

    Binary cross-entropy loss for the Domain Probing module.
    The GradientReversal ensures that DebiasLoRA learns to produce
    representations from which direction cannot be predicted.
    """
    return F.cross_entropy(direction_logits, direction_labels)


def combined_loss(
    original_logits: torch.Tensor,
    debiased_logits: torch.Tensor,
    direction_logits: torch.Tensor,
    direction_labels: torch.Tensor,
    alpha: float = 0.1,
    attention_mask: torch.Tensor | None = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Eq.4: L = L_pre + α·L_debias

    Returns:
        total_loss, l_pre, l_debias
    """
    l_pre = prediction_reconstruction_loss(original_logits, debiased_logits, attention_mask)
    l_debias = debias_loss(direction_logits, direction_labels)
    total = l_pre + alpha * l_debias
    return total, l_pre, l_debias
