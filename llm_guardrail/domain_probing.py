import torch
import torch.nn as nn

from .gradient_reversal import GradientReversal


class DomainProbing(nn.Module):
    """MLP-based domain probing module for adversarial learning.

    Takes the debiased representation of the semantic prompt portion
    r̂_l[-L_c:] and attempts to predict the direction label (positive/negative).

    Uses Gradient Reversal Layer to drive the DebiasLoRA toward producing
    direction-invariant representations.
    """

    def __init__(self, hidden_dim: int, hidden_size: int = 256, num_classes: int = 2):
        super().__init__()
        self.grl = GradientReversal(eta=0.1)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, num_classes),
        )

    def set_eta(self, eta: float):
        self.grl.eta = eta

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.grl(x)
        x = x.to(dtype=self.classifier[0].weight.dtype)
        return self.classifier(x)
