import torch
import torch.nn as nn


class DebiasLoRA(nn.Module):
    """Debias LoRA Block that replaces intermediate state.

    Eq.1: r̂_l = ΔW · r_{l-1} = BA · r_{l-1}

    Unlike standard LoRA (which adds a residual), this directly replaces
    the original intermediate state with a low-rank projection.

    B ∈ R^{d×m}, A ∈ R^{m×d}, where m ≪ d.
    """

    def __init__(self, hidden_dim: int, rank: int = 8):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.rank = rank

        self.A = nn.Linear(hidden_dim, rank, bias=False)
        self.B = nn.Linear(rank, hidden_dim, bias=False)

        nn.init.kaiming_uniform_(self.A.weight, a=5 ** 0.5)
        nn.init.zeros_(self.B.weight)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.B(self.A(hidden_states))

    def extra_repr(self) -> str:
        return f"hidden_dim={self.hidden_dim}, rank={self.rank}"


class DebiasLayerWrapper(nn.Module):
    """Wraps a transformer layer to apply debiased representations.

    Captures the input r_{l-1}, runs the original layer forward,
    then optionally replaces the output with r̂_l = BA · r_{l-1}.
    """

    def __init__(self, original_layer: nn.Module, debias_lora: DebiasLoRA):
        super().__init__()
        self.original_layer = original_layer
        self.debias_lora = debias_lora
        self._debias_enabled = True
        self._last_input: torch.Tensor | None = None
        self._last_r_hat: torch.Tensor | None = None

    def enable_debias(self):
        self._debias_enabled = True

    def disable_debias(self):
        self._debias_enabled = False

    def forward(self, hidden_states, *args, **kwargs):
        self._last_input = hidden_states

        output = self.original_layer(hidden_states, *args, **kwargs)

        if self._debias_enabled:
            self._last_r_hat = self.debias_lora(hidden_states)
            if isinstance(output, tuple):
                return (self._last_r_hat,) + output[1:]
            return self._last_r_hat

        return output
