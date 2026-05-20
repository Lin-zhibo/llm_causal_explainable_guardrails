import torch
import torch.nn as nn


class DebiasLoRA(nn.Module):
    """Debias LoRA block that produces a low-rank correction.

    Eq.1: r̂_l = ΔW · r_{l-1} = BA · r_{l-1}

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
        input_dtype = hidden_states.dtype
        weight_dtype = self.A.weight.dtype
        r_hat = self.B(self.A(hidden_states.to(dtype=weight_dtype)))
        return r_hat.to(dtype=input_dtype)

    def extra_repr(self) -> str:
        return f"hidden_dim={self.hidden_dim}, rank={self.rank}"


class DebiasLayerWrapper(nn.Module):
    """Wraps a transformer layer to apply debiased representations.

    Captures the input r_{l-1}, runs the original layer forward,
    then optionally adds a scaled low-rank correction:
    output = original_layer_output + residual_scale * BA(r_{l-1}).
    """

    def __init__(
        self,
        original_layer: nn.Module,
        debias_lora: DebiasLoRA,
        residual_scale: float = 0.05,
    ):
        super().__init__()
        if residual_scale < 0:
            raise ValueError("residual_scale must be non-negative")
        self.original_layer = original_layer
        self.debias_lora = debias_lora
        self.residual_scale = float(residual_scale)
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
            output_hidden = output[0] if isinstance(output, tuple) else output
            if self.residual_scale == 0.0:
                self._last_r_hat = None
                return output
            lora_device = next(self.debias_lora.parameters()).device
            lora_input = hidden_states.to(device=lora_device)
            self._last_r_hat = self.debias_lora(lora_input).to(
                device=output_hidden.device,
                dtype=output_hidden.dtype,
            )
            debiased_hidden = output_hidden + self.residual_scale * self._last_r_hat
            if isinstance(output, tuple):
                return (debiased_hidden,) + output[1:]
            return debiased_hidden

        return output

    def extra_repr(self) -> str:
        return f"residual_scale={self.residual_scale}"
