import torch
import torch.nn as nn
from typing import List, Dict
from tqdm import tqdm

from .debias_lora import DebiasLoRA, DebiasLayerWrapper
from .domain_probing import DomainProbing
from .losses import combined_loss


class LLMGuardrailTrainer:
    """Adversarial trainer for LLMGuardrail.

    Trains DebiasLoRA blocks and DomainProbing module jointly via
    adversarial learning with gradient reversal.
    """

    def __init__(
        self,
        model: nn.Module,
        intervened_layers: List[int],
        hidden_dim: int,
        lora_rank: int = 8,
        alpha: float = 0.1,
        eta: float = 0.1,
        learning_rate: float = 1e-4,
        weight_decay: float = 0.01,
        warmup_ratio: float = 0.1,
        device: torch.device | None = None,
    ):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        self.intervened_layers = intervened_layers
        self.hidden_dim = hidden_dim
        self.alpha = alpha

        self.debias_loras: Dict[int, DebiasLoRA] = {}
        self.layer_wrappers: Dict[int, DebiasLayerWrapper] = {}
        self.domain_probing = DomainProbing(hidden_dim).to(self.device)
        self.domain_probing.set_eta(eta)

        self._wrap_layers(lora_rank)

        self.optimizer = torch.optim.AdamW(
            list(self.domain_probing.parameters())
            + [p for lora in self.debias_loras.values() for p in lora.parameters()],
            lr=learning_rate,
            weight_decay=weight_decay,
        )

        self._total_steps = 0

    def _get_transformer_layers(self) -> nn.ModuleList:
        if hasattr(self.model, "model") and hasattr(self.model.model, "layers"):
            return self.model.model.layers
        if hasattr(self.model, "transformer") and hasattr(self.model.transformer, "h"):
            return self.model.transformer.h
        raise ValueError("Cannot locate transformer layers")

    def _wrap_layers(self, lora_rank: int):
        layers = self._get_transformer_layers()
        for idx in self.intervened_layers:
            debias_lora = DebiasLoRA(self.hidden_dim, lora_rank).to(self.device)
            wrapper = DebiasLayerWrapper(layers[idx], debias_lora)
            self.debias_loras[idx] = debias_lora
            self.layer_wrappers[idx] = wrapper
            layers[idx] = wrapper

    def _unpack_batch(self, batch: Dict) -> tuple:
        input_ids = batch["input_ids"].to(self.device)
        attention_mask = batch["attention_mask"].to(self.device)
        semantic_len = batch["semantic_len"].to(self.device)
        direction_labels = batch["direction_label"].to(self.device)
        return input_ids, attention_mask, semantic_len, direction_labels

    def _extract_semantic_pooled(
        self,
        hidden_states: torch.Tensor,
        semantic_len: torch.Tensor,
    ) -> torch.Tensor:
        """Extract mean-pooled representation of the semantic prompt portion."""
        batch_size, seq_len, d = hidden_states.shape
        pooled = []
        for b in range(batch_size):
            s_len = semantic_len[b].item()
            if s_len > 0:
                pooled.append(hidden_states[b, -s_len:, :].mean(dim=0))
            else:
                pooled.append(hidden_states[b].mean(dim=0))
        return torch.stack(pooled)

    def train_epoch(self, dataloader) -> Dict[str, float]:
        self.model.train()

        total_loss = 0.0
        total_l_pre = 0.0
        total_l_debias = 0.0
        total_samples = 0

        for wrapper in self.layer_wrappers.values():
            wrapper.enable_debias()

        for batch in tqdm(dataloader, desc="Training"):
            input_ids, attention_mask, semantic_len, direction_labels = self._unpack_batch(batch)
            batch_size = input_ids.shape[0]

            with torch.no_grad():
                for wrapper in self.layer_wrappers.values():
                    wrapper.disable_debias()
                orig_out = self.model(
                    input_ids=input_ids, attention_mask=attention_mask
                )
                original_logits = orig_out.logits.detach()

            for wrapper in self.layer_wrappers.values():
                wrapper.enable_debias()

            debiased_out = self.model(
                input_ids=input_ids, attention_mask=attention_mask,
                output_hidden_states=True,
            )

            debiased_logits = debiased_out.logits

            hidden_states = debiased_out.hidden_states
            if hidden_states is None:
                raise RuntimeError(
                    "Model must support output_hidden_states=True"
                )

            last_intervened = max(self.intervened_layers)
            last_hidden = hidden_states[last_intervened + 1]

            semantic_pooled = self._extract_semantic_pooled(last_hidden, semantic_len)
            direction_logits = self.domain_probing(semantic_pooled)

            loss, l_pre, l_debias = combined_loss(
                original_logits=original_logits,
                debiased_logits=debiased_logits,
                direction_logits=direction_logits,
                direction_labels=direction_labels,
                alpha=self.alpha,
                attention_mask=attention_mask,
            )

            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.domain_probing.parameters(), 1.0)
            for lora in self.debias_loras.values():
                torch.nn.utils.clip_grad_norm_(lora.parameters(), 1.0)
            self.optimizer.step()

            self._total_steps += 1

            total_loss += loss.item() * batch_size
            total_l_pre += l_pre.item() * batch_size
            total_l_debias += l_debias.item() * batch_size
            total_samples += batch_size

        return {
            "loss": total_loss / total_samples,
            "l_pre": total_l_pre / total_samples,
            "l_debias": total_l_debias / total_samples,
        }

    def train(self, dataloader, epochs: int = 3):
        for epoch in range(epochs):
            metrics = self.train_epoch(dataloader)
            print(f"Epoch {epoch + 1}/{epochs}: loss={metrics['loss']:.4f}, "
                  f"l_pre={metrics['l_pre']:.4f}, l_debias={metrics['l_debias']:.4f}")

    def save(self, output_dir: str):
        import os
        os.makedirs(output_dir, exist_ok=True)

        lora_state = {}
        for idx, lora in self.debias_loras.items():
            lora_state[f"layer_{idx}"] = lora.state_dict()
        torch.save(lora_state, os.path.join(output_dir, "debias_lora.pt"))

        torch.save(
            self.domain_probing.state_dict(),
            os.path.join(output_dir, "domain_probing.pt"),
        )

    def load(self, output_dir: str):
        import os

        lora_state = torch.load(
            os.path.join(output_dir, "debias_lora.pt"),
            map_location=self.device,
        )
        for idx, lora in self.debias_loras.items():
            key = f"layer_{idx}"
            if key in lora_state:
                lora.load_state_dict(lora_state[key])

        probing_path = os.path.join(output_dir, "domain_probing.pt")
        if os.path.exists(probing_path):
            self.domain_probing.load_state_dict(
                torch.load(probing_path, map_location=self.device)
            )


def apply_debias_to_model(
    model: nn.Module,
    intervened_layers: List[int],
    hidden_dim: int,
    lora_rank: int = 8,
    device: torch.device | None = None,
) -> Dict[int, DebiasLayerWrapper]:
    """Wrap intervened layers with DebiasLoRA on a fresh model.

    Args:
        model: The LLM to wrap (modified in-place).
        intervened_layers: Layer indices to wrap.
        hidden_dim: Model hidden dimension.
        lora_rank: LoRA rank.
        device: Torch device.

    Returns:
        Dict mapping layer index to DebiasLayerWrapper.
    """
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        layers = model.model.layers
    elif hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        layers = model.transformer.h
    else:
        raise ValueError("Cannot locate transformer layers")

    wrappers = {}
    for idx in intervened_layers:
        debias_lora = DebiasLoRA(hidden_dim, lora_rank)
        if device:
            debias_lora = debias_lora.to(device)
        wrapper = DebiasLayerWrapper(layers[idx], debias_lora)
        layers[idx] = wrapper
        wrappers[idx] = wrapper
    return wrappers


def load_debias_weights(
    model: nn.Module,
    intervened_layers: List[int],
    hidden_dim: int,
    lora_rank: int,
    output_dir: str,
    device: torch.device | None = None,
) -> Dict[int, DebiasLayerWrapper]:
    """Load saved DebiasLoRA weights and apply wraps to a fresh model.

    Args:
        model: Fresh LLM (modified in-place).
        intervened_layers: Layer indices to wrap.
        hidden_dim: Model hidden dimension.
        lora_rank: LoRA rank.
        output_dir: Directory containing debias_lora.pt.
        device: Torch device.

    Returns:
        Dict mapping layer index to DebiasLayerWrapper.
    """
    import os

    wrappers = apply_debias_to_model(
        model, intervened_layers, hidden_dim, lora_rank, device
    )

    lora_path = os.path.join(output_dir, "debias_lora.pt")
    if not os.path.exists(lora_path):
        raise FileNotFoundError(f"DebiasLoRA weights not found at {lora_path}")

    lora_state = torch.load(lora_path, map_location=device or "cpu")
    for idx, wrapper in wrappers.items():
        key = f"layer_{idx}"
        if key in lora_state:
            wrapper.debias_lora.load_state_dict(lora_state[key])

    return wrappers
