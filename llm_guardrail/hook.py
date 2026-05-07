import torch
import torch.nn as nn
from typing import Dict, List, Tuple


class RepresentationHook:
    """Captures intermediate layer representations during forward pass.

    Registers forward hooks on specified transformer layers to collect
    the hidden states (inputs and outputs) used by probing, training, and inference.
    """

    def __init__(self, model: nn.Module):
        self.model = model
        self._hooks = []
        self._representations: Dict[str, List[torch.Tensor]] = {}
        self._clear()

    def _clear(self):
        self._representations = {
            "inputs": [],
            "outputs": [],
        }

    def register(self, layer_indices: List[int]):
        """Register hooks on specified layer indices."""
        self.remove()
        layers = self._get_transformer_layers()

        for idx in layer_indices:
            layer = layers[idx]
            self._hooks.append(
                layer.register_forward_hook(
                    self._make_hook_fn(idx, "outputs"),
                    with_kwargs=True,
                )
            )
            self._hooks.append(
                layer.register_forward_pre_hook(
                    self._make_pre_hook_fn(idx, "inputs"),
                    with_kwargs=True,
                )
            )

    def register_all(self):
        """Register hooks on all transformer layers."""
        layers = self._get_transformer_layers()
        self.register(list(range(len(layers))))

    def _get_transformer_layers(self) -> nn.ModuleList:
        if hasattr(self.model, "model") and hasattr(self.model.model, "layers"):
            return self.model.model.layers
        if hasattr(self.model, "transformer") and hasattr(self.model.transformer, "h"):
            return self.model.transformer.h
        raise ValueError("Cannot locate transformer layers in model")

    def _make_hook_fn(self, layer_idx: int, key: str):
        def hook_fn(module, args, kwargs, output):
            self._representations[key].append((layer_idx, output[0] if isinstance(output, tuple) else output))

        return hook_fn

    def _make_pre_hook_fn(self, layer_idx: int, key: str):
        def pre_hook_fn(module, args, kwargs):
            self._representations[key].append((layer_idx, args[0]))

        return pre_hook_fn

    def get_representations(self, layer_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (input, output) representations for a specific layer."""
        inp = [t for idx, t in self._representations["inputs"] if idx == layer_idx]
        out = [t for idx, t in self._representations["outputs"] if idx == layer_idx]
        return inp[0] if inp else None, out[0] if out else None

    def get_all_representations(self) -> Dict[str, List[Tuple[int, torch.Tensor]]]:
        return dict(self._representations)

    def remove(self):
        for hook in self._hooks:
            hook.remove()
        self._hooks.clear()
        self._clear()
