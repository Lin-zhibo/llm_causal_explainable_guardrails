import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from typing import List, Tuple
import numpy as np

from .hook import RepresentationHook


class LayerProbingSelector:
    """Selects the most effective layers for intervention via probing accuracy.

    Trains a linear classifier on each layer's representations to predict
    the direction label. Ranks layers by probing accuracy and selects top-K.

    Paper Section 4.1: "We employ a probing classifier to measure the
    outcome-relatedness of each layer."
    """

    def __init__(self, hidden_dim: int, num_classes: int = 2):
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        self.probes: List[nn.Linear] = []
        self.accuracies: List[float] = []

    def _build_probe(self) -> nn.Linear:
        return nn.Linear(self.hidden_dim, self.num_classes)

    @staticmethod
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

    def collect_layer_representations(
        self,
        model: nn.Module,
        dataloader: DataLoader,
        num_layers: int,
        device: torch.device,
    ) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        """Collect representations from all layers for all batches.

        Returns list of (representations, labels) per layer.
        """
        hook = RepresentationHook(model)
        actual_num_layers = len(hook._get_transformer_layers())
        if actual_num_layers != num_layers:
            raise ValueError(
                "Configured num_layers does not match loaded model: "
                f"{num_layers} != {actual_num_layers}. Update the YAML config "
                "or call layer selection with the model's actual layer count."
            )

        hook.register(list(range(num_layers)))
        input_device = self._get_input_device(model, device)

        layer_reps = {i: {"reps": [], "labels": []} for i in range(num_layers)}

        model.eval()
        with torch.no_grad():
            for batch in dataloader:
                input_ids = batch["input_ids"].to(input_device)
                attention_mask = batch["attention_mask"].to(input_device)
                semantic_len = batch["semantic_len"].to(device)
                direction_labels = batch["direction_label"].to(device)

                hook._clear()
                _ = model(input_ids=input_ids, attention_mask=attention_mask)

                outputs_by_layer = hook.get_all_representations()["outputs"]

                for layer_idx, hidden_states in outputs_by_layer:
                    # hidden_states: (batch, seq_len, hidden_dim)
                    # Extract semantic portion: last semantic_len tokens
                    batch_size = hidden_states.shape[0]
                    semantic_reps = []
                    semantic_labels = []
                    for b in range(batch_size):
                        s_len = semantic_len[b].item()
                        if s_len > 0:
                            sem_rep = hidden_states[b, -s_len:, :].mean(dim=0)
                            semantic_reps.append(sem_rep)
                            semantic_labels.append(direction_labels[b].item())

                    if semantic_reps:
                        layer_reps[layer_idx]["reps"].append(
                            torch.stack(semantic_reps).detach().float().cpu()
                        )
                        layer_reps[layer_idx]["labels"].append(
                            torch.tensor(semantic_labels, dtype=torch.long)
                        )

        hook.remove()

        result = []
        for i in range(num_layers):
            if layer_reps[i]["reps"]:
                reps = torch.cat(layer_reps[i]["reps"], dim=0)
                labels = torch.cat(layer_reps[i]["labels"], dim=0)
                result.append((reps, labels))
            else:
                result.append((None, None))
        return result

    def select_layers(
        self,
        model: nn.Module,
        dataloader: DataLoader,
        num_layers: int,
        num_select: int,
        device: torch.device,
        epochs: int = 5,
    ) -> List[int]:
        """Train probes on each layer and return top-K layer indices.

        Args:
            model: The LLM to probe.
            dataloader: Dataloader yielding batches with input_ids, attention_mask,
                        semantic_len, and direction_label.
            num_layers: Total number of transformer layers.
            num_select: Number of layers to select (K).
            device: Torch device.
            epochs: Number of training epochs for each probe.

        Returns:
            List of selected layer indices sorted by probing accuracy (descending).
        """
        layer_data = self.collect_layer_representations(
            model, dataloader, num_layers, device
        )

        self.probes = []
        self.accuracies = []

        for layer_idx, (reps, labels) in enumerate(layer_data):
            if reps is None or len(reps) < 10:
                self.accuracies.append(0.0)
                self.probes.append(None)
                continue

            n = len(reps)
            split = int(n * 0.8)
            indices = torch.randperm(n)
            train_reps = reps[indices[:split]].to(device=device, dtype=torch.float32)
            train_labels = labels[indices[:split]].to(device=device, dtype=torch.long)
            val_reps = reps[indices[split:]].to(device=device, dtype=torch.float32)
            val_labels = labels[indices[split:]].to(device=device, dtype=torch.long)

            probe = self._build_probe().to(device)
            optimizer = torch.optim.Adam(probe.parameters(), lr=1e-3)
            criterion = nn.CrossEntropyLoss()

            for _ in range(epochs):
                probe.train()
                optimizer.zero_grad()
                logits = probe(train_reps)
                loss = criterion(logits, train_labels)
                loss.backward()
                optimizer.step()

            probe.eval()
            with torch.no_grad():
                val_logits = probe(val_reps)
                preds = val_logits.argmax(dim=-1)
                acc = (preds == val_labels).float().mean().item()

            self.probes.append(probe)
            self.accuracies.append(acc)

        ranked = sorted(
            range(len(self.accuracies)),
            key=lambda i: self.accuracies[i],
            reverse=True,
        )
        selected = ranked[:num_select]
        return sorted(selected)

    def get_probe_accuracy(self, layer_idx: int) -> float:
        """Return probing accuracy for a given layer."""
        if layer_idx < len(self.accuracies):
            return self.accuracies[layer_idx]
        return 0.0
