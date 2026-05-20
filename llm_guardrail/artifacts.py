import json
import os
from datetime import datetime, timezone
from typing import Any

import torch
from safetensors.torch import load_file, save_file

from .debias_lora import DebiasLayerWrapper


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def save_guardrail_artifact(
    output_dir: str,
    config: dict,
    model_name: str,
    attribute: str,
    intervened_layers: list[int],
    tokenizer=None,
    model=None,
    save_hf_metadata: bool = True,
    save_full_model: bool = False,
):
    """Save a portable metadata bundle for a trained guardrail artifact.

    This does not duplicate the base model weights by default. It records the
    base model identity, guardrail hyperparameters, selected layers, and small
    HuggingFace metadata needed to reload the tokenizer/config consistently.
    """
    os.makedirs(output_dir, exist_ok=True)

    artifact_files = sorted(
        name for name in os.listdir(output_dir)
        if os.path.isfile(os.path.join(output_dir, name))
    )
    metadata = {
        "artifact_type": "llm_guardrail",
        "format_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "base_model": model_name,
        "attribute": attribute,
        "intervened_layers": list(intervened_layers),
        "files": artifact_files,
        "model": _jsonable(config.get("model", {})),
        "steering": _jsonable(config.get("steering", {})),
        "training": _jsonable(config.get("training", {})),
    }

    metadata_path = os.path.join(output_dir, "llm_guardrail_config.json")
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    if save_hf_metadata:
        hf_dir = os.path.join(output_dir, "hf_metadata")
        os.makedirs(hf_dir, exist_ok=True)

        if tokenizer is not None:
            tokenizer.save_pretrained(hf_dir)
            chat_template = getattr(tokenizer, "chat_template", None)
            if chat_template:
                with open(os.path.join(hf_dir, "chat_template.jinja"), "w", encoding="utf-8") as f:
                    f.write(chat_template)

        if model is not None:
            if hasattr(model, "config"):
                model.config.save_pretrained(hf_dir)
            generation_config = getattr(model, "generation_config", None)
            if generation_config is not None:
                generation_config.save_pretrained(hf_dir)

    if save_full_model:
        if model is None:
            raise ValueError("save_full_model=True requires a model instance")
        model_dir = os.path.join(output_dir, "base_model")
        restored_layers = _temporarily_unwrap_debias_layers(model)
        try:
            model.save_pretrained(model_dir, safe_serialization=True)
        finally:
            _restore_debias_layers(model, restored_layers)

    return metadata_path


def save_steering_artifacts(
    output_dir: str,
    delta: torch.Tensor,
    intervened_layers: list[int],
) -> tuple[str, str]:
    """Save steering representation in both PyTorch and safetensors formats."""
    os.makedirs(output_dir, exist_ok=True)

    pt_path = os.path.join(output_dir, "steering.pt")
    safetensors_path = os.path.join(output_dir, "steering.safetensors")

    layers = [int(x) for x in intervened_layers]
    torch.save({"delta": delta, "layers": layers}, pt_path)
    save_file(
        {
            "delta": delta.detach().cpu(),
            "layers": torch.tensor(layers, dtype=torch.long),
        },
        safetensors_path,
        metadata={"format": "llm_guardrail_steering", "version": "1"},
    )

    return pt_path, safetensors_path


def load_steering_artifact(output_dir: str) -> dict[str, Any]:
    """Load steering representation, preferring safetensors over .pt."""
    safetensors_path = os.path.join(output_dir, "steering.safetensors")
    pt_path = os.path.join(output_dir, "steering.pt")

    if os.path.exists(safetensors_path):
        tensors = load_file(safetensors_path, device="cpu")
        layers = tensors["layers"].to(dtype=torch.long).tolist()
        return {
            "delta": tensors["delta"],
            "layers": [int(x) for x in layers],
        }

    if os.path.exists(pt_path):
        data = torch.load(pt_path, map_location="cpu")
        if "layers" in data:
            data["layers"] = [int(x) for x in data["layers"]]
        return data

    raise FileNotFoundError(
        f"No steering artifact found at {safetensors_path} or {pt_path}"
    )


def _get_transformer_layers(model):
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h
    return None


def _temporarily_unwrap_debias_layers(model):
    layers = _get_transformer_layers(model)
    if layers is None:
        return []

    restored = []
    for idx, layer in enumerate(layers):
        if isinstance(layer, DebiasLayerWrapper):
            restored.append((idx, layer))
            layers[idx] = layer.original_layer
    return restored


def _restore_debias_layers(model, restored_layers):
    if not restored_layers:
        return
    layers = _get_transformer_layers(model)
    if layers is None:
        return
    for idx, wrapper in restored_layers:
        layers[idx] = wrapper
