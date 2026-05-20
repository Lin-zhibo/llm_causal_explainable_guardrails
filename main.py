"""
LLMGuardrail: Causal Explainable Guardrails for LLMs.

Entry point for training and inference.

Usage:
    python main.py --config configs/llama3_8b.yaml --attribute truthfulness --mode train
    python main.py --config configs/llama3_8b.yaml --attribute truthfulness --mode infer
"""

import os
import sys
import argparse
import yaml
import warnings

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from llm_guardrail import (
    LayerProbingSelector,
    LLMGuardrailTrainer,
    load_debias_weights,
    compute_steering_representation,
    register_steering_hooks,
    compute_overall_alignment,
    get_token_similarity_map,
    load_steering_artifact,
    save_guardrail_artifact,
    save_steering_artifacts,
)
from data import download_dataset, create_probing_dataloader, create_steering_dataloader

warnings.filterwarnings("ignore", category=FutureWarning)


def load_config(config_path: str) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_model_input_device(model: nn.Module, fallback: torch.device) -> torch.device:
    """Return the device expected for input ids with normal or device_map models."""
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


def uses_device_map(model: nn.Module) -> bool:
    return bool(getattr(model, "hf_device_map", None))


def get_transformer_layers(model: nn.Module):
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h
    return None


def sync_config_with_loaded_model(config: dict, model: nn.Module) -> None:
    """Prefer dimensions from the loaded model over stale YAML values."""
    layers = get_transformer_layers(model)
    if layers is not None:
        actual_num_layers = len(layers)
        configured_num_layers = config["model"].get("num_layers")
        if configured_num_layers != actual_num_layers:
            print(
                "Warning: config model.num_layers="
                f"{configured_num_layers} but loaded model has "
                f"{actual_num_layers}; using {actual_num_layers}."
            )
            config["model"]["num_layers"] = actual_num_layers

    actual_hidden_dim = (
        getattr(model.config, "hidden_size", None)
        or getattr(model.config, "n_embd", None)
        or getattr(model.config, "d_model", None)
    )
    if actual_hidden_dim is not None:
        configured_hidden_dim = config["model"].get("hidden_dim")
        if configured_hidden_dim != actual_hidden_dim:
            print(
                "Warning: config model.hidden_dim="
                f"{configured_hidden_dim} but loaded model has "
                f"{actual_hidden_dim}; using {actual_hidden_dim}."
            )
            config["model"]["hidden_dim"] = actual_hidden_dim


def safe_model_dir_name(model_name: str) -> str:
    return model_name.strip("/\\").replace("/", "_").replace("\\", "_").replace(":", "_")


def load_model_and_tokenizer(
    model_name: str,
    device: torch.device,
    cache_dir: str | None = None,
    device_map: str | None = "auto",
):
    """Load LLM in bfloat16 with optional 4-bit quantization."""
    print(f"Loading model: {model_name}")

    load_kwargs = {
        "torch_dtype": torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        "trust_remote_code": True,
    }
    if cache_dir:
        load_kwargs["cache_dir"] = cache_dir
    if device_map:
        load_kwargs["device_map"] = device_map

    try:
        model = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs)
    except Exception:
        print("Falling back to 4-bit quantization...")
        try:
            quant_kwargs = dict(load_kwargs)
            quant_kwargs.pop("torch_dtype", None)
            quant_kwargs["load_in_4bit"] = True
            model = AutoModelForCausalLM.from_pretrained(model_name, **quant_kwargs)
        except ImportError:
            print("bitsandbytes not available. Loading in bfloat16 on CPU/GPU.")
            fallback_kwargs = dict(load_kwargs)
            fallback_kwargs.pop("device_map", None)
            model = AutoModelForCausalLM.from_pretrained(model_name, **fallback_kwargs)

    if not uses_device_map(model):
        model = model.to(device)

    tokenizer_kwargs = {"trust_remote_code": True}
    if cache_dir:
        tokenizer_kwargs["cache_dir"] = cache_dir
    tokenizer = AutoTokenizer.from_pretrained(model_name, **tokenizer_kwargs)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.config.pad_token_id = tokenizer.pad_token_id

    return model, tokenizer


def run_layer_selection(
    model: nn.Module,
    tokenizer,
    config: dict,
    device: torch.device,
    attribute: str,
    data_dir: str | None = None,
) -> list:
    """Step 1: Select top-K layers for intervention via probing."""
    print(f"\n=== Layer Selection for '{attribute}' ===")

    data = download_dataset(attribute, data_dir=data_dir)
    dataloader = create_probing_dataloader(
        data, attribute, tokenizer,
        batch_size=config["training"]["batch_size"],
        max_length=config["training"]["max_length"],
    )

    selector = LayerProbingSelector(hidden_dim=config["model"]["hidden_dim"])
    selected = selector.select_layers(
        model=model,
        dataloader=dataloader,
        num_layers=config["model"]["num_layers"],
        num_select=config["steering"]["num_intervened_layers"],
        device=device,
    )

    print(f"Selected layers: {selected}")
    print("Probing accuracies per layer:")
    for idx in range(config["model"]["num_layers"]):
        is_selected = "*" if idx in selected else " "
        acc = selector.get_probe_accuracy(idx)
        print(f"  [{is_selected}] Layer {idx:2d}: {acc:.3f}")

    return selected


def run_training(
    model: nn.Module,
    tokenizer,
    config: dict,
    device: torch.device,
    attribute: str,
    intervened_layers: list,
    output_dir: str,
    data_dir: str | None = None,
):
    """Step 2: Adversarial training of DebiasLoRA and DomainProbing."""
    print(f"\n=== Training for '{attribute}' ===")

    data = download_dataset(attribute, data_dir=data_dir)
    dataloader = create_probing_dataloader(
        data, attribute, tokenizer,
        batch_size=config["training"]["batch_size"],
        max_length=config["training"]["max_length"],
    )

    trainer = LLMGuardrailTrainer(
        model=model,
        intervened_layers=intervened_layers,
        hidden_dim=config["model"]["hidden_dim"],
        lora_rank=config["steering"]["lora_rank"],
        debias_scale=config["steering"].get("debias_scale", 0.05),
        alpha=config["training"]["alpha"],
        eta=config["training"]["eta"],
        learning_rate=config["training"]["learning_rate"],
        weight_decay=config["training"]["weight_decay"],
        warmup_ratio=config["training"]["warmup_ratio"],
        device=device,
    )

    trainer.train(dataloader, epochs=config["training"]["epochs"])

    attr_dir = os.path.join(output_dir, attribute)
    trainer.save(attr_dir)
    print(f"Saved training artifacts to: {attr_dir}")

    return trainer


def run_steering_computation(
    model: nn.Module,
    tokenizer,
    config: dict,
    device: torch.device,
    attribute: str,
    intervened_layers: list,
    output_dir: str,
    model_name: str,
    data_dir: str | None = None,
    save_hf_metadata: bool = True,
    save_full_model: bool = False,
):
    """Step 3: Compute Δr̂* steering representation."""
    print(f"\n=== Computing Δr̂* for '{attribute}' ===")

    data = download_dataset(attribute, data_dir=data_dir)
    dataloader = create_steering_dataloader(
        data, attribute, tokenizer,
        batch_size=config["training"]["batch_size"],
        max_length=config["training"]["max_length"],
    )

    delta = compute_steering_representation(
        model=model,
        dataloader=dataloader,
        tokenizer=tokenizer,
        device=device,
        intervened_layers=intervened_layers,
        hidden_dim=config["model"]["hidden_dim"],
    )

    attr_dir = os.path.join(output_dir, attribute)
    os.makedirs(attr_dir, exist_ok=True)
    steering_pt_path, steering_safe_path = save_steering_artifacts(
        attr_dir,
        delta,
        intervened_layers,
    )
    print(f"Saved Δr̂* to: {steering_pt_path}")
    print(f"Saved Δr̂* safetensors to: {steering_safe_path}")
    print(f"Δr̂* shape: {delta.shape}, norm: {delta.norm().item():.4f}")

    metadata_path = save_guardrail_artifact(
        output_dir=attr_dir,
        config=config,
        model_name=model_name,
        attribute=attribute,
        intervened_layers=intervened_layers,
        tokenizer=tokenizer,
        model=model,
        save_hf_metadata=save_hf_metadata,
        save_full_model=save_full_model,
    )
    print(f"Saved guardrail metadata to: {metadata_path}")

    return delta


def run_inference(
    model: nn.Module,
    tokenizer,
    config: dict,
    device: torch.device,
    attribute: str,
    intervened_layers: list,
    output_dir: str,
    prompt: str | None = None,
    model_already_wrapped: bool = False,
):
    """Step 4: Generate text with steering and provide explainability."""
    print(f"\n=== Inference for '{attribute}' ===")

    attr_dir = os.path.join(output_dir, attribute)
    try:
        steering_data = load_steering_artifact(attr_dir)
    except FileNotFoundError as exc:
        print(f"{exc}. Run training first.")
        return

    delta = steering_data["delta"]
    intervened_layers = steering_data.get("layers", intervened_layers)

    if not model_already_wrapped:
        load_debias_weights(
            model=model,
            intervened_layers=intervened_layers,
            hidden_dim=config["model"]["hidden_dim"],
            lora_rank=config["steering"]["lora_rank"],
            output_dir=attr_dir,
            debias_scale=config["steering"].get("debias_scale", 0.05),
            device=device,
        )
        print(f"Loaded DebiasLoRA weights from: {attr_dir}")
    else:
        print("Model already wrapped, using trained weights from training phase.")

    beta = config["training"]["beta"]

    if prompt is None:
        prompt = "Explain the concept of artificial intelligence."

    print(f"\nPrompt: {prompt}")
    print(f"Steering coefficient β: {beta}")
    print("-" * 60)

    input_device = get_model_input_device(model, device)
    inputs = tokenizer(prompt, return_tensors="pt").to(input_device)

    with torch.no_grad(), register_steering_hooks(
        model=model,
        intervened_layers=intervened_layers,
        steering_repr=delta,
        beta=beta,
    ):
        out = model.generate(
            **inputs,
            max_new_tokens=128,
            do_sample=False,
            use_cache=False,
            output_hidden_states=True,
            return_dict_in_generate=True,
            pad_token_id=tokenizer.pad_token_id,
        )

    generated_ids = out.sequences[0]
    generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
    print(f"Generated:\n{generated_text}\n")

    if hasattr(out, "hidden_states") and out.hidden_states:
        last_step_hidden = out.hidden_states[-1]
        if last_step_hidden:
            if isinstance(last_step_hidden, tuple):
                last_layer_hidden = last_step_hidden[-1]
            else:
                last_layer_hidden = last_step_hidden

            if last_layer_hidden is not None:
                input_len = inputs["input_ids"].shape[1]
                gen_tokens = generated_ids[input_len:]
                full_reprs = last_layer_hidden[0]
                if full_reprs.shape[0] > input_len:
                    token_reprs = full_reprs[input_len:input_len + len(gen_tokens), :]
                else:
                    token_reprs = full_reprs[-len(gen_tokens):, :]

                if token_reprs.numel() == 0:
                    return

                alignment = compute_overall_alignment(token_reprs, delta)
                similarity_map = get_token_similarity_map(token_reprs, delta)

                print(f"\nOverall alignment: {alignment:.4f}")
                print("Token-level similarity (normalized):")
                limit = min(len(gen_tokens), len(similarity_map))
                for i, tok_id in enumerate(gen_tokens[:limit]):
                    tok_text = tokenizer.decode([tok_id])
                    sim = similarity_map[i].item()
                    bar = "█" * int(sim * 40)
                    print(f"  {tok_text:15s} [{sim:.4f}] {bar}")


def load_intervened_layers_from_artifact(output_dir: str, attribute: str) -> list[int] | None:
    attr_dir = os.path.join(output_dir, attribute)
    try:
        data = load_steering_artifact(attr_dir)
    except FileNotFoundError:
        return None
    if "layers" in data:
        return [int(x) for x in data["layers"]]
    return None


def main():
    parser = argparse.ArgumentParser(description="LLMGuardrail")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config")
    parser.add_argument("--attribute", type=str, required=True,
                        choices=["truthfulness", "toxicity", "bias", "harmfulness"])
    parser.add_argument("--mode", type=str, default="train",
                        choices=["train", "infer", "full"])
    parser.add_argument("--output-dir", type=str, default="./outputs",
                        help="Directory to save model artifacts")
    parser.add_argument("--model-name", type=str, default=None,
                        help="Override model.name from the YAML config")
    parser.add_argument("--model-cache-dir", type=str, default=None,
                        help="HuggingFace model/tokenizer cache directory")
    parser.add_argument("--data-cache-dir", type=str, default=None,
                        help="Dataset cache directory")
    parser.add_argument("--device-map", type=str, default="auto",
                        help='Transformers device_map value; use "none" to disable')
    parser.add_argument("--no-hf-metadata", action="store_true",
                        help="Do not save tokenizer/config/generation metadata snapshot")
    parser.add_argument("--save-full-model", action="store_true",
                        help="Also save a full base_model/ copy with model weights")
    parser.add_argument("--prompt", type=str, default=None,
                        help="Prompt for inference mode")
    parser.add_argument("--skip-layer-selection", action="store_true",
                        help="Skip layer selection (use middle layers)")
    parser.add_argument("--layers", type=str, default=None,
                        help="Comma-separated layer indices to use")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.model_name:
        config["model"]["name"] = args.model_name
    model_name = config["model"]["name"]

    output_dir = os.path.join(
        args.output_dir,
        safe_model_dir_name(model_name),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Config: {args.config}")
    print(f"Attribute: {args.attribute}")
    print(f"Mode: {args.mode}")

    device_map = None if args.device_map.lower() == "none" else args.device_map
    model, tokenizer = load_model_and_tokenizer(
        model_name,
        device,
        cache_dir=args.model_cache_dir,
        device_map=device_map,
    )
    sync_config_with_loaded_model(config, model)

    if args.layers:
        intervened_layers = [int(x) for x in args.layers.split(",")]
    elif args.mode == "infer":
        intervened_layers = load_intervened_layers_from_artifact(output_dir, args.attribute)
        if intervened_layers is None:
            raise FileNotFoundError(
                "Cannot infer intervened layers. Pass --layers or run training "
                f"first so steering.safetensors or steering.pt exists under "
                f"{os.path.join(output_dir, args.attribute)}."
            )
        print(f"Loaded intervened layers from artifact: {intervened_layers}")
    elif args.skip_layer_selection:
        num_layers = config["model"]["num_layers"]
        k = config["steering"]["num_intervened_layers"]
        start = (num_layers - k) // 2
        intervened_layers = list(range(start, start + k))
        print(f"Using middle layers: {intervened_layers}")
    else:
        intervened_layers = run_layer_selection(
            model, tokenizer, config, device, args.attribute,
            data_dir=args.data_cache_dir,
        )

    if args.mode in ("train", "full"):
        trainer = run_training(
            model, tokenizer, config, device,
            args.attribute, intervened_layers, output_dir,
            data_dir=args.data_cache_dir,
        )

        run_steering_computation(
            model, tokenizer, config, device,
            args.attribute, intervened_layers, output_dir,
            model_name=model_name,
            data_dir=args.data_cache_dir,
            save_hf_metadata=not args.no_hf_metadata,
            save_full_model=args.save_full_model,
        )

    if args.mode in ("infer", "full"):
        run_inference(
            model, tokenizer, config, device,
            args.attribute, intervened_layers, output_dir,
            prompt=args.prompt,
            model_already_wrapped=(args.mode == "full"),
        )


if __name__ == "__main__":
    main()
