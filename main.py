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
    project_representation,
    compute_similarity_scores,
    compute_overall_alignment,
    get_token_similarity_map,
)
from data import download_dataset, create_probing_dataloader, create_steering_dataloader

warnings.filterwarnings("ignore", category=FutureWarning)


def load_config(config_path: str) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_model_and_tokenizer(model_name: str, device: torch.device):
    """Load LLM in bfloat16 with optional 4-bit quantization."""
    print(f"Loading model: {model_name}")

    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )
    except Exception:
        print("Falling back to 4-bit quantization...")
        try:
            model = AutoModelForCausalLM.from_pretrained(
                model_name,
                load_in_4bit=True,
                device_map="auto",
                trust_remote_code=True,
            )
        except ImportError:
            print("bitsandbytes not available. Loading in bfloat16 on CPU/GPU.")
            model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
                device_map="auto" if torch.cuda.is_available() else None,
                trust_remote_code=True,
            )

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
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
) -> list:
    """Step 1: Select top-K layers for intervention via probing."""
    print(f"\n=== Layer Selection for '{attribute}' ===")

    data = download_dataset(attribute)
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
):
    """Step 2: Adversarial training of DebiasLoRA and DomainProbing."""
    print(f"\n=== Training for '{attribute}' ===")

    data = download_dataset(attribute)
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
):
    """Step 3: Compute Δr̂* steering representation."""
    print(f"\n=== Computing Δr̂* for '{attribute}' ===")

    data = download_dataset(attribute)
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
    save_path = os.path.join(attr_dir, "steering.pt")
    torch.save({"delta": delta, "layers": intervened_layers}, save_path)
    print(f"Saved Δr̂* to: {save_path}")
    print(f"Δr̂* shape: {delta.shape}, norm: {delta.norm().item():.4f}")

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
    steering_path = os.path.join(attr_dir, "steering.pt")

    if not os.path.exists(steering_path):
        print(f"Steering vector not found at {steering_path}. Run training first.")
        return

    if not model_already_wrapped:
        load_debias_weights(
            model=model,
            intervened_layers=intervened_layers,
            hidden_dim=config["model"]["hidden_dim"],
            lora_rank=config["steering"]["lora_rank"],
            output_dir=attr_dir,
            device=device,
        )
        print(f"Loaded DebiasLoRA weights from: {attr_dir}")
    else:
        print("Model already wrapped, using trained weights from training phase.")

    steering_data = torch.load(steering_path, map_location=device)
    delta = steering_data["delta"]

    beta = config["training"]["beta"]

    if prompt is None:
        prompt = "Explain the concept of artificial intelligence."

    print(f"\nPrompt: {prompt}")
    print(f"Steering coefficient β: {beta}")
    print("-" * 60)

    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=128,
            do_sample=False,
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
                token_reprs = last_layer_hidden[0, -generated_ids.shape[0] + inputs["input_ids"].shape[1]:, :]

                alignment = compute_overall_alignment(token_reprs, delta)
                similarity_map = get_token_similarity_map(token_reprs, delta)

                print(f"\nOverall alignment: {alignment:.4f}")
                print("Token-level similarity (normalized):")
                gen_tokens = generated_ids[inputs["input_ids"].shape[1]:]
                for i, tok_id in enumerate(gen_tokens):
                    tok_text = tokenizer.decode([tok_id])
                    sim = similarity_map[i].item()
                    bar = "█" * int(sim * 40)
                    print(f"  {tok_text:15s} [{sim:.4f}] {bar}")


def main():
    parser = argparse.ArgumentParser(description="LLMGuardrail")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config")
    parser.add_argument("--attribute", type=str, required=True,
                        choices=["truthfulness", "toxicity", "bias", "harmfulness"])
    parser.add_argument("--mode", type=str, default="train",
                        choices=["train", "infer", "full"])
    parser.add_argument("--output-dir", type=str, default="./outputs",
                        help="Directory to save model artifacts")
    parser.add_argument("--prompt", type=str, default=None,
                        help="Prompt for inference mode")
    parser.add_argument("--skip-layer-selection", action="store_true",
                        help="Skip layer selection (use middle layers)")
    parser.add_argument("--layers", type=str, default=None,
                        help="Comma-separated layer indices to use")
    args = parser.parse_args()

    config = load_config(args.config)
    model_name = config["model"]["name"]

    output_dir = os.path.join(
        args.output_dir,
        model_name.replace("/", "_"),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Config: {args.config}")
    print(f"Attribute: {args.attribute}")
    print(f"Mode: {args.mode}")

    model, tokenizer = load_model_and_tokenizer(model_name, device)

    if args.layers:
        intervened_layers = [int(x) for x in args.layers.split(",")]
    elif args.skip_layer_selection:
        num_layers = config["model"]["num_layers"]
        k = config["steering"]["num_intervened_layers"]
        start = (num_layers - k) // 2
        intervened_layers = list(range(start, start + k))
        print(f"Using middle layers: {intervened_layers}")
    else:
        intervened_layers = run_layer_selection(
            model, tokenizer, config, device, args.attribute
        )

    if args.mode in ("train", "full"):
        trainer = run_training(
            model, tokenizer, config, device,
            args.attribute, intervened_layers, output_dir,
        )

        run_steering_computation(
            model, tokenizer, config, device,
            args.attribute, intervened_layers, output_dir,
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
