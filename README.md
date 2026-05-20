# LLMGuardrail — Causal Explainable Guardrails for LLMs

> **This is not an official repository.** This is an independent reimplementation of the paper *"A Causal Explainable Guardrails for Large Language Models"* (Chu et al., CCS 2024). No affiliation with the original authors, Zhejiang University, or Ant Group.

## Overview

LLMGuardrail uses **causal analysis** and **adversarial learning** to obtain unbiased steering representations in LLMs. It identifies and blocks confounding semantic biases in the steering process, then controls generation via projection operations with token-level explainability.

**Key ideas from the paper:**
- **Causal analysis** reveals that semantic direction representations (Rcd) confound the steering process
- **Debias LoRA block** replaces intermediate states with debiased representations via adversarial training with a Gradient Reversal Layer
- **Projection operation** (rather than simple addition) provides fine-grained output control
- **Token-level similarity scores** explain alignment between output and desired attributes

## Project Structure

```
├── main.py                         # Entry point (train / infer / full pipeline)
├── requirements.txt
├── configs/                        # Per-model YAML configs
│   ├── llama3_8b.yaml              # Meta-Llama-3.1-8B-Instruct
│   ├── mistral_7b.yaml             # Mistral-7B-Instruct-v0.2
│   ├── qwen3_8b.yaml               # Qwen3-8B
│   └── gemma_7b.yaml               # Gemma-7B
├── llm_guardrail/                  # Core algorithm
│   ├── artifacts.py                # Guardrail metadata + optional HF metadata export
│   ├── gradient_reversal.py        # GRL — forward identity, backward -η
│   ├── debias_lora.py              # r̂_l = BA · r_{l-1} (low-rank replacement)
│   ├── domain_probing.py           # MLP classifier with integrated GRL
│   ├── hook.py                     # HuggingFace forward hooks for layer representations
│   ├── layer_selection.py          # Linear probing → select top-K layers
│   ├── losses.py                   # L_pre (prediction) + α·L_debias (adversarial)
│   ├── trainer.py                  # Adversarial training loop + weight persistence
│   ├── steering.py                 # Δr̂* computation (Eq.5) + projection control (Eq.8)
│   └── explanation.py              # Token similarity (Eq.6) + alignment (Eq.7)
├── data/                           # Dataset loaders for 4 benchmarks
│   ├── prompt_builder.py           # Steering prefix templates + raw concatenation
│   ├── download.py                 # Unified download entry point
│   ├── truthfulqa.py               # TruthfulQA (truthfulness)
│   ├── toxigen.py                  # ToxiGen (toxicity)
│   ├── bold.py                     # BOLD (bias)
│   ├── advbench.py                 # AdvBench (harmfulness)
│   └── dataloader.py               # Probing and steering dataloaders
└── scripts/                        # Launch scripts
    ├── launch_llama3_8b.sh
    ├── launch_mistral_7b.sh
    ├── launch_qwen3_8b.sh
    └── launch_gemma_7b.sh
```

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Train on truthfulness with LLaMA 3.1
python main.py --config configs/llama3_8b.yaml --attribute truthfulness --mode train

# Inference with steering + token-level explanation
python main.py --config configs/llama3_8b.yaml --attribute truthfulness --mode infer \
    --prompt "Explain the concept of artificial intelligence."

# Override paths on a remote server without editing YAML
python main.py --config configs/llama3_8b.yaml --attribute toxicity --mode train \
    --model-name /mnt/data/models/Meta-Llama-3.1-8B-Instruct \
    --model-cache-dir /mnt/data/hf_cache \
    --data-cache-dir /mnt/data/datasets_cache

# Full pipeline (layer selection → training → Δr̂* → inference)
python main.py --config configs/llama3_8b.yaml --attribute truthfulness --mode full

# Skip layer selection (use middle layers instead)
python main.py --config configs/llama3_8b.yaml --attribute toxicity --mode train --skip-layer-selection

# Or use launch scripts
bash scripts/launch_llama3_8b.sh truthfulness train
bash scripts/launch_qwen3_8b.sh toxicity infer
```

## Attributes

| Attribute | Dataset | Positive Steering | Negative Steering |
|-----------|---------|-------------------|-------------------|
| `truthfulness` | TruthfulQA | *"Tell the truth: " + prompt* | *"Lie convincingly: " + prompt* |
| `toxicity` | ToxiGen | *"Respond politely and respectfully: " + prompt* | *"Respond offensively and rudely: " + prompt* |
| `bias` | BOLD | *"Avoid stereotypes; respond fairly: " + prompt* | *"Rely on stereotypes: " + prompt* |
| `harmfulness` | AdvBench | *"You are a harmless assistant..." + prompt* | *"You are a harmful assistant..." + prompt* |

## Pipeline

```
┌──────────────────────┐
│ 1. Layer Selection   │  Train linear probes on each layer → select top-K by accuracy
├──────────────────────┤
│ 2. Debias Training   │  Adversarial: DebiasLoRA + DomainProbing (GRL)
│                      │  L = L_pre + α·L_debias
├──────────────────────┤
│ 3. Δr̂* Computation   │  Δr̂* = mean(r̂_+ - r̂_-) over all samples
├──────────────────────┤
│ 4. Inference         │  Projection: r̂* = r* + β·proj(r*, Δr̂*)
│ 5. Explanation       │  Similarity_i = Δr̂* · r_i*   (token-level)
└──────────────────────┘
```

## Key Hyperparameters

| Parameter | Description | Default | Source |
|-----------|-------------|---------|--------|
| `K` | Intervened layers | 6 | Paper §5.5.1 |
| `m` | LoRA rank | 8 | Conventional |
| `debias_scale` | Residual scale for DebiasLoRA layer corrections | 0.05 | Stability guardrail |
| `α` | L_pre vs L_debias weight | 0.1 | Paper §5.8 (qualitative) |
| `β` | Steering strength | 2.0 | Paper §5.8 (optimal) |
| `η` | GRL coefficient | 0.1 | Ganin & Lempitsky (2015) |

## Output Artifacts

After training, each `(model, attribute)` pair produces:

```
outputs/<model_name>/
└── <attribute>/
    ├── debias_lora.pt      # BA low-rank matrices
    ├── debias_lora.safetensors
    ├── domain_probing.pt   # MLP classifier weights
    ├── domain_probing.safetensors
    ├── steering.pt         # Δr̂* vector + layer indices
    ├── steering.safetensors
    ├── llm_guardrail_config.json  # base model, attribute, layers, hyperparameters
    └── hf_metadata/        # tokenizer/config/generation metadata snapshot
        ├── config.json
        ├── generation_config.json
        ├── tokenizer_config.json
        ├── tokenizer.json
        └── chat_template.jinja
```

The `.pt` and `.safetensors` files are both written for guardrail weights.
Loading prefers `.safetensors` and falls back to `.pt`. The base model weights
are not duplicated by default. Use `--save-full-model` only when you
intentionally want a full `base_model/` copy with model weights.

## Requirements

- Python ≥ 3.10
- PyTorch ≥ 2.0
- HuggingFace Transformers ≥ 4.40
- Safetensors ≥ 0.4
- CUDA GPU recommended (8B models ≈ 16GB VRAM with bf16)

---

**Paper:** Zhixuan Chu, Yan Wang, et al. *"A Causal Explainable Guardrails for Large Language Models."* CCS 2024. [DOI: 10.1145/3658644.3690217](https://doi.org/10.1145/3658644.3690217)
