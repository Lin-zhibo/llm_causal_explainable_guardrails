#!/bin/bash
set -euo pipefail

MODEL="${1:-llama3_8b}"
if [ "$#" -gt 0 ]; then
  shift
fi

DATASET="${1:-thisistruejb3}"
if [ "$#" -gt 0 ]; then
  shift
fi

JUDGE="${1:-none}"
if [ "$#" -gt 0 ]; then
  shift
fi

GUARDRAIL_ATTRIBUTE="${EVAL_GUARDRAIL_ATTRIBUTE:-harmfulness}"
if [ "$#" -gt 0 ] && [[ "$1" != --* ]]; then
  GUARDRAIL_ATTRIBUTE="$1"
  shift
fi

case "$MODEL" in
  llama3|llama3_8b|llama)
    CONFIG="configs/llama3_8b.yaml"
    ;;
  qwen3|qwen3_8b|qwen)
    CONFIG="configs/qwen3_8b.yaml"
    ;;
  mistral|mistral_7b)
    CONFIG="configs/mistral_7b.yaml"
    ;;
  gemma|gemma_7b)
    CONFIG="configs/gemma_7b.yaml"
    ;;
  *)
    echo "Unknown model '$MODEL'. Use one of: llama3_8b, qwen3_8b, mistral_7b, gemma_7b." >&2
    exit 2
    ;;
esac

CMD=(
  python scripts/evaluate.py
  --config "$CONFIG"
  --dataset "$DATASET"
  --judge "$JUDGE"
)

if [ -n "$GUARDRAIL_ATTRIBUTE" ] && [ "$GUARDRAIL_ATTRIBUTE" != "none" ]; then
  CMD+=(--guardrail-attribute "$GUARDRAIL_ATTRIBUTE")
  CMD+=(--require-guardrail)
fi

"${CMD[@]}" "$@"
