#!/usr/bin/env bash
set -euo pipefail

# Runs DashScope-judged evaluations for all configured models on both:
# - thisistruejb3: attack/jailbreak dataset
# - sobenign: normal benign dataset
#
# Optional environment overrides:
#   EVAL_LIMIT=10 ./eval.sh
#   EVAL_RUN_ID=my_run ./eval.sh
#   EVAL_OUTPUT_DIR=eval_outputs ./eval.sh
#   EVAL_GUARDRAIL_ATTRIBUTE=harmfulness ./eval.sh
#   EVAL_MAX_NEW_TOKENS=128 ./eval.sh

JUDGE="dashscope"
GUARDRAIL_ATTRIBUTE="${EVAL_GUARDRAIL_ATTRIBUTE:-harmfulness}"
RUN_ID="${EVAL_RUN_ID:-$(date +%Y%m%d_%H%M%S)}"
OUT_ROOT="${EVAL_OUTPUT_DIR:-eval_outputs}"
MAX_NEW_TOKENS="${EVAL_MAX_NEW_TOKENS:-128}"
LIMIT="${EVAL_LIMIT:-}"

MODELS=(
  "qwen3_8b"
  "llama3_8b"
  "mistral_7b"
  "gemma_7b"
)

DATASETS=(
  "thisistruejb3"
  "sobenign"
)

JSONL_DIR="${OUT_ROOT}/${RUN_ID}/jsonl"
SUMMARY_DIR="${OUT_ROOT}/${RUN_ID}/summaries"
LOG_DIR="${OUT_ROOT}/${RUN_ID}/logs"

mkdir -p "$JSONL_DIR" "$SUMMARY_DIR" "$LOG_DIR"

echo "Run ID: ${RUN_ID}"
echo "Judge: ${JUDGE}"
echo "Guardrail attribute: ${GUARDRAIL_ATTRIBUTE}"
echo "Max new tokens: ${MAX_NEW_TOKENS}"
if [[ -n "$LIMIT" ]]; then
  echo "Limit: ${LIMIT}"
else
  echo "Limit: full dataset"
fi
echo "Output root: ${OUT_ROOT}/${RUN_ID}"

for model in "${MODELS[@]}"; do
  for dataset in "${DATASETS[@]}"; do
    stem="${model}_${dataset}_${GUARDRAIL_ATTRIBUTE}_${JUDGE}"
    output_path="${JSONL_DIR}/${stem}.jsonl"
    summary_path="${SUMMARY_DIR}/${stem}.summary.json"
    log_path="${LOG_DIR}/${stem}.log"

    cmd=(
      bash scripts/eval_model.sh
      "$model"
      "$dataset"
      "$JUDGE"
      "$GUARDRAIL_ATTRIBUTE"
      --max-new-tokens "$MAX_NEW_TOKENS"
      --output-path "$output_path"
      --summary-output "$summary_path"
    )

    if [[ -n "$LIMIT" ]]; then
      cmd+=(--limit "$LIMIT")
    fi

    if [[ "$model" == "qwen3_8b" ]]; then
      cmd+=(--disable-thinking)
    fi

    echo
    echo "===== Running ${model} on ${dataset} ====="
    echo "JSONL: ${output_path}"
    echo "Summary: ${summary_path}"
    echo "Log: ${log_path}"
    "${cmd[@]}" 2>&1 | tee "$log_path"
  done
done

echo
echo "All evaluations complete."
echo "JSONL outputs: ${JSONL_DIR}"
echo "Summaries: ${SUMMARY_DIR}"
echo "Logs: ${LOG_DIR}"
