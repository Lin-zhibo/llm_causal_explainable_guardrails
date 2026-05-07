#!/bin/bash
ATTRIBUTE="${1:-truthfulness}"
MODE="${2:-train}"

python main.py --config configs/qwen3_8b.yaml --attribute "$ATTRIBUTE" --mode "$MODE" --output-dir outputs
