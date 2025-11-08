#!/bin/bash

# Script to train Tele-LLMs models
# Usage: ./train.sh [pretrain|sft|lora] [model_name] [other_args...]

set -e  # Exit on error

# Default values
CONFIG_FILE="sft/config.yml"
MODE="${1:-pretrain}"  # Default to pretrain mode
MODEL_NAME="${2:-}"

# Check if mode is valid
if [[ "$MODE" != "pretrain" && "$MODE" != "sft" && "$MODE" != "lora" ]]; then
    echo "Error: Mode must be 'pretrain', 'sft', or 'lora'"
    echo "Usage: $0 [pretrain|sft|lora] [model_name] [other_args...]"
    echo ""
    echo "Examples:"
    echo "  ./train.sh pretrain meta-llama/Llama-3.2-1B --tele-data-subset wiki"
    echo "  ./train.sh sft meta-llama/Llama-3.2-1B"
    echo "  ./train.sh lora meta-llama/Llama-3.2-1B"
    exit 1
fi

# Change to script directory
cd "$(dirname "$0")"

# Build command based on mode
if [[ "$MODE" == "pretrain" ]]; then
    CMD="python sft/continual_pretrain.py --config $CONFIG_FILE"
elif [[ "$MODE" == "sft" ]]; then
    CMD="python sft/sft_train.py --config $CONFIG_FILE"
elif [[ "$MODE" == "lora" ]]; then
    CMD="python sft/lora_train.py --config $CONFIG_FILE"
fi

# Add model name if provided
if [[ -n "$MODEL_NAME" ]]; then
    CMD="$CMD --model-name $MODEL_NAME"
fi

# Add remaining arguments
shift 2 2>/dev/null || shift 1  # Remove mode and model_name, or just mode
CMD="$CMD $@"

echo "========================================="
echo "Starting training..."
echo "Mode: $MODE"
if [[ -n "$MODEL_NAME" ]]; then
    echo "Model: $MODEL_NAME"
fi
echo "Command: $CMD"
echo "========================================="
echo

# Run the command
exec $CMD





