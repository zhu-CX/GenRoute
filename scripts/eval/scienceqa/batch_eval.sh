#!/bin/bash
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(dirname "$(dirname "$SCRIPT_DIR")")"

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

cd "$PROJECT_ROOT"

BASE_MODEL=${BASE_MODEL:?"Error: BASE_MODEL must be set"}
LORA_WEIGHTS=${LORA_WEIGHTS:-"")
TEST_DATASET=${TEST_DATASET:?"Error: TEST_DATASET must be set"}
SAVE_DIR=${SAVE_DIR:?"Error: SAVE_DIR must be set"}
EXIT_LAYER=${EXIT_LAYER:-""]

echo "========================================="
echo "Batch Inference"
echo "Base Model: $BASE_MODEL"
echo "LoRA: $LORA_WEIGHTS"
echo "Exit Layer: ${EXIT_LAYER:-Full}"
echo "========================================="

LAYER_ARG=""
if [ -n "$EXIT_LAYER" ]; then
    LAYER_ARG="--exit_layer $EXIT_LAYER"
fi

python -m src.inference.batch_inference \
    --test_dataset "$TEST_DATASET" \
    --base_model "$BASE_MODEL" \
    --lora_weights "$LORA_WEIGHTS" \
    --save_dir "$SAVE_DIR" \
    --batch_size ${BATCH_SIZE:-1} \
    $LAYER_ARG

echo "Done!"
