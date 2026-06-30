#!/bin/bash
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(dirname "$(dirname "$SCRIPT_DIR")")"

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

cd "$PROJECT_ROOT"

BASE_DIR=${BASE_DIR:-"outputs/config_1/scienceqa_test/epoch_10"}
TRAIN_DATA="${BASE_DIR}/dataset_router_train_T1.0_A0.5.json"
VAL_DATA="${BASE_DIR}/dataset_router_val_T1.0_A0.5.json"
OUTPUT_DIR=${ROUTER_OUTPUT_DIR:-"models/router/epoch_10/minilm_best_T1.0_A0.5"}

MODEL_NAME="sentence-transformers/all-MiniLM-L6-v2"
BATCH_SIZE=${BATCH_SIZE:-32}
EPOCHS=${EPOCHS:-10}
LEARNING_RATE=${LEARNING_RATE:-2e-5}

echo "========================================="
echo "Training Dynamic Router Model"
echo "Train: $TRAIN_DATA"
echo "Val: $VAL_DATA"
echo "Output: $OUTPUT_DIR"
echo "========================================="

python -m src.routing.train_router \
    --train_data_path "$TRAIN_DATA" \
    --val_data_path "$VAL_DATA" \
    --output_dir "$OUTPUT_DIR" \
    --model_name "$MODEL_NAME" \
    --batch_size $BATCH_SIZE \
    --epochs $EPOCHS \
    --lr $LEARNING_RATE

echo "Done!"
