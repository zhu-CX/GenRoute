#!/bin/bash
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(dirname "$(dirname "$SCRIPT_DIR")")"

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

cd "$PROJECT_ROOT"

TEST_DATA=${TEST_DATA:-"outputs/config_1/scienceqa_validation/epoch_10/eval_split/dataset_final_test.json"}
ROUTER_MODEL=${ROUTER_MODEL:-"models/router/epoch_10/minilm_best_T1.0_A0.5"}
GOLDEN_THRESHOLD=${GOLDEN_THRESHOLD:-0.26}
OUTPUT_DIR=${OUTPUT_DIR:-"outputs/final_blind_test"}

echo "========================================="
echo "Final Blind Test"
echo "Test Data: $TEST_DATA"
echo "Threshold: $GOLDEN_THRESHOLD"
echo "========================================="

python -m src.routing.final_test \
    --test_dataset "$TEST_DATA" \
    --router_model_dir "$ROUTER_MODEL" \
    --threshold "$GOLDEN_THRESHOLD" \
    --output_dir "$OUTPUT_DIR"

echo "Done! Results in $OUTPUT_DIR"
