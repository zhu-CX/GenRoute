#!/bin/bash
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(dirname "$(dirname "$SCRIPT_DIR")")"

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

cd "$PROJECT_ROOT"

TEST_DATA=${TEST_DATA:?"Error: TEST_DATA must be set"}
ROUTER_MODEL=${ROUTER_MODEL:?"Error: ROUTER_MODEL must be set"}
GOLDEN_THRESHOLD=${GOLDEN_THRESHOLD:?"Error: GOLDEN_THRESHOLD must be set"}
OUTPUT_DIR=${OUTPUT_DIR:?"Error: OUTPUT_DIR must be set"}

echo "========================================="
echo "System Benchmark Evaluation"
echo "Test Data: $TEST_DATA"
echo "Threshold: $GOLDEN_THRESHOLD"
echo "========================================="

python -m src.routing.final_test \
    --test_dataset "$TEST_DATA" \
    --router_model_dir "$ROUTER_MODEL" \
    --threshold "$GOLDEN_THRESHOLD" \
    --output_dir "$OUTPUT_DIR"

echo "Done!"
