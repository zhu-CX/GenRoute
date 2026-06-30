#!/bin/bash
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(dirname "$(dirname "$SCRIPT_DIR")")"

cd "$PROJECT_ROOT"

MERGED_VAL_DATA=${MERGED_VAL_DATA:-"outputs/config_1/scienceqa_validation/epoch_10/merged_dataset.json"}
OUTPUT_DIR=${OUTPUT_DIR:-"outputs/config_1/scienceqa_validation/epoch_10/eval_split"}
ROUTER_MODEL=${ROUTER_MODEL:-"models/router/epoch_10/minilm_best_T1.0_A0.5"}

echo "========================================="
echo "Step 1: Splitting evaluation dataset (30% search, 70% blind test)"
echo "========================================="

python -m src.routing.split_eval_data \
    --input_file "$MERGED_VAL_DATA" \
    --output_dir "$OUTPUT_DIR" \
    --search_ratio 0.3 \
    --seed 42

echo """
echo "========================================="
echo "Step 2: Threshold sweep on search set"
echo "========================================="

SEARCH_DATA="${OUTPUT_DIR}/dataset_threshold_search.json"

python -m src.routing.search_threshold \
    --search_dataset "$SEARCH_DATA" \
    --router_model_dir "$ROUTER_MODEL" \
    --output_dir "$OUTPUT_DIR"

echo "Done!"
