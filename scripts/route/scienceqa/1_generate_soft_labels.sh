#!/bin/bash
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(dirname "$(dirname "$SCRIPT_DIR")")"

cd "$PROJECT_ROOT"

BASE_DATA_DIR=${BASE_DATA_DIR:-"outputs/config_1/scienceqa_test/epoch_10"}
INPUT_JSON="${BASE_DATA_DIR}/merged_dataset.json"

LAYERS=${LAYERS:-"14 20 26 32"}
ALPHA=${ALPHA:-0.5}
TEMPERATURE=${TEMPERATURE:-1.0}

OUTPUT_JSON="${BASE_DATA_DIR}/dataset_soft_labels_T${TEMPERATURE}_A${ALPHA}.json"

echo "========================================="
echo "Generating SW-Ranking Soft Labels"
echo "Input: $INPUT_JSON"
echo "Output: $OUTPUT_JSON"
echo "Layers: [$LAYERS], T=$TEMPERATURE, alpha=$ALPHA"
echo "========================================="

python -m src.routing.generate_soft_labels \
    --input_file "$INPUT_JSON" \
    --output_file "$OUTPUT_JSON" \
    --layers $LAYERS \
    --alpha $ALPHA \
    --temperature $TEMPERATURE

echo "Done!"
