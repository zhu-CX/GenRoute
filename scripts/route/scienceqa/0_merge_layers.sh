#!/bin/bash
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(dirname "$(dirname "$SCRIPT_DIR")")"

cd "$PROJECT_ROOT"

BASE_DATA_DIR=${BASE_DATA_DIR:-"outputs/config_1/scienceqa_validation/epoch_10"}
LAYERS=${LAYERS:-"14 20 26 32"}

echo "========================================="
echo "Merging multi-layer inference results"
echo "Data Dir: $BASE_DATA_DIR"
echo "Layers: [$LAYERS]"
echo "========================================="

python -m src.routing.merge_layers \
    --base_dir "$BASE_DATA_DIR" \
    --layers $LAYERS

echo "Done!"
