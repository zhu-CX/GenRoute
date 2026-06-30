#!/bin/bash
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

cd "$PROJECT_ROOT"

DATASET=${DATASET:-scienceqa}

echo "========================================="
echo "GenRoute Full Pipeline (dataset: $DATASET)"
echo "========================================="

# Step 0: Merge layer results
echo "\n[Step 0] Merging layer inference results..."
bash scripts/route/$DATASET/0_merge_layers.sh

# Step 1: Generate soft labels
echo "\n[Step 1] Generating soft labels..."
bash scripts/route/$DATASET/1_generate_soft_labels.sh

# Step 2: Train router
echo "\n[Step 2] Training router model..."
bash scripts/route/$DATASET/2_train_router.sh

# Step 3: Search threshold
echo "\n[Step 3] Searching optimal threshold..."
bash scripts/route/$DATASET/3_search_threshold.sh

# Step 4: Final test
echo "\n[Step 4] Running final blind test..."
echo "Please review threshold sweep results and set GOLDEN_THRESHOLD."
echo "Then run: bash scripts/route/$DATASET/4_final_test.sh"

echo "\n========================================="
echo "Pipeline complete!"
echo "========================================="
