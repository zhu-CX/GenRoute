#!/bin/bash
# Step 5: 最终评测

source ~/anaconda3/etc/profile.d/conda.sh
conda activate zcx
export CUDA_VISIBLE_DEVICES=0

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
WORK_DIR="$(dirname "$(dirname "$SCRIPT_DIR"))"
cd "$WORK_DIR" || exit 1

OUTPUT_DIR="outputs/config_1/test/epoch_10/router_data"
TEST_FILE="${OUTPUT_DIR}/dataset_router_test.json"
MODEL_DIR="${OUTPUT_DIR}/router_model"
THRESHOLD=0.43

echo "==========================================================="
echo "Step 5: 最终评测"
echo "==========================================================="

echo "使用阈值: $THRESHOLD"

python src/Route/code/final_test.py --test_dataset "$TEST_FILE" --router_model_dir "$MODEL_DIR" --threshold $THRESHOLD --output_dir "$OUTPUT_DIR/final_results"

echo "Done!"
