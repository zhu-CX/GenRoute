#!/bin/bash
# Step 6: 批量评测所有阈值

source ~/anaconda3/etc/profile.d/conda.sh
conda activate zcx
export CUDA_VISIBLE_DEVICES=0

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
WORK_DIR="$(dirname "$(dirname "$SCRIPT_DIR"))"
cd "$WORK_DIR" || exit 1

OUTPUT_DIR="outputs/config_1/test/epoch_10/router_data"
TEST_FILE="${OUTPUT_DIR}/dataset_router_test.json"
MODEL_DIR="${OUTPUT_DIR}/router_model"
RESULT_DIR="${OUTPUT_DIR}/final_results"

echo "==========================================================="
echo "Step 6: 批量评测所有阈值 (0.00-1.00)"
echo "==========================================================="

python src/Route/code/batch_final_test.py --test_dataset "$TEST_FILE" --router_model_dir "$MODEL_DIR" --output_dir "$RESULT_DIR" --step 0.01

echo "Done!"
