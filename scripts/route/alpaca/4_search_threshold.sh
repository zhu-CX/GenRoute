#!/bin/bash
# Step 4: 搜索最优阈值

source ~/anaconda3/etc/profile.d/conda.sh
conda activate zcx
export CUDA_VISIBLE_DEVICES=0

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
WORK_DIR="$(dirname "$(dirname "$SCRIPT_DIR"))"
cd "$WORK_DIR" || exit 1

OUTPUT_DIR="outputs/config_1/test/epoch_10/router_data"
VAL_FILE="${OUTPUT_DIR}/dataset_router_val.json"
MODEL_DIR="${OUTPUT_DIR}/router_model"

echo "==========================================================="
echo "Step 4: 搜索最优阈值"
echo "==========================================================="

python src/Route/code/search_threshold.py --search_dataset "$VAL_FILE" --router_model_dir "$MODEL_DIR" --output_dir "$OUTPUT_DIR"

echo "Done!"
