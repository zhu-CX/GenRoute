#!/bin/bash
# Step 3: 训练 Router

source ~/anaconda3/etc/profile.d/conda.sh
conda activate zcx
export CUDA_VISIBLE_DEVICES=0

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
WORK_DIR="$(dirname "$(dirname "$SCRIPT_DIR"))"
cd "$WORK_DIR" || exit 1

OUTPUT_DIR="outputs/config_1/test/epoch_10/router_data"
TRAIN_FILE="${OUTPUT_DIR}/dataset_router_train.json"
VAL_FILE="${OUTPUT_DIR}/dataset_router_train_val.json"
MODEL_DIR="${OUTPUT_DIR}/router_model"

echo "==========================================================="
echo "Step 3: 训练 Router"
echo "==========================================================="

python src/Route/code/train_router.py --train_data_path "$TRAIN_FILE" --val_data_path "$VAL_FILE" --output_dir "$MODEL_DIR" --model_name "sentence-transformers/all-MiniLM-L6-v2" --batch_size 32 --epochs 10 --lr 2e-5

echo "Done!"
