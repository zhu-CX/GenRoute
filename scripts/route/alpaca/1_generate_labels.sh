#!/bin/bash
# Step 1: 生成硬标签（Alpaca 数据集）
# 规则: 及格线6分 + 提升阈值2分

source ~/anaconda3/etc/profile.d/conda.sh
conda activate zcx

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
WORK_DIR="$(dirname "$(dirname "$SCRIPT_DIR"))"
cd "$WORK_DIR" || exit 1

INPUT_JSON="outputs/config_1/test/epoch_10/merged_outputs.json"
OUTPUT_JSON="outputs/config_1/test/epoch_10/router_data/router_train_labels.json"
LAYERS="14 20 26 32"

echo "==========================================================="
echo "Step 1: 生成硬标签"
echo "==========================================================="

python src/Route/code/generate_labels.py \
    --input_file "$INPUT_JSON" \
    --output_file "$OUTPUT_JSON" \
    --eval_layers $LAYERS

echo "Done!"
