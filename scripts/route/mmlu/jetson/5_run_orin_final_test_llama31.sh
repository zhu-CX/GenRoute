#!/bin/bash
source ~/anaconda3/etc/profile.d/conda.sh
conda activate zcx
export CUDA_VISIBLE_DEVICES=0

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
WORK_DIR="$(dirname "$(dirname "$SCRIPT_DIR"))"
cd "$WORK_DIR" || exit 1

TEST_DATA="outputs/config_1/test2router_test/epoch_10/orin_merged_dataset.json"
ORIGINAL_DATA="data/json/router_test_mmlu/router_test_dataset.json"
ROUTER_MODEL="models/router/config_1/epoch_10"
GOLDEN_THRESHOLD=0.255
OUTPUT_DIR="outputs/config_1/test2router_test/epoch_10/jetson_eval/final_test"

echo "启动 Orin 平台 Router 评测 (LLaMA3.1-8B)"
echo "阈值: $GOLDEN_THRESHOLD"

python src/Route/code/final_test.py \
    --test_dataset "$TEST_DATA" \
    --original_data "$ORIGINAL_DATA" \
    --router_model_dir "$ROUTER_MODEL" \
    --threshold "$GOLDEN_THRESHOLD" \
    --output_dir "$OUTPUT_DIR"

echo "实验完成！"
