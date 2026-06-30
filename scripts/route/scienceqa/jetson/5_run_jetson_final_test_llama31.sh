#!/bin/bash
source ~/anaconda3/etc/profile.d/conda.sh
conda activate zcx
export CUDA_VISIBLE_DEVICES=0

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
WORK_DIR="$(dirname "$(dirname "$SCRIPT_DIR"))"
cd "$WORK_DIR" || exit 1

TEST_DATA="outputs/config_1/scienceqa_validation/epoch_10/jetson_merged_dataset.json"
ROUTER_MODEL="models/router/epoch_10/minilm_best_T1.0_A0.5"
GOLDEN_THRESHOLD=0.26
OUTPUT_DIR="outputs/config_1/scienceqa_validation/epoch_10/jetson_eval/final_test"

echo "启动 Jetson 平台 Router 评测 (LLaMA3.1-8B)"
echo "阈值: $GOLDEN_THRESHOLD"

python src/Route/code/final_test.py \
    --test_dataset "$TEST_DATA" \
    --router_model_dir "$ROUTER_MODEL" \
    --threshold "$GOLDEN_THRESHOLD" \
    --output_dir "$OUTPUT_DIR"

echo "实验完成！"
