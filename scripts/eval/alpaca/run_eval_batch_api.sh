#!/bin/bash
# ==========================================
# LLM 裁判运行脚本（DashScope Batch API 版）
# 使用 qwen-flash 模型，Batch API 价格为实时调用的 50%
# 注意: Batch API 需要确认阿里云是否支持
# ==========================================

# --- 0. 激活虚拟环境 ---
source ~/anaconda3/etc/profile.d/conda.sh
conda activate zcx

# --- 1. API 配置 ---
export DASHSCOPE_API_KEY=${DASHSCOPE_API_KEY:-""}

# --- 2. 文件路径配置 ---
INPUT_DIR=${INPUT_DIR:-"outputs/config_1/test/epoch_10"}
DATASET_PATH=${DATASET_PATH:-"data/raw/alpaca/test.json"}
MERGED_FILE=${MERGED_FILE:-"outputs/config_1/test/epoch_10/merged_outputs.json"}
CONFIG_FILE="configs/templates/judge_prompt_api.yaml"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

# --- 3. 评测参数 ---
EVAL_LAYERS="14 20 26 32"
MODEL="qwen-flash"

# ==========================================

echo "🚀 合并多层推理结果..."
python "$SCRIPT_DIR/merge_layer_outputs.py" \
    --input_dir "$INPUT_DIR" \
    --dataset_path "$DATASET_PATH" \
    --output_file "$MERGED_FILE" \
    --layers "14,20,26,32"

echo ""
echo "🚀 启动 Batch API 评测 (qwen-flash) ..."

python "$SCRIPT_DIR/eval_batch_api.py" \
    --input_file "$MERGED_FILE" \
    --config_path "$CONFIG_FILE" \
    --eval_layers $EVAL_LAYERS \
    --model "$MODEL" \
    --check_interval 30

echo ""
echo "✅ Batch API 评测完成!"
