#!/bin/bash
# ==========================================
# LLM 裁判运行脚本（API 版 · 并发）
# 使用 qwen-flash 模型，价格低于 qwen-plus
# ==========================================

# --- 0. 激活虚拟环境 ---
source ~/anaconda3/etc/profile.d/conda.sh
conda activate zcx

# --- 1. API 配置 ---
export LLM_API_KEY=${LLM_API_KEY:-""}
export LLM_BASE_URL="https://dashscope.aliyuncs.com/compatible-mode/v1"

# --- 2. 文件路径配置 ---
INPUT_DIR=${INPUT_DIR:-"outputs/config_1/test/epoch_10"}
DATASET_PATH=${DATASET_PATH:-"data/raw/alpaca/test.json"}
MERGED_FILE=${MERGED_FILE:-"outputs/config_1/test/epoch_10/merged_outputs.json"}
CONFIG_FILE="configs/templates/judge_prompt_api.yaml"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

# --- 3. 评测参数 ---
EVAL_LAYERS="14 20 26 32"
MAX_CONCURRENCY=10

# ==========================================

echo "🚀 合并多层推理结果..."
python "$SCRIPT_DIR/merge_layer_outputs.py" \
    --input_dir "$INPUT_DIR" \
    --dataset_path "$DATASET_PATH" \
    --output_file "$MERGED_FILE" \
    --layers "14,20,26,32"

echo ""
echo "🚀 启动并发裁判程序 (qwen-flash) ..."

python "$SCRIPT_DIR/eval_llm_judge_api.py" \
    --input_file "$MERGED_FILE" \
    --config_path "$CONFIG_FILE" \
    --eval_layers $EVAL_LAYERS \
    --max_concurrency $MAX_CONCURRENCY \
    --save_interval 50

echo ""
echo "✅ 任务结束"
