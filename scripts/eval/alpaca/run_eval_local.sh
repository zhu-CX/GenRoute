#!/bin/bash
# ==========================================
# LLM 裁判运行脚本（本地 vLLM 版）
# 本地模型，无 API 费用
# ==========================================

# --- 0. 激活虚拟环境 ---
source ~/anaconda3/etc/profile.d/conda.sh
conda activate zcx

# --- 1. API 配置 ---
export LLM_API_KEY="EMPTY"
export LLM_BASE_URL="http://localhost:8000/v1"

# --- 2. 文件路径配置 ---
INPUT_DIR=${INPUT_DIR:-"outputs/config_1/test/epoch_10"}
DATASET_PATH=${DATASET_PATH:-"data/raw/alpaca/test.json"}
MERGED_FILE=${MERGED_FILE:-"outputs/config_1/test/epoch_10/merged_outputs.json"}
CONFIG_FILE="configs/templates/judge_prompt_api.yaml"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

# --- 3. 评测参数 ---
EVAL_LAYERS="14 20 26 32"

# ==========================================

echo "🚀 合并多层推理结果..."
python "$SCRIPT_DIR/merge_layer_outputs.py" \
    --input_dir "$INPUT_DIR" \
    --dataset_path "$DATASET_PATH" \
    --output_file "$MERGED_FILE" \
    --layers "14,20,26,32"

echo ""
echo "🚀 启动本地 LLM 裁判程序..."
echo "API URL: $LLM_BASE_URL"

# 检查本地服务
curl -s http://localhost:8000/v1/models > /dev/null 2>&1
if [ $? -ne 0 ]; then
    echo "⚠️ 警告: 无法连接到 localhost:8000。请确认 vLLM 服务已启动！"
    echo "启动命令: python -m vllm.entrypoints.openai.api_server --model /path/to/model ..."
    exit 1
fi

python "$SCRIPT_DIR/eval_llm_judge.py" \
    --input_file "$MERGED_FILE" \
    --config_path "$CONFIG_FILE" \
    --eval_layers $EVAL_LAYERS \
    --save_interval 50

echo ""
echo "✅ 裁判任务结束！"
