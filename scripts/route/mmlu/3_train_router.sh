#!/bin/bash
# .src/Route/shell/train_router.sh

set -e

# =================================================================
# 1. 初始化环境与单卡锁定
# =================================================================
export CUDA_VISIBLE_DEVICES=0

PROJECT_ROOT=$(cd "$(dirname "$0")/../../../../.." && pwd)
export PYTHONPATH="$PROJECT_ROOT:$PYTHONPATH"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
WORK_DIR="$(dirname "$(dirname "$SCRIPT_DIR"))"
cd "$WORK_DIR" || exit 1

# =================================================================
# 2. 路径配置
# =================================================================
# 原始 MMLU 数据集 (用于提取特征文本)
ORIGINAL_DATA="${WORK_DIR}/data/json/llm_test.json"

# SW-Ranking 标签集
BASE_DIR="${WORK_DIR}/outputs/config_1/llm_test2router_train/epoch_10"
TRAIN_DATA="${BASE_DIR}/train_router_sw_train.json"
VAL_DATA="${BASE_DIR}/val_router_sw_train.json"

# 输出目录
OUTPUT_DIR="${WORK_DIR}/models/router/config_1/epoch_10"

# =================================================================
# 3. 训练超参数
# =================================================================
MODEL_NAME="sentence-transformers/all-MiniLM-L6-v2"
BATCH_SIZE=32
EPOCHS=10
LEARNING_RATE=2e-5

echo "==========================================================="
echo "🧠 Training Predictive Router for Dynamic Inference"
echo "📄 Original Text : $ORIGINAL_DATA"
echo "📄 Train Split   : $TRAIN_DATA"
echo "📄 Val Split     : $VAL_DATA"
echo "💾 Output Dir    : $OUTPUT_DIR"
echo "==========================================================="

python src/Route/code/train_router.py \
    --train_data_path "$TRAIN_DATA" \
    --val_data_path "$VAL_DATA" \
    --original_data_path "$ORIGINAL_DATA" \
    --output_dir "$OUTPUT_DIR" \
    --model_name "$MODEL_NAME" \
    --batch_size $BATCH_SIZE \
    --epochs $EPOCHS \
    --lr $LEARNING_RATE

echo "✅ Pipeline Executed Successfully!"