#!/bin/bash

# ================= 0. 环境与目录 =================
export CUDA_VISIBLE_DEVICES=0

# 切换到 ScienceQA 项目根目录，确保相对路径生效
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
WORK_DIR="$(dirname "$SCRIPT_DIR")"
cd "$WORK_DIR" || exit 1

# ================= 1. 基础配置区域 =================
BASE_MODEL=${BASE_MODEL:-"meta-llama/Llama-3.1-8B"}
LORA_PATH=${LORA_PATH:-"models/llm/lora_standard/epoch_6"}
DATA_PATH=${DATA_PATH:-"data/raw/scienceqa/scienceq_validation.json"}
SAVE_DIR=${SAVE_DIR:-"outputs/baseline/epoch_6"}
BATCH_SIZE=1

# 确保输出目录存在
mkdir -p "$SAVE_DIR"

# ================= 2. 自动化多层推理逻辑 =================
# 你提到的四个需要测试的出口层,用空格分隔
EXIT_LAYERS=(32)

echo "🚀 Starting Automated Multi-Layer Inference..."
echo "Model: $BASE_MODEL"
echo "LoRA: $LORA_PATH"
echo "Output Dir: $SAVE_DIR"
echo "======================================================"

# 循环遍历每一个出口层
for LAYER in "${EXIT_LAYERS[@]}"; do
    SAVE_NAME="Layer_${LAYER}.json"
    
    echo -e "\n⏳ [Running] Evaluating Exit Layer: $LAYER ..."
    
    # 注意：这里修正了你的 Python 脚本路径
    python src/Inference/batch_inference.py \
        --test_dataset "$DATA_PATH" \
        --base_model "$BASE_MODEL" \
        --lora_weights "$LORA_PATH" \
        --save_dir "$SAVE_DIR" \
        --save_name "$SAVE_NAME" \
        --batch_size "$BATCH_SIZE" \
        --exit_layer "$LAYER"
        
    echo "✅ [Done] Layer $LAYER saved to $SAVE_NAME"
done

echo -e "\n🎉 All inferences completed successfully!"