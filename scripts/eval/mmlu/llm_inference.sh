#!/bin/bash


# ================= 配置区域 =================
export CUDA_VISIBLE_DEVICES="0"
PROJECT_ROOT=$(cd "$(dirname "$0")/../.." && pwd)
export PYTHONPATH="$PROJECT_ROOT:$PYTHONPATH"

# 1. 模型路径
BASE_MODEL=${BASE_MODEL:-"meta-llama/Llama-3.1-8B"}
LORA_PATH=${LORA_PATH:-"models/llm/config_1/epoch_10"}

# 2. 数据与输出路径
DATA_PATH=${DATA_PATH:-"data/raw/mmlu/json/validation.json"} 
SAVE_DIR=${SAVE_DIR:-"outputs/mmlu/validation"}

# 3. 推理参数
BATCH_SIZE=1
LAYERS=(14 20 26 32) # 定义要跑的所有层

# 确保输出目录存在
mkdir -p "$SAVE_DIR"

# ================= 执行逻辑 =================
echo "Starting Batch Inference Loop..."

for LAYER in "${LAYERS[@]}"; do
    SAVE_NAME="Layer_${LAYER}.json"
    
    echo "---------------------------------------------------"
    echo "Running Inference for Exit Layer: $LAYER"
    echo "Output File: $SAVE_NAME"
    echo "---------------------------------------------------"

    python -m src.inference.mmlu_llm_inference
        --test_dataset "$DATA_PATH" \
        --base_model "$BASE_MODEL" \
        --lora_weights "$LORA_PATH" \
        --save_dir "$SAVE_DIR" \
        --save_name "$SAVE_NAME" \
        --batch_size "$BATCH_SIZE" \
        --exit_layer "$LAYER"
        
    echo "Layer $LAYER done!"
    sleep 30 # 给操作系统和显卡足够的时间彻底释放缓存
done

echo "All Layers Completed! Results saved in $SAVE_DIR"