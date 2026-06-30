#!/bin/bash


# ================= 配置区域 =================
export CUDA_VISIBLE_DEVICES="0"
PROJECT_ROOT=$(cd "$(dirname "$0")/../.." && pwd)
export PYTHONPATH="$PROJECT_ROOT:$PYTHONPATH"

# 1. 模型路径
BASE_MODEL=${BASE_MODEL:-"meta-llama/Llama-3.1-8B"}
LORA_BASE_DIR=${LORA_BASE_DIR:-"models/llm"}

# 2. 数据与输出路径
DATA_PATH=${DATA_PATH:-"data/raw/mmlu/json/test.json"} 
SAVE_DIR=${SAVE_DIR:-"outputs/mmlu/baseline"}

# 3. 推理参数
BATCH_SIZE=1
# 要测试的退出层 (会自动选择对应的 LoRA)
LAYERS=(14 20 26)

# 确保输出目录存在
mkdir -p "$SAVE_DIR"

# ================= 执行逻辑 =================
echo "Starting Batch Inference Loop with Auto LoRA Selection..."

for LAYER in "${LAYERS[@]}"; do
    SAVE_NAME="Layer_${LAYER}.json"
    
    echo "---------------------------------------------------"
    echo "Running Inference for Exit Layer: $LAYER"
    
    # 自动选择对应的 LoRA 路径
    if [ "$LAYER" -le 14 ]; then
        LORA_PATH="${LORA_BASE_DIR}/lora_standard_14"
    elif [ "$LAYER" -le 20 ]; then
        LORA_PATH="${LORA_BASE_DIR}/lora_standard_20"
    elif [ "$LAYER" -le 26 ]; then
        LORA_PATH="${LORA_BASE_DIR}/lora_standard_26"
    else
        LORA_PATH="${LORA_BASE_DIR}/lora_standard"
    fi
    
    echo "Using LoRA: $LORA_PATH"
    echo "Output File: $SAVE_NAME"
    echo "---------------------------------------------------"

    python -m src.baseline.mmlu.llm_inference
        --test_dataset "$DATA_PATH" \
        --base_model "$BASE_MODEL" \
        --lora_weights "$LORA_PATH" \
        --save_dir "$SAVE_DIR" \
        --save_name "$SAVE_NAME" \
        --batch_size "$BATCH_SIZE" \
        --exit_layer "$LAYER"
        
    echo "Layer $LAYER done!"
    sleep 30
done

echo "All Layers Completed! Results saved in $SAVE_DIR"
