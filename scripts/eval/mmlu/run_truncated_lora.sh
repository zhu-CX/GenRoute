#!/bin/bash


source ~/anaconda3/etc/profile.d/conda.sh
conda activate zcx
export CUDA_VISIBLE_DEVICES=0

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
WORK_DIR="$(dirname "$(dirname "$SCRIPT_DIR"))"
cd "$WORK_DIR" || exit 1

CONFIG_FILE="src/Baseline/LoRA_FT/config.py"
LOG_DIR="logs/mmlu"

LAYERS_LIST=(26 20 14)

for TRUNCATE_LAYERS in "${LAYERS_LIST[@]}"; do
    echo "============================================================"
    echo "开始训练: TRUNCATE_LAYERS = ${TRUNCATE_LAYERS}"
    echo "============================================================"
    
    # 修改 OUTPUT_DIR
    sed -i "s|OUTPUT_DIR = .*|OUTPUT_DIR = \"models/llm/lora_standard_${TRUNCATE_LAYERS}\"|" "$CONFIG_FILE"
    # 修改 LOG_FILENAME (使用完整路径，不引用 Config)
    sed -i "s|LOG_FILENAME = .*|LOG_FILENAME = \"${LOG_DIR}/lora_standard_${TRUNCATE_LAYERS}.log\"|" "$CONFIG_FILE"
    # 修改 TRUNCATE_LAYERS
    sed -i "s|TRUNCATE_LAYERS = .*|TRUNCATE_LAYERS = ${TRUNCATE_LAYERS}|" "$CONFIG_FILE"
    
    echo "Config updated: TRUNCATE_LAYERS=${TRUNCATE_LAYERS}"
    echo "OUTPUT_DIR: models/llm/lora_standard_${TRUNCATE_LAYERS}"
    
    python src/Baseline/LoRA_FT/train.py
    
    echo "============================================================"
    echo "完成训练: TRUNCATE_LAYERS = ${TRUNCATE_LAYERS}"
    echo "============================================================"
    echo ""
done

echo "所有训练任务完成！"
