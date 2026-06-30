#!/bin/bash
source ~/anaconda3/etc/profile.d/conda.sh
conda activate zcx

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
WORK_DIR="$(dirname "$(dirname "$SCRIPT_DIR"))"
cd "$WORK_DIR" || exit 1

BASE_DATA_DIR="outputs/config_1/scienceqa_validation/epoch_10"
INPUT_JSON="${BASE_DATA_DIR}/jetson_merged_dataset.json"
LAYERS="14 20 26 32"
ALPHA=0.5
TEMPERATURE=1.0
OUTPUT_JSON="${BASE_DATA_DIR}/jetson_soft_labels_T${TEMPERATURE}_A${ALPHA}.json"

echo "开始生成软标签 (Jetson Data - LLaMA3.1-8B)"
echo "输入: $INPUT_JSON"
echo "输出: $OUTPUT_JSON"

python src/Route/code/generate_soft_labels.py \
    --input_file "$INPUT_JSON" \
    --output_file "$OUTPUT_JSON" \
    --layers $LAYERS \
    --alpha $ALPHA \
    --temperature $TEMPERATURE

echo "完成！"
