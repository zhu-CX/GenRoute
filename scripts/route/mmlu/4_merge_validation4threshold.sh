#!/bin/bash
# 脚本路径：.src/Route/shell/merge_validation_for_threshold.sh
# 功能描述：合并验证集的多层推理结果，为 Router 的阈值扫描 (Threshold Sweep) 提供完整的物理开销与对错画像

set -e

echo "==========================================================="
echo "🔄 开始合并验证集多层推理数据..."
echo "==========================================================="

# 1. 路径配置 (指向你刚刚跑完验证集推理的输出目录)
INPUT_DIR=".outputs/config_1/validation2router_threshold/epoch_10"
OUTPUT_FILE="${INPUT_DIR}/validation_merged_all_layers.json"

echo "📂 输入目录: $INPUT_DIR"
echo "💾 输出文件: $OUTPUT_FILE"

# 2. 调用已有的 Python 数据集聚合脚本
python .src/Route/code/generate_router_dataset.py \
    --input_dir "$INPUT_DIR" \
    --output_file "$OUTPUT_FILE" \
    --layers 14 20 26 32

echo "==========================================================="
echo "✅ 验证集数据合并成功！"
echo "==========================================================="