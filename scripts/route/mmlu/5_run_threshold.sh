#!/bin/bash
# 脚本路径: .src/Route/shell/5_run_threshold.sh

set -e
export CUDA_VISIBLE_DEVICES=0

PROJECT_ROOT=$(cd "$(dirname "$0")/../../../../.." && pwd)
export PYTHONPATH="$PROJECT_ROOT:$PYTHONPATH"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
WORK_DIR="$(dirname "$(dirname "$SCRIPT_DIR"))"
cd "$WORK_DIR" || exit 1

# =================================================================
# 配置区域
# =================================================================
# 原始的 Validation 文本集 (用于还原文本)
ORIGINAL_DATA="data/json/validation.json"

# 刚合并的验证集合并文件
MERGED_VAL_DATA="outputs/config_1/validation2router_threshold/epoch_10/validation_merged_all_layers.json"

# 数据切分与扫描结果的输出目录
OUTPUT_DIR="outputs/config_1/validation2router_threshold/epoch_10/eval_split"

# 我们之前训练出的最佳 Router 模型路径 (请确保这个路径是正确的！)
ROUTER_MODEL="models/router/config_1/epoch_10"

echo "==========================================================="
echo "🔪 [步骤一] 划分评估数据集 (30% 寻参, 70% 盲测)"
echo "==========================================================="
python src/Route/code/split_eval_data.py \
    --input_file "$MERGED_VAL_DATA" \
    --output_dir "$OUTPUT_DIR" \
    --search_ratio 0.3 \
    --seed 42

echo ""
echo "==========================================================="
echo "🔍 [步骤二] 在寻参集上进行阈值扫描 (Threshold Sweep)"
echo "==========================================================="
SEARCH_DATA="${OUTPUT_DIR}/dataset_threshold_search.json"

python src/Route/code/search_threshold.py \
    --search_dataset "$SEARCH_DATA" \
    --original_data "$ORIGINAL_DATA" \
    --router_model_dir "$ROUTER_MODEL" \
    --output_dir "$OUTPUT_DIR"

echo "✅ 评估前置步骤执行完毕！"