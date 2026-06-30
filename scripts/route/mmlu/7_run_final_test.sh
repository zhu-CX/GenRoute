#!/bin/bash
# 脚本路径：.src/Route/shell/8_run_final_test.sh
# 功能描述：在已合并的测试集上，应用选定的黄金阈值进行端到端跑分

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
# 1. 原始的 Test 文本集 (⚠️ 极度重要：请确保这是你生成 Layer_xx.json 时所用的确切题库文件)
ORIGINAL_DATA="data/json/test.json"

# 2. 上一步刚刚合并好的测试集字典
MERGED_TEST_DATA="outputs/config_1/test2router_test/epoch_10/test_merged_all_layers.json"

# 3. Router 模型权重与选定的黄金阈值
ROUTER_MODEL="models/router/config_1/epoch_10"
GOLDEN_THRESHOLD=0.255

# 4. 最终测试报告的输出目录
OUTPUT_DIR="outputs/config_1/final_test_results"

echo "==========================================================="
echo "🏁 启动终极盲测 (Final End-to-End Benchmark)"
echo "📄 测试集字典: $MERGED_TEST_DATA"
echo "⚖️  应用黄金阈值: $GOLDEN_THRESHOLD"
echo "==========================================================="

# 调用核心评测 Python 脚本
python src/Route/code/final_test.py \
    --test_dataset "$MERGED_TEST_DATA" \
    --original_data "$ORIGINAL_DATA" \
    --router_model_dir "$ROUTER_MODEL" \
    --threshold "$GOLDEN_THRESHOLD" \
    --output_dir "$OUTPUT_DIR"

echo "==========================================================="
echo "🎉 终极跑分完成！详细学术报告已存放于: $OUTPUT_DIR"
echo "==========================================================="