#!/bin/bash


# 修正工作目录至 Baseline
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
WORK_DIR="$(dirname "$SCRIPT_DIR")"
cd "$WORK_DIR" || exit 1

export CUDA_VISIBLE_DEVICES=0,1

echo "================================================="
echo "🚀 启动 Baseline LoRA 训练任务..."
echo "📂 工作目录: $(pwd)"
echo "🖥️  使用显卡: CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
echo "🕒 启动时间: $(date '+%Y-%m-%d %H:%M:%S')"
echo "================================================="

python train.py