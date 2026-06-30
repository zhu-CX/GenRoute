#!/bin/bash
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}

echo "========================================"
echo "Starting LoRA Fine-Tuning..."
echo "Project Root: $PROJECT_ROOT"
echo "CUDA Devices: $CUDA_VISIBLE_DEVICES"
echo "========================================"

cd "$PROJECT_ROOT"
python -m src.trainers.train
