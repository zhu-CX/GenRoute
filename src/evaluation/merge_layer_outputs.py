#!/usr/bin/env python3
"""
合并多层推理结果为一个文件，用于 LLM Judge 评测。
将 Layer_14/20/26/32.json 合并为一个文件，并从测试集加载 ground truth。
"""

import json
import os
import argparse


def merge_layer_files(input_dir, dataset_path, output_file, layers=None):
    if layers is None:
        layers = [14, 20, 26, 32]
    
    layer_strs = [str(l) for l in layers]
    
    print(f"📂 推理结果目录: {input_dir}")
    print(f"📄 测试数据集: {dataset_path}")
    print(f"📊 合并层: {layers}")
    
    with open(dataset_path, 'r', encoding='utf-8') as f:
        dataset = json.load(f)
    print(f"📋 测试集样本数: {len(dataset)}")
    
    merged_samples = []
    
    for layer in layer_strs:
        file_path = os.path.join(input_dir, f"Layer_{layer}.json")
        if not os.path.exists(file_path):
            print(f"⚠️ 文件不存在: {file_path}")
            continue
        
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        samples = data.get("samples", [])
        print(f"  Layer {layer}: {len(samples)} 样本")
        
        for idx, sample in enumerate(samples):
            if idx >= len(merged_samples):
                gt = dataset[idx] if idx < len(dataset) else {}
                merged_samples.append({
                    "instruction": sample.get("instruction", ""),
                    "input": sample.get("input", ""),
                    "ground_truth": gt.get("output", ""),
                    "model_outputs": {},
                    "metrics": {}
                })
            
            merged_samples[idx]["model_outputs"][layer] = sample.get("model_outputs", {}).get(layer, "")
            merged_samples[idx]["metrics"][layer] = sample.get("metrics", {}).get(layer, {})
    
    merged_data = {
        "len": len(merged_samples),
        "layers": layers,
        "samples": merged_samples
    }
    
    os.makedirs(os.path.dirname(output_file) if os.path.dirname(output_file) else ".", exist_ok=True)
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(merged_data, f, indent=4, ensure_ascii=False)
    
    print(f"✅ 合并完成: {len(merged_samples)} 样本 -> {output_file}")
    return output_file


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="合并多层推理结果")
    parser.add_argument("--input_dir", type=str, required=True, help="推理结果目录")
    parser.add_argument("--dataset_path", type=str, required=True, help="测试数据集路径（含 ground truth）")
    parser.add_argument("--output_file", type=str, required=True, help="输出文件路径")
    parser.add_argument("--layers", type=str, default="14,20,26,32", help="层编号，逗号分隔")
    args = parser.parse_args()
    
    layers = [int(l.strip()) for l in args.layers.split(",")]
    merge_layer_files(args.input_dir, args.dataset_path, args.output_file, layers)
