#!/usr/bin/env python3
"""
批量评测：遍历 0.00-1.00 所有阈值
"""

import argparse
import json
import os
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from tqdm import tqdm


def evaluate_at_threshold(samples, tokenizer, model, threshold, device):
    rt_scores = []
    bs_scores = []
    rt_energy_sum = 0.0
    rt_latency_sum = 0.0
    rt_mem_sum = 0.0
    rt_ms_per_token_sum = 0.0
    exit_counts = {14: 0, 20: 0, 26: 0, 32: 0}
    bs_energy_sum = 0.0
    bs_latency_sum = 0.0
    bs_mem_sum = 0.0
    bs_ms_per_token_sum = 0.0
    
    with torch.no_grad():
        for sample in samples:
            text = sample.get("text", "")
            if not text:
                text = sample.get("instruction", "") + "\n" + sample.get("input", "")
            
            inputs = tokenizer(text, max_length=256, padding="max_length", truncation=True, return_tensors="pt").to(device)
            probs = torch.softmax(model(**inputs).logits, dim=-1).squeeze().cpu().numpy()
            metrics = sample.get("metrics", {})
            scores = sample.get("debug_info", {}).get("scores", {})

            exit_layer = 32
            for idx, layer in enumerate([14, 20, 26]):
                if probs[idx] >= threshold:
                    exit_layer = layer
                    break
            
            exit_counts[exit_layer] += 1
            layer_key = str(exit_layer)
            
            rt_scores.append(scores.get(layer_key, 0))
            rt_energy_sum += metrics.get(layer_key, {}).get("energy_joules", 0.0)
            rt_latency_sum += metrics.get(layer_key, {}).get("latency_sec", 0.0)
            rt_mem_sum += metrics.get(layer_key, {}).get("max_mem_gb", 0.0)
            rt_ms_per_token_sum += metrics.get(layer_key, {}).get("ms_per_token", 0.0)
            
            # Baseline: 只用 L32
            bs_scores.append(scores.get("32", 0))
            bs_energy_sum += metrics.get("32", {}).get("energy_joules", 0.0)
            bs_latency_sum += metrics.get("32", {}).get("latency_sec", 0.0)
            bs_mem_sum += metrics.get("32", {}).get("max_mem_gb", 0.0)
            bs_ms_per_token_sum += metrics.get("32", {}).get("ms_per_token", 0.0)

    total = len(samples)
    avg_rt_score = sum(rt_scores) / total
    avg_bs_score = sum(bs_scores) / total
    
    def safe_div(a, b):
        return a / b if b > 0 else 0.0

    return {
        "threshold": threshold,
        "llm_score": {
            "router": round(avg_rt_score, 2),
            "baseline": round(avg_bs_score, 2),
            "diff": round(avg_rt_score - avg_bs_score, 2)
        },
        "efficiency": {
            "latency_saving": round(safe_div(bs_latency_sum - rt_latency_sum, bs_latency_sum) * 100, 2),
            "energy_saving": round(safe_div(bs_energy_sum - rt_energy_sum, bs_energy_sum) * 100, 2),
            "mem_saving": round(safe_div(bs_mem_sum - rt_mem_sum, bs_mem_sum) * 100, 2),
            "speedup": round(safe_div(bs_ms_per_token_sum, rt_ms_per_token_sum), 2)
        },
        "avg_metrics": {
            "router_latency": round(safe_div(rt_latency_sum, total), 4),
            "baseline_latency": round(safe_div(bs_latency_sum, total), 4),
            "router_energy": round(safe_div(rt_energy_sum, total), 2),
            "baseline_energy": round(safe_div(bs_energy_sum, total), 2)
        },
        "distribution": exit_counts
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test_dataset", type=str, required=True)
    parser.add_argument("--router_model_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--step", type=float, default=0.01)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    print("加载 Router 模型...")
    tokenizer = AutoTokenizer.from_pretrained(args.router_model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(args.router_model_dir).to(device)
    model.eval()

    with open(args.test_dataset, "r", encoding="utf-8") as f:
        data = json.load(f)
        samples = data if isinstance(data, list) else data.get("samples", [])
    
    print(f"测试样本: {len(samples)}")
    
    thresholds = [round(t * args.step, 2) for t in range(int(1 / args.step) + 1)]
    results = []
    
    print(f"开始批量评测 ({len(thresholds)} 个阈值)...")
    for t in tqdm(thresholds, desc="阈值扫描"):
        result = evaluate_at_threshold(samples, tokenizer, model, t, device)
        results.append(result)

    os.makedirs(args.output_dir, exist_ok=True)
    output_path = os.path.join(args.output_dir, "batch_threshold_results.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4, ensure_ascii=False)
    
    print(f"\n结果已保存至: {output_path}")
    
    best = max(results, key=lambda x: x["llm_score"]["router"])
    t = best["threshold"]
    s = best["llm_score"]["router"]
    e = best["efficiency"]["energy_saving"]
    sp = best["efficiency"]["speedup"]
    print(f"\n最佳阈值 (最高 LLM 分数): {t}")
    print(f"  Router LLM 分数: {s}")
    print(f"  能耗节省: {e}%")
    print(f"  加速比: {sp}x")


if __name__ == "__main__":
    main()
