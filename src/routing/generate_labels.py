#!/usr/bin/env python3
"""
路由器训练标签生成器（带去噪声）
规则：
1. 及格线6分，从最早及格的出口出
2. 若后一层提升>=2分，升级到后一出口
3. 以上都不满足，从最浅层出口退出
4. 去噪声：浅层及格时，后续深层也必须及格，否则丢弃
"""

import json
import os
import argparse
from collections import Counter

PASS_SCORE = 6
DELTA_THRESHOLD = 2


def generate_labels(data, eval_layers):
    labeled_data = []
    stats = Counter()
    decision_log = Counter()
    noise_count = 0
    
    for item in data:
        scores = {}
        for layer in eval_layers:
            layer_str = str(layer)
            analysis = item.get("quality_analysis", {}).get(layer_str, {})
            scores[layer] = analysis.get("llm_score", 0)
        
        best_layer = None
        reason = ""
        
        pass_layers = [l for l in eval_layers if scores[l] >= PASS_SCORE]
        
        if pass_layers:
            best_layer = pass_layers[0]
            reason = f"earliest_pass(L{best_layer}={scores[best_layer]})"
            
            # 去噪声检查：浅层及格时，后续深层也必须及格
            is_noise = False
            for layer in pass_layers:
                layer_idx = eval_layers.index(layer)
                # 检查后续所有层是否都及格
                for later_layer in eval_layers[layer_idx + 1:]:
                    if scores[later_layer] < PASS_SCORE:
                        is_noise = True
                        reason = f"noise(L{layer}={scores[layer]} pass but L{later_layer}={scores[later_layer]} fail)"
                        noise_count += 1
                        break
                if is_noise:
                    break
            
            if not is_noise:
                # 正常升级逻辑
                for layer in pass_layers:
                    layer_idx = eval_layers.index(layer)
                    if layer_idx + 1 < len(eval_layers):
                        next_layer = eval_layers[layer_idx + 1]
                        delta = scores[next_layer] - scores[layer]
                        
                        if delta >= DELTA_THRESHOLD:
                            best_layer = next_layer
                            reason = f"upgrade(L{layer}={scores[layer]}->L{next_layer}={scores[next_layer]},delta={delta})"
                            break
        else:
            best_layer = eval_layers[0]
            reason = f"fail_fast(L{best_layer}={scores[best_layer]})"
        
        # 噪声样本跳过
        if "noise" in reason:
            continue
        
        stats[best_layer] += 1
        decision_log[reason.split("(")[0]] += 1
        
        instruction = item.get("instruction", "").strip()
        inp = item.get("input", "").strip()
        text = f"{instruction}\n{inp}" if inp else instruction
        
        label_mapping = {layer: idx for idx, layer in enumerate(eval_layers)}
        
        labeled_data.append({
            "text": text,
            "label": label_mapping[best_layer],
            "metrics": item.get("metrics", {}),
            "debug_info": {
                "assigned_layer": best_layer,
                "reason": reason,
                "scores": scores
            }
        })
    
    return labeled_data, stats, decision_log, noise_count


def print_report(labeled_data, stats, decision_log, noise_count, eval_layers):
    total = len(labeled_data)
    
    print("\n" + "=" * 60)
    print("标签分布报告")
    print("=" * 60)
    print(f"有效样本数: {total}")
    print(f"丢弃噪声数: {noise_count}")
    
    for idx, layer in enumerate(eval_layers):
        count = stats[layer]
        percent = (count / total) * 100 if total > 0 else 0
        print(f"Label {idx} (Layer {layer}): {count:5d} ({percent:.2f}%)")
    
    print("-" * 60)
    print("决策来源详情:")
    for k, v in sorted(decision_log.items(), key=lambda x: x[1], reverse=True):
        if v > 0:
            print(f"  - {k}: {v} ({v/total*100:.1f}%)" if total > 0 else f"  - {k}: {v}")
    print("=" * 60)


def main(args):
    print("开始生成路由器训练标签...")
    print(f"输入: {args.input_file}")
    print(f"评测层: {args.eval_layers}")
    print(f"策略: 及格线={PASS_SCORE}, 提升阈值={DELTA_THRESHOLD}, 去噪声=True")
    
    with open(args.input_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    samples = data.get("samples", [])
    eval_layers = args.eval_layers
    
    labeled_data, stats, decision_log, noise_count = generate_labels(samples, eval_layers)
    
    print_report(labeled_data, stats, decision_log, noise_count, eval_layers)
    
    os.makedirs(os.path.dirname(args.output_file), exist_ok=True)
    with open(args.output_file, "w", encoding="utf-8") as f:
        json.dump(labeled_data, f, indent=4, ensure_ascii=False)
    
    print(f"\n标签已保存至: {args.output_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_file", type=str, required=True)
    parser.add_argument("--output_file", type=str, required=True)
    parser.add_argument("--eval_layers", type=int, nargs="+", required=True)
    args = parser.parse_args()
    main(args)
