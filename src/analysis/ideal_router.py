
"""
理想 Router 性能计算（基于 SW-Ranking 标签逻辑）
- 按照 generate_soft_labels.py 的逻辑计算每层的 utility
- 假设 Router 总是选择 utility 最高的层
- 计算此时的各项性能指标
"""
import argparse
import json
import os
import numpy as np

def calculate_utilities(metrics, layers, alpha=0.5):
    """计算每层的 utility（与 generate_soft_labels.py 一致）"""
    utilities = []
    
    # 提取最深层的能耗作为 Baseline
    deepest_layer = str(max(layers))
    e_max = metrics.get(deepest_layer, {}).get('energy_joules', 1.0)
    if e_max <= 0:
        e_max = 1.0

    for layer in layers:
        layer_metrics = metrics.get(str(layer), {})
        is_correct = layer_metrics.get('is_correct', False)
        conf = layer_metrics.get('confidence', 0.0001)
        energy = layer_metrics.get('energy_joules', 0.0)
        
        cost_penalty = alpha * (energy / e_max)
        
        if is_correct:
            u = conf - cost_penalty
        else:
            u = -1.0 - cost_penalty
            
        utilities.append(u)
        
    return utilities

def main():
    parser = argparse.ArgumentParser(description="Calculate Ideal Router Performance (SW-Ranking Based)")
    parser.add_argument('--test_dataset', type=str, required=True, help="测试数据集路径")
    parser.add_argument('--layers', type=int, nargs='+', default=[14, 20, 26, 32], help="Exit layers")
    parser.add_argument('--alpha', type=float, default=0.5, help="Energy cost penalty coefficient")
    parser.add_argument('--output_dir', type=str, default=None, help="输出目录")
    args = parser.parse_args()

    with open(args.test_dataset, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    samples = data.get("samples", [])
    total_samples = len(samples)
    layers = args.layers
    
    # 统计容器
    ideal_correct = 0
    ideal_exit_counts = {l: 0 for l in layers}
    ideal_latency_sum = 0.0
    ideal_energy_sum = 0.0
    ideal_mem_sum = 0.0
    
    # Baseline (最后一层)
    final_layer = layers[-1]
    baseline_correct = 0
    baseline_latency_sum = 0.0
    baseline_energy_sum = 0.0
    baseline_mem_sum = 0.0
    
    # 各层独立准确率
    standalone_correct = {l: 0 for l in layers}
    
    for sample in samples:
        metrics = sample.get("metrics", {})
        
        # 统计各层独立准确率
        for layer in layers:
            if metrics.get(str(layer), {}).get("is_correct", False):
                standalone_correct[layer] += 1
        
        # Baseline (最后一层)
        if metrics.get(str(final_layer), {}).get("is_correct", False):
            baseline_correct += 1
        baseline_latency_sum += metrics.get(str(final_layer), {}).get("latency_sec", 0.0)
        baseline_energy_sum += metrics.get(str(final_layer), {}).get("energy_joules", 0.0)
        baseline_mem_sum += metrics.get(str(final_layer), {}).get("max_mem_gb", 0.0)
        
        # 计算每层的 utility
        utilities = calculate_utilities(metrics, layers, alpha=args.alpha)
        
        # 理想路由：选择 utility 最高的层
        ideal_idx = np.argmax(utilities)
        ideal_layer = layers[ideal_idx]
        
        ideal_exit_counts[ideal_layer] += 1
        layer_key = str(ideal_layer)
        
        # 累加理想 Router 指标
        if metrics.get(layer_key, {}).get("is_correct", False):
            ideal_correct += 1
        ideal_latency_sum += metrics.get(layer_key, {}).get("latency_sec", 0.0)
        ideal_energy_sum += metrics.get(layer_key, {}).get("energy_joules", 0.0)
        ideal_mem_sum += metrics.get(layer_key, {}).get("max_mem_gb", 0.0)

    # 计算均值
    def safe_div(a, b): return a / b if b > 0 else 0.0
    
    # 准确率
    ideal_acc = (ideal_correct / total_samples) * 100
    baseline_acc = (baseline_correct / total_samples) * 100
    
    # 平均指标
    avg_latency_ideal = safe_div(ideal_latency_sum, total_samples)
    avg_latency_baseline = safe_div(baseline_latency_sum, total_samples)
    avg_energy_ideal = safe_div(ideal_energy_sum, total_samples)
    avg_energy_baseline = safe_div(baseline_energy_sum, total_samples)
    avg_mem_ideal = safe_div(ideal_mem_sum, total_samples)
    avg_mem_baseline = safe_div(baseline_mem_sum, total_samples)
    
    # 节省比例
    latency_saving = safe_div(avg_latency_baseline - avg_latency_ideal, avg_latency_baseline) * 100
    energy_saving = safe_div(avg_energy_baseline - avg_energy_ideal, avg_energy_baseline) * 100
    mem_saving = safe_div(avg_mem_baseline - avg_mem_ideal, avg_mem_baseline) * 100

    # 打印报告
    print("\n" + "="*70)
    print("🏆 理想 Router 性能报告 (SW-Ranking Ideal Router)")
    print("="*70)
    print(f"【配置参数】")
    print(f"  • 测试样本总数 : {total_samples}")
    print(f"  • 退出层       : {layers}")
    print(f"  • Alpha (α)    : {args.alpha}")
    print("-" * 70)
    print(f"【各独立层级准确率 (Standalone Layer Accuracy)】")
    for layer in layers:
        acc = (standalone_correct[layer] / total_samples) * 100
        print(f"  • Layer {layer:<2} 准确率 : {acc:>6.2f}% ({standalone_correct[layer]}/{total_samples})")
    print("-" * 70)
    print(f"【理想 vs 基线对比】")
    print(f"  • 准确率     : 理想 {ideal_acc:.2f}% | 基线 {baseline_acc:.2f}%")
    print("-" * 70)
    print(f"【理想 Router 物理指标 (Per Query)】")
    print(f"  • 平均耗时 : {avg_latency_ideal:.4f} s (基线: {avg_latency_baseline:.4f} s, 节省 {latency_saving:.2f}%)")
    print(f"  • 平均能耗 : {avg_energy_ideal:.4f} J (基线: {avg_energy_baseline:.4f} J, 节省 {energy_saving:.2f}%)")
    print(f"  • 平均显存 : {avg_mem_ideal:.4f} GB (基线: {avg_mem_baseline:.4f} GB, 节省 {mem_saving:.2f}%)")
    print("-" * 70)
    print(f"【理想出口层级分布 (Ideal Exit Distribution)】")
    for layer in layers:
        count = ideal_exit_counts[layer]
        pct = (count / total_samples) * 100
        print(f"  • Layer {layer:<2} : {count:>4} 题 ({pct:>5.2f}%)")
    print("="*70)

    # 保存结果
    if args.output_dir:
        os.makedirs(args.output_dir, exist_ok=True)
        report = {
            "config": {"total_samples": total_samples, "layers": layers, "alpha": args.alpha},
            "standalone_accuracy": {str(l): (standalone_correct[l] / total_samples) * 100 for l in layers},
            "ideal_router": {
                "accuracy": ideal_acc,
                "avg_latency_sec": avg_latency_ideal,
                "avg_energy_joules": avg_energy_ideal,
                "avg_vram_gb": avg_mem_ideal,
                "exit_distribution": ideal_exit_counts
            },
            "baseline": {
                "accuracy": baseline_acc,
                "avg_latency_sec": avg_latency_baseline,
                "avg_energy_joules": avg_energy_baseline,
                "avg_vram_gb": avg_mem_baseline
            },
            "savings": {
                "latency_percent": latency_saving,
                "energy_percent": energy_saving,
                "memory_percent": mem_saving
            }
        }
        output_path = os.path.join(args.output_dir, "ideal_router_report.json")
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=4, ensure_ascii=False)
        print(f"\n报告已保存至: {output_path}")

if __name__ == "__main__":
    main()
