
import json
import argparse
import numpy as np

def main():
    parser = argparse.ArgumentParser(description="Analyze the distribution of Soft Labels")
    parser.add_argument('--dataset', type=str, required=True, help="Path to the soft labels JSON")
    args = parser.parse_args()

    print(f"📥 正在加载数据集: {args.dataset}")
    with open(args.dataset, 'r', encoding='utf-8') as f:
        data = json.load(f)
        
    samples = data.get("samples", [])
    total_samples = len(samples)
    
    if total_samples == 0:
        print("❌ 数据集为空！")
        return

    # 统计容器
    avg_probs = np.zeros(4)
    avg_utilities = np.zeros(4)
    argmax_counts = {0: 0, 1: 0, 2: 0, 3: 0} # 记录每一层成为“最高概率”的次数
    avg_weight = 0.0

    layers = ["14", "20", "26", "32"]

    for sample in samples:
        signals = sample.get("training_signals", {})
        probs = np.array(signals.get("soft_labels", [0,0,0,0]))
        utilities = np.array(signals.get("utilities", [0,0,0,0]))
        weight = signals.get("normalized_weight", 0.0)
        
        avg_probs += probs
        avg_utilities += utilities
        avg_weight += weight
        
        # 找出这个样本中最倾向于哪一层
        max_idx = np.argmax(probs)
        argmax_counts[max_idx] += 1

    # 计算平均值
    avg_probs /= total_samples
    avg_utilities /= total_samples
    avg_weight /= total_samples

    print("\n=======================================================")
    print(f"📊 软标签数据透视报告 (共 {total_samples} 条样本)")
    print("=======================================================")
    print(f"【1. 全局平均预测概率 (Average Soft Labels)】")
    for i, layer in enumerate(layers):
        print(f"   Layer {layer}: {avg_probs[i]:.4f}")
        
    print(f"\n【2. 最优出口层占比 (Argmax Distribution)】")
    print("   (说明：在没有任何阈值限制下，各层作为最高效用出口的比例)")
    for i, layer in enumerate(layers):
        ratio = (argmax_counts[i] / total_samples) * 100
        print(f"   Layer {layer}: {argmax_counts[i]:>4} 题 ({ratio:.2f}%)")
        
    print(f"\n【3. 全局平均效用值 (Average Utilities)】")
    for i, layer in enumerate(layers):
        print(f"   Layer {layer}: {avg_utilities[i]:.4f}")

    print(f"\n【4. 样本权重均值】: {avg_weight:.4f}")
    print("=======================================================\n")

if __name__ == "__main__":
    main()