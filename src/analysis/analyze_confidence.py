
import json
import os
import numpy as np
import matplotlib.pyplot as plt

def print_terminal_histogram(data_list, layer, bins):
    """在终端中打印酷炫的字符画直方图"""
    counts, edges = np.histogram(data_list, bins=bins)
    max_count = max(counts) if len(counts) > 0 and max(counts) > 0 else 1
    
    print(f"\n" + "="*50)
    print(f"🚀 Layer {layer} 置信度分布 (总样本: {len(data_list)})")
    print("="*50)
    
    for i in range(len(counts)):
        bin_start = edges[i]
        bin_end = edges[i+1]
        count = counts[i]
        # 终端进度条最大长度设为 40 个字符
        bar_len = int(40 * count / max_count)
        bar = "█" * bar_len
        
        # 为了版面整洁，只有数量大于 0 的区间才高亮显示
        if count > 0:
            print(f"[{bin_start:.2f} - {bin_end:.2f}) | {count:4d} 题 | \033[96m{bar}\033[0m")
        else:
            print(f"[{bin_start:.2f} - {bin_end:.2f}) | {count:4d} 题 |")

def main():
    # 1. 路径配置 (指向你刚刚合并生成的数据集)
    data_path = os.getenv("DATA_PATH", "outputs/merged_dataset.json")
    save_dir = os.path.dirname(data_path)
    output_png = os.path.join(save_dir, "confidence_distribution.png")
    
    layers = ["14", "20", "26", "32"]
    
    print(f"🔍 正在加载数据集: {data_path}")
    with open(data_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
        
    samples = data.get("samples", [])
    if not samples:
        print("❌ 数据集为空或格式错误！")
        return

    # 2. 提取各层置信度
    confidences = {layer: [] for layer in layers}
    for sample in samples:
        metrics = sample.get("metrics", {})
        for layer in layers:
            # 提取置信度，若异常则给个 0.0 保底
            conf = metrics.get(layer, {}).get("confidence", 0.0)
            confidences[layer].append(conf)

    # 3. 设置步长为 0.05 的区间 (0.00 到 1.00，共 20 个 Bin)
    bins = np.arange(0.0, 1.05, 0.05)

    # ==========================================
    # 环节 A：终端极客视角的字符输出
    # ==========================================
    for layer in layers:
        print_terminal_histogram(confidences[layer], layer, bins)

    # ==========================================
    # 环节 B：学术论文视角的 Matplotlib 高清绘图
    # ==========================================
    print("\n🎨 正在绘制高清直方图组合...")
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=300)
    fig.suptitle("Confidence Distribution Across Exit Layers", fontsize=16, fontweight='bold')
    
    axes = axes.flatten()
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728'] # 给每一层分配不同的颜色
    
    for idx, layer in enumerate(layers):
        ax = axes[idx]
        ax.hist(confidences[layer], bins=bins, color=colors[idx], edgecolor='black', alpha=0.7)
        ax.set_title(f"Layer {layer}", fontsize=14)
        ax.set_xlabel("Confidence Score", fontsize=12)
        ax.set_ylabel("Number of Samples", fontsize=12)
        ax.set_xlim(0, 1.0)
        ax.grid(axis='y', linestyle='--', alpha=0.7)
        
    plt.tight_layout(rect=[0, 0.03, 1, 0.95]) # 为主标题留出空间
    plt.savefig(output_png)
    print(f"✅ 图表已保存至: {output_png}")

if __name__ == "__main__":
    main()