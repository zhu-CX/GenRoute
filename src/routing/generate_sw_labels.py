import os
import json
import argparse
import numpy as np
from tqdm import tqdm

def softmax_with_temperature(logits, T=1.0):
    """带温度参数的 Softmax，加入 max 减法防止指数爆炸"""
    logits = np.array(logits) / T
    exp_logits = np.exp(logits - np.max(logits))
    return exp_logits / exp_logits.sum()

def main():
    parser = argparse.ArgumentParser(description="SW-Ranking: Hardware-Aware Soft Label Generation")
    parser.add_argument("--input_dir", type=str, required=True, help="Directory containing Layer_X.json files")
    parser.add_argument("--output_file", type=str, required=True, help="Path to save the SW-Ranking dataset")
    parser.add_argument("--layers", type=int, nargs='+', default=[14, 20, 26, 32], help="List of exit layers")
    parser.add_argument("--alpha", type=float, default=0.5, help="Hardware Penalty Coefficient")
    parser.add_argument("--temperature", type=float, default=1.0, help="Temperature for Softmax mapping")
    args = parser.parse_args()

    print(f"\n🚀 Starting SW-Ranking Label Generation...")
    print(f"Hyperparameters: Alpha (α) = {args.alpha}, Temperature (T) = {args.temperature}")

    # 1. 加载所有层数据
    layer_data = {}
    for layer in args.layers:
        file_path = os.path.join(args.input_dir, f"Layer_{layer}.json")
        with open(file_path, 'r', encoding='utf-8') as f:
            layer_data[layer] = json.load(f)["results"]
    
    num_samples = len(layer_data[args.layers[0]])
    print(f"Total valid samples loaded: {num_samples}")

    # 2. 全局能耗极值探针 (用于物理开销归一化)
    # 因为不同题目的长度(Prompt Tokens)不同，为了公平，我们使用 全局的绝对极大/极小焦耳数 进行归一化
    all_energies = []
    for layer in args.layers:
        for item in layer_data[layer]:
            all_energies.append(item["metrics"].get("energy_joules", 0.0))
            
    global_min_energy = min(all_energies)
    global_max_energy = max(all_energies)
    print(f"Physical Cost Range: [{global_min_energy:.2f} J, {global_max_energy:.2f} J]")

    # 3. 计算 U_k, P_k 和 S_raw
    merged_dataset = []
    raw_s_values = [] # 用于最后对 S 进行归一化
    
    for i in tqdm(range(num_samples), desc="Calculating Utilities & Probs"):
        sample_id = layer_data[args.layers[0]][i]["sample_id"]
        ground_truth = layer_data[args.layers[0]][i]["ground_truth"]
        
        sample_dict = {
            "sample_id": sample_id,
            "ground_truth": ground_truth,
            "layer_profiles": {},
            "sw_labels": {}
        }
        
        U_values = []
        
        for layer in args.layers:
            item = layer_data[layer][i]
            acc = 1.0 if item["correct"] else 0.0
            raw_energy = item["metrics"].get("energy_joules", 0.0)
            
            # 最大最小值归一化: Cost ∈ [0, 1]
            cost_norm = (raw_energy - global_min_energy) / (global_max_energy - global_min_energy + 1e-9)
            
            # 核心公式 1: 综合效用 U = Acc - α * Cost
            utility = acc - (args.alpha * cost_norm)
            U_values.append(utility)
            
            sample_dict["layer_profiles"][str(layer)] = {
                "is_correct": item["correct"],
                "confidence": item["metrics"].get("confidence", 0.0),
                "energy_joules": raw_energy,
                "cost_norm": round(cost_norm, 4),
                "utility": round(utility, 4)
            }
            
        # 核心公式 2: 软概率分布 P_i
        P_values = softmax_with_temperature(U_values, T=args.temperature).tolist()
        
        # 核心公式 3: 原始样本权重 S_raw = max(U) - min(U)
        s_raw = max(U_values) - min(U_values)
        raw_s_values.append(s_raw)
        
        sample_dict["sw_labels"] = {
            "U_vector": [round(u, 4) for u in U_values],
            "P_vector": [round(p, 4) for p in P_values],
            "S_raw": round(s_raw, 4)
        }
        
        merged_dataset.append(sample_dict)

    # 4. 样本权重全局归一化 (S_norm)
    min_s = min(raw_s_values)
    max_s = max(raw_s_values)
    
    for sample in merged_dataset:
        s_raw = sample["sw_labels"]["S_raw"]
        # 将样本权重归一化到 [0, 1] 之间
        s_norm = (s_raw - min_s) / (max_s - min_s + 1e-9)
        sample["sw_labels"]["S_norm"] = round(s_norm, 4)

    # 5. 保存数据集
    os.makedirs(os.path.dirname(args.output_file), exist_ok=True)
    with open(args.output_file, 'w', encoding='utf-8') as f:
        json.dump(merged_dataset, f, indent=2, ensure_ascii=False)
        
    print("\n" + "="*50)
    print("✅ SW-Ranking Dataset Generated Successfully!")
    print(f"Output Path: {args.output_file}")
    print("="*50 + "\n")

if __name__ == "__main__":
    main()