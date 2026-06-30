
import os
from safetensors import safe_open
from collections import defaultdict

def inspect_adapter_safetensors(file_path):
    if not os.path.exists(file_path):
        print(f"❌ 找不到文件: {file_path}")
        return

    print(f"🔍 正在解析文件: {file_path}\n")

    # 用于统计各类模块的数量
    module_counts = defaultdict(int)
    other_tensors = []

    # 使用 safe_open 读取文件，指定 framework="pt" (PyTorch) 并且只放在 CPU
    # 这一步非常快，因为它只读取文件的元数据结构，不加载真实张量
    with safe_open(file_path, framework="pt", device="cpu") as f:
        keys = f.keys()
        
        for key in keys:
            # 1. 匹配常规的 LoRA 权重 (例如: ...q_proj.lora_A.weight)
            if "lora_" in key:
                parts = key.split(".")
                # 寻找 lora_A 或 lora_B 的前一个节点，通常就是目标模块名
                for i, part in enumerate(parts):
                    if part.startswith("lora_"):
                        module_name = parts[i-1]
                        module_counts[f"{module_name} (LoRA)"] += 1
                        break
            
            # 2. 匹配解冻的全量权重 (由于配置了 modules_to_save，例如 lm_head)
            elif "modules_to_save" in key or "lm_head" in key or "norm" in key:
                 parts = key.split(".")
                 # 提取模块名
                 module_name = parts[-2] if parts[-1] in ["weight", "bias"] else parts[-1]
                 module_counts[f"{module_name} (Full Weight)"] += 1
                 
            # 3. 其他未分类权重
            else:
                other_tensors.append(key)

    # --- 打印格式化结果 ---
    print("-" * 50)
    print("🎯 文件中包含的权重模块统计:")
    
    if not module_counts:
        print("  ⚠️ 没有检测到标准的 LoRA 或解冻模块，请检查文件是否正确！")
    else:
        # 按名称排序打印，方便查看
        for mod, count in sorted(module_counts.items()):
            print(f"  - {mod:<25}: {count} 个张量")

    if other_tensors:
        print("\n📦 其他未归类的张量 (前 5 个):")
        for t in other_tensors[:5]:
            print(f"  - {t}")
        if len(other_tensors) > 5:
            print(f"  ... 以及其他 {len(other_tensors) - 5} 个张量。")
            
    print("-" * 50)
    print(f"✅ 文件解析完毕！总计包含 {len(keys)} 个张量。")


if __name__ == "__main__":
    # 替换为你实际训练输出的 epoch 文件夹下的 adapter_model.safetensors 路径
    target_path = os.getenv("LORA_PATH", "models/llm/config_1/epoch_3/adapter_model.safetensors")
    
    inspect_adapter_safetensors(target_path)