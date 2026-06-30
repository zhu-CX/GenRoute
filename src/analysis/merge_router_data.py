
import json
import os
from tqdm import tqdm

def main():
    # ================================================================
    # 1. 路径与参数配置
    # ================================================================
    data_dir = os.getenv("OUTPUT_DIR", "outputs")
    layers = [14, 20, 26, 32]
    output_path = os.path.join(data_dir, "merged_dataset.json")

    print(f"🔍 正在读取目录: {data_dir}")
    
    # ================================================================
    # 2. 加载所有层的 JSON 数据
    # ================================================================
    data_dict = {}
    for layer in layers:
        file_path = os.path.join(data_dir, f"Layer_{layer}.json")
        if not os.path.exists(file_path):
            print(f"❌ 找不到文件: {file_path}")
            return
            
        with open(file_path, 'r', encoding='utf-8') as f:
            data_dict[layer] = json.load(f)
        print(f"✅ 成功加载 Layer {layer} 数据，共 {data_dict[layer]['len']} 条样本。")

    # 安全检查：确保所有层跑出来的数据长度完全一致
    num_samples = data_dict[layers[0]]['len']
    for layer in layers:
        assert data_dict[layer]['len'] == num_samples, f"数据长度不一致！Layer {layer} 的长度异常。"

    # ================================================================
    # 3. 纯净合并逻辑 (无标签计算)
    # ================================================================
    merged_samples = []
    
    print(f"\n🚀 开始合并 {num_samples} 条样本的字典层级...")
    
    for i in tqdm(range(num_samples)):
        base_sample = data_dict[layers[0]]['samples'][i]
        
        # 构建面向对象的单一样本骨架
        merged_sample = {
            "instruction": base_sample.get("instruction", ""),
            "input": base_sample.get("input", ""),
            "output": base_sample.get("output", ""),
            "model_outputs": {},
            "metrics": {}
        }
        
        # 把每一层的数据塞进对应字段里
        for layer in layers:
            layer_key = str(layer)
            current_layer_data = data_dict[layer]['samples'][i]
            
            merged_sample["model_outputs"][layer_key] = current_layer_data["model_outputs"].get(layer_key, "")
            merged_sample["metrics"][layer_key] = current_layer_data["metrics"].get(layer_key, {})
                
        merged_samples.append(merged_sample)

    # ================================================================
    # 4. 打包保存
    # ================================================================
    final_output = {
        "total_samples": num_samples,
        "samples": merged_samples
    }

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(final_output, f, indent=4, ensure_ascii=False)
        
    print(f"\n🎉 合并完成！纯净版数据集已保存至: {output_path}")

if __name__ == "__main__":
    main()