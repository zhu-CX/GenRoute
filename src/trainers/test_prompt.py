
import os
import sys
from transformers import AutoTokenizer

# 确保能正确导入当前目录的模块
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

from config import Config
from data_utils import get_tokenizer_and_data

def main():
    print("="*50)
    print("🚀 启动 Qwen3-8B Prompt 测试流水线")
    print("="*50)

    # 1. 加载 Tokenizer
    print(f"[*] 加载 Tokenizer 从: {Config.BASE_MODEL_PATH}")
    tokenizer = AutoTokenizer.from_pretrained(
        Config.BASE_MODEL_PATH,
        trust_remote_code=True
    )
    
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # 2. 调用现有的数据处理管道
    print("[*] 正在处理数据集...")
    train_data, _ = get_tokenizer_and_data(Config, tokenizer)
    
    if len(train_data) == 0:
        print("[!] 数据集为空，请检查数据路径。")
        return

    # 3. 抽取第一个样本
    print("\n[*] 抽取样本 Index: 0")
    sample = train_data[0]
    
    input_ids = sample["input_ids"]
    labels = sample["labels"]
    
    # 4. 反向解码 Input IDs (模型看到的完整输入)
    decoded_full_text = tokenizer.decode(input_ids, skip_special_tokens=False)
    
    # 5. 反向解码 Labels (模型计算 Loss 的目标)
    # 过滤掉 -100 的部分，只保留真实需要预测的 Token
    valid_label_ids = [token_id for token_id in labels if token_id != -100]
    decoded_labels = tokenizer.decode(valid_label_ids, skip_special_tokens=False)

    print("\n" + "="*50)
    print(" 🟢 模型实际接收的完整 Prompt (包含特殊 Token)")
    print("="*50)
    print(decoded_full_text)
    
    print("\n" + "="*50)
    print(" 🎯 模型实际计算 Loss 的 Label 目标 (排除了 -100 的掩码部分)")
    print("="*50)
    print(decoded_labels)
    
    print("\n" + "="*50)
    print(" 📊 长度统计信息")
    print("="*50)
    print(f"Total input_ids length: {len(input_ids)}")
    print(f"Total labels length:    {len(labels)}")
    print(f"Masked (-100) length:   {len(labels) - len(valid_label_ids)}")
    print(f"Valid label length:     {len(valid_label_ids)}")
    print("="*50)

if __name__ == "__main__":
    main()