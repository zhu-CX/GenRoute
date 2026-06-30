
import os
import json
import torch
import argparse
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

def format_subject(subject):
    return subject.replace("_", " ")

def build_mmlu_zeroshot_prompt(item):
    """【严格像素级对齐微调数据】的 0-shot 纯文本 Prompt 格式"""
    subject = item.get("subject", "unknown")
    clean_subject = format_subject(subject)
    
    # 1. 严格对齐 Instruction
    prompt = f"The following is a multiple-choice question about {clean_subject}.\n\n"
    
    # 2. 严格对齐题干与选项格式 (补上 Options:)
    prompt += f"Question: {item.get('question', '')}\n"
    prompt += "Options:\n"
    
    idx_to_letter = {0: "A", 1: "B", 2: "C", 3: "D"}
    choices = item.get("choices", [])
    for i, c in enumerate(choices):
        if i < 4:
            prompt += f"{idx_to_letter[i]}. {c}\n"
            
    # 官方逻辑: 目标题目的结尾绝对不带空格！
    prompt += "Answer:" 
    
    return prompt

def main(args):
    print(f"Loading test data from: {args.data_path}")
    with open(args.data_path, 'r', encoding='utf-8') as f:
        dataset = json.load(f)
    if args.max_samples > 0:
        dataset = dataset[:args.max_samples]

    # 1. 严格的左侧截断 Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    tokenizer.padding_side = "left" 
    tokenizer.truncation_side = "left" 
    
    # 获取带前导空格的 " A", " B", " C", " D" 的 Token ID
    token_id_A = tokenizer.encode(" A", add_special_tokens=False)[-1]
    token_id_B = tokenizer.encode(" B", add_special_tokens=False)[-1]
    token_id_C = tokenizer.encode(" C", add_special_tokens=False)[-1]
    token_id_D = tokenizer.encode(" D", add_special_tokens=False)[-1]

    # 2. 加载 Base 模型 (纯净 bfloat16)
    print("Loading Base Model in bfloat16...")
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.bfloat16,
        device_map="auto"
    )
    
    # 3. 动态加载：如果有路径就上 LoRA，如果是空字符串就测纯 Base
    if args.adapter_path and args.adapter_path.strip() != "":
        print(f"Loading LoRA Adapter from: {args.adapter_path}...")
        model = PeftModel.from_pretrained(model, args.adapter_path)
    else:
        print("⚠️ No adapter_path provided. Evaluating PURE BASE MODEL.")

    # 🌟 4. 物理截断逻辑：自动剥离 PEFT 外壳寻找真正的 Transformer 层
    if args.exit_layer > 0:
        # 采用 while 循环自动往下剥
        inner_model = model
        while hasattr(inner_model, "base_model") or hasattr(inner_model, "model"):
            if hasattr(inner_model, "layers"):
                break  # 找到了真正的骨干网络
            if hasattr(inner_model, "base_model"):
                inner_model = getattr(inner_model, "base_model")
            elif hasattr(inner_model, "model"):
                inner_model = getattr(inner_model, "model")
                
        # 获取配置对象
        model_config = getattr(model, "config", None)
        
        if hasattr(inner_model, "layers") and model_config is not None:
            # 安全提取层级容器
            layers = getattr(inner_model, "layers")
            
            # 🌟 添加 type: ignore 强制让 IDE 闭嘴，因为我们确信它是 ModuleList
            total_layers = len(layers)  # type: ignore
            
            if args.exit_layer < total_layers:
                print(f"\n✂️ [Model Truncation] Truncating model from {total_layers} layers to {args.exit_layer} layers...")
                
                # 物理切片并用 setattr 重新赋值，完美绕过 IDE 检查
                truncated_layers = layers[:args.exit_layer]  # type: ignore
                setattr(inner_model, "layers", truncated_layers)
                
                # 动态修改配置
                setattr(model_config, "num_hidden_layers", args.exit_layer)
                
                print(f"✅ Truncation complete. Active layers: {args.exit_layer}\n")
            else:
                print(f"\n⚠️ Target exit_layer ({args.exit_layer}) is >= total layers ({total_layers}). Proceeding with full model.\n")
        else:
            print("\n❌ Failed to locate model layers or config for truncation. Architecture mismatch.\n")

    model.eval()

    correct_count = 0
    total_samples = len(dataset)
    idx_to_letter = {0: "A", 1: "B", 2: "C", 3: "D"}

    print(f"🚀 Starting STRICT 0-shot LoRA Evaluation (lm_eval loglik) - {total_samples} samples")

    for i in tqdm(range(total_samples), desc=f"Evaluating Layer {args.exit_layer if args.exit_layer > 0 else 32}"):
        item = dataset[i]
        gt_idx = item.get("answer", -1)
        gt_letter = idx_to_letter.get(gt_idx, "")
        
        # 调用 0-shot 构建函数
        prompt = build_mmlu_zeroshot_prompt(item)
        
        inputs = tokenizer(
            prompt, 
            return_tensors="pt", 
            truncation=True, 
            max_length=4096 
        ).to(model.device)
        
        with torch.no_grad():
            outputs = model(**inputs)
            
            # 提取最后一个 Token 的 Logits
            next_token_logits = outputs.logits[0, -1, :]
            
            # 提取 " A", " B", " C", " D" 的得分
            score_A = next_token_logits[token_id_A].item()
            score_B = next_token_logits[token_id_B].item()
            score_C = next_token_logits[token_id_C].item()
            score_D = next_token_logits[token_id_D].item()
            
            scores = [score_A, score_B, score_C, score_D]
            
            # Argmax 选取最高概率
            pred_idx = scores.index(max(scores))
            pred_letter = idx_to_letter[pred_idx]
            
            if pred_letter == gt_letter:
                correct_count += 1

    accuracy = correct_count / total_samples
    print("\n" + "="*55)
    print(f" 🏆 STRICT MMLU LoRA Results (Exit Layer: {args.exit_layer if args.exit_layer > 0 else 32})")
    print("="*55)
    print(f"Base Model   : {args.base_model}")
    print(f"LoRA Adapter : {args.adapter_path}")
    print(f"Total Tested : {total_samples}")
    print(f"Correct      : {correct_count}")
    print(f"Accuracy     : {accuracy:.2%}")
    print("="*55 + "\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model", type=str, default=os.getenv("BASE_MODEL_PATH", "meta-llama/Llama-3.1-8B"))
    parser.add_argument("--adapter_path", type=str, default=os.getenv("ADAPTER_PATH", "models/llm/config_1/epoch_10")) 
    parser.add_argument("--data_path", type=str, default=os.getenv("DATA_PATH", "data/raw/mmlu/json/test.json"))
    parser.add_argument("--max_samples", type=int, default=-1)
    
    # 🌟 新增参数：指定提前退出的层数
    parser.add_argument("--exit_layer", type=int, default=0, help="Specify the layer index to exit from (e.g., 24). Set to 0 to use the full model.")
    
    args = parser.parse_args()
    main(args)