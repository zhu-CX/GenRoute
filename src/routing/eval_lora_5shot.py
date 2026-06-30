
import os
import json
import torch
import argparse
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel  # 🌟 新增：导入 PEFT 库

def load_and_group_dev_data(dev_path):
    with open(dev_path, 'r', encoding='utf-8') as f:
        dev_data = json.load(f)
    
    dev_by_subject = {}
    for item in dev_data:
        subj = item.get("subject", "unknown")
        if subj not in dev_by_subject:
            dev_by_subject[subj] = []
        dev_by_subject[subj].append(item)
    return dev_by_subject

def format_subject(subject):
    return subject.replace("_", " ")

def build_mmlu_fewshot_prompt_lmeval(item, dev_by_subject, k=5):
    """【严格对齐 lm_eval】的 MMLU 纯文本 Prompt 格式"""
    subject = item.get("subject", "unknown")
    
    prompt = f"The following are multiple choice questions (with answers) about {format_subject(subject)}.\n\n"
    idx_to_letter = {0: "A", 1: "B", 2: "C", 3: "D"}
    
    shots = dev_by_subject.get(subject, [])[:k]
    for shot in shots:
        prompt += f"Question: {shot.get('question', '')}\n"
        choices = shot.get("choices", [])
        for i, c in enumerate(choices):
            if i < 4:
                prompt += f"{idx_to_letter[i]}. {c}\n"
        # 官方逻辑: Answer: 后面没有空格
        prompt += f"Answer: {idx_to_letter.get(shot.get('answer', -1), '')}\n\n"
        
    prompt += f"Question: {item.get('question', '')}\n"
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
        
    dev_by_subject = load_and_group_dev_data(args.dev_path)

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
    
    # 🌟 3. 加载并融合 LoRA 权重
    print(f"Loading LoRA Adapter from: {args.adapter_path}...")
    model = PeftModel.from_pretrained(model, args.adapter_path)
    model.eval()

    correct_count = 0
    total_samples = len(dataset)
    idx_to_letter = {0: "A", 1: "B", 2: "C", 3: "D"}

    print(f"🚀 Starting STRICT LoRA Evaluation (lm_eval loglik) - {total_samples} samples")

    for i in tqdm(range(total_samples), desc="Evaluating LoRA"):
        item = dataset[i]
        gt_idx = item.get("answer", -1)
        gt_letter = idx_to_letter.get(gt_idx, "")
        
        prompt = build_mmlu_fewshot_prompt_lmeval(item, dev_by_subject, k=5)
        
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
    print(" 🏆 STRICT MMLU LoRA Results (lm_eval loglik)")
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
    parser.add_argument("--adapter_path", type=str, default=os.getenv("ADAPTER_PATH", "models/llm/config_1/epoch_10"))  # 🌟 新增必填参数
    parser.add_argument("--data_path", type=str, default=os.getenv("DATA_PATH", "data/raw/mmlu/json/test.json"))
    parser.add_argument("--dev_path", type=str, default=os.getenv("DEV_PATH", "data/raw/mmlu/json/dev.json"))
    parser.add_argument("--max_samples", type=int, default=-1)
    args = parser.parse_args()
    main(args)