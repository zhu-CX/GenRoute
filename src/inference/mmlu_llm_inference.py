
import argparse
import json
import os
import torch
import sys
import time
import threading
from tqdm import tqdm

# ================= 硬件探针依赖 =================
try:
    import pynvml
    HAS_NVML = True
except ImportError:
    HAS_NVML = False
    print("[WARNING] pynvml not installed. Energy consumption will not be recorded.")

# ================= 路径注入 =================
current_file_path = os.path.abspath(__file__) 
code_dir = os.path.dirname(current_file_path)         
inference_dir = os.path.dirname(code_dir)             
src_dir = os.path.dirname(inference_dir)              
mmlu_root = os.path.dirname(src_dir)                  
experiments_root = os.path.dirname(mmlu_root)         

if experiments_root not in sys.path:
    sys.path.insert(0, experiments_root)
if mmlu_root not in sys.path:
    sys.path.insert(0, mmlu_root)
# ===========================================

from transformers import AutoTokenizer
from configs.prompter import Prompter
from inference_utils import load_and_truncate_model
from src.FineTune.utils import set_seed

# ================= 硬件分析器定义 =================
class ResourceProfiler:
    """高精度硬件状态记录器 (调用底层 NVML)"""
    def __init__(self, device_id=0, use_cuda=True):
        self.use_cuda = use_cuda and torch.cuda.is_available()
        self.has_nvml = HAS_NVML and self.use_cuda
        self.device_id = device_id
        self.power_readings = []
        self.running = False

    def _poll_power(self):
        if not self.has_nvml: return
        handle = pynvml.nvmlDeviceGetHandleByIndex(self.device_id)
        while self.running:
            power_w = pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0
            self.power_readings.append(power_w)
            time.sleep(0.01)

    def __enter__(self):
        self.power_readings = []
        if self.use_cuda:
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()  
        
        if self.has_nvml:
            self.running = True
            self.thread = threading.Thread(target=self._poll_power)
            self.thread.start()
            
        self.start_time = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.use_cuda:
            torch.cuda.synchronize()  
            
        self.end_time = time.perf_counter()
        self.duration = self.end_time - self.start_time
        
        if self.has_nvml:
            self.running = False
            self.thread.join()
            if self.power_readings:
                avg_power = sum(self.power_readings) / len(self.power_readings)
            else:
                handle = pynvml.nvmlDeviceGetHandleByIndex(self.device_id)
                avg_power = pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0
            self.energy_joules = avg_power * self.duration
        else:
            self.energy_joules = 0.0

        if self.use_cuda:
            self.peak_vram_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
        else:
            self.peak_vram_mb = 0.0

# ================= 辅助函数 =================
def prepare_mmlu_prompt(item, prompter):
    """
    🌟 核心修正 1：严格复刻微调时的输入构建逻辑，确保模型认知不对齐而崩塌
    """
    # 1. 动态学科注入
    subject = item.get("subject", "general knowledge")
    clean_subject = subject.replace("_", " ")
    mapped_instruction = f"The following is a multiple-choice question about {clean_subject}."
    
    # 2. 选项与题干拼接 (严格不带尾部换行)
    question = item["question"]
    choices = item["choices"]
    mapped_input = (
        f"Question: {question}\n"
        f"Options:\n"
        f"A. {choices[0]}\n"
        f"B. {choices[1]}\n"
        f"C. {choices[2]}\n"
        f"D. {choices[3]}"
    )
    
    # 3. 使用 Prompter 生成，自动应用 {instruction}\n\n{input}\nAnswer: 模板
    return prompter.generate_prompt(mapped_instruction, mapped_input)

def _save_results(path, correct, total, results_list, layer):
    if total == 0: return 0.0
    acc = (correct / total) * 100
    data = {
        'layer': layer,
        'accuracy': acc, 
        'correct_count': correct, 
        'total_samples': total,
        'results': results_list
    }
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    return acc

# ================= 主推理逻辑 =================
def main():
    parser = argparse.ArgumentParser(description='RouteLLM Single Layer Inference with Profiling')
    parser.add_argument('--test_dataset', type=str, required=True)
    parser.add_argument('--base_model', type=str, required=True)
    parser.add_argument('--lora_weights', type=str, default="")
    parser.add_argument('--save_dir', type=str, required=True)
    parser.add_argument('--save_name', type=str, required=True)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--exit_layer', type=int, required=True)
    
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    set_seed(42)
    
    # 初始化 NVML 环境
    if HAS_NVML and device == "cuda":
        pynvml.nvmlInit()
    
    if not os.path.exists(args.save_dir):
        os.makedirs(args.save_dir)
    
    save_path = os.path.join(args.save_dir, args.save_name)

    print(f"\n=== Configuration ===")
    print(f"Base Model: {args.base_model}")
    print(f"Target Layer: {args.exit_layer}")
    print(f"Batch Size: {args.batch_size}")
    print(f"=====================\n")

    print("[1/4] Loading Tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, padding_side='left')
    if tokenizer.pad_token is None or tokenizer.pad_token_id == 0:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    print(f"[2/4] Loading and Truncating Model at Layer {args.exit_layer}...")
    model = load_and_truncate_model(
        args.base_model, 
        args.lora_weights, 
        device, 
        exit_layer=args.exit_layer
    )
    model.config.pad_token_id = tokenizer.pad_token_id

    with open(args.test_dataset, 'r', encoding='utf-8') as f:
        raw_data = json.load(f)
        
    for idx, item in enumerate(raw_data):
        item['original_index'] = idx
        
    # 🌟 核心修正 2：改用微调时真实对应的 llama3_base_mmlu 模板
    prompter = Prompter(template_name="llama3_base_mmlu")
    
    # 🌟 核心修正 3：获取带有前导空格的正确 Token ID (防止置信度提取为 0.0)
    target_options_with_space = [" A", " B", " C", " D"]
    target_ids = [tokenizer.encode(opt, add_special_tokens=False)[-1] for opt in target_options_with_space]
    
    # 用于记录到 JSON 中的纯净选项标签
    options = ["A", "B", "C", "D"]
    idx_to_letter = {0: "A", 1: "B", 2: "C", 3: "D"}

    model.eval()
    results_list = []
    correct_count = 0
    
    print(f"[3/4] Starting Inference on {len(raw_data)} samples with Hardware Profiling...")
    
    for start_idx in tqdm(range(0, len(raw_data), args.batch_size)):
        end_idx = min(start_idx + args.batch_size, len(raw_data))
        batch = raw_data[start_idx:end_idx]
        current_batch_size = len(batch)
        
        prompts = [prepare_mmlu_prompt(ex, prompter) for ex in batch]
        answers = [idx_to_letter[ex["answer"]] for ex in batch]
        indices = [ex['original_index'] for ex in batch] 

        inputs = tokenizer(
            prompts, 
            padding=True, 
            truncation=True, 
            max_length=1024, 
            return_tensors="pt"
        )
        input_ids = inputs["input_ids"].to(model.device)
        attention_mask = inputs["attention_mask"].to(model.device)
        input_len = input_ids.shape[1]

        # 核心探针包裹前向传播
        with torch.no_grad():
            with ResourceProfiler(use_cuda=(device=="cuda")) as prof:
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        
        # 提取硬件状态数据，均摊至单个样本
        batch_duration = prof.duration
        batch_energy = prof.energy_joules
        batch_vram_gb = prof.peak_vram_mb / 1024.0
        
        sample_latency = batch_duration / current_batch_size
        sample_energy = batch_energy / current_batch_size
        
        # 获取最后一个 Token 的绝对概率分布
        final_token_logits = outputs.logits[:, -1, :] 
        full_vocab_probs = torch.softmax(final_token_logits, dim=-1).cpu()

        # 🌟 调试逻辑：仅在第一个 Batch 打印模型最倾向的前 3 个输出，以验证状态
        if start_idx == 0:
            print("\n🔍 [Debug] Checking actual top predictions for the first sample:")
            top_3_probs, top_3_indices = torch.topk(full_vocab_probs[0], 3)
            for rank in range(3):
                token_str = repr(tokenizer.decode([top_3_indices[rank].item()]))
                prob_val = top_3_probs[rank].item()
                print(f"   Top {rank+1}: Token {token_str} (ID: {top_3_indices[rank].item()}) - Prob: {prob_val:.4f}")
            print(f"   --> We are strictly looking for IDs: {target_ids}\n")
        
        # 获取选项候选池 (" A"," B"," C"," D") 中的相对预测结果
        batch_target_logits = final_token_logits[:, target_ids].cpu()
        pred_indices = torch.argmax(batch_target_logits, dim=-1).tolist()
        
        for i, pred_idx in enumerate(pred_indices):
            pred_label = options[pred_idx]
            truth_label = answers[i]
            is_correct = (pred_label == truth_label)
            
            if is_correct:
                correct_count += 1
                
            # 从全词表概率分布中提取目标选项的绝对置信度
            predicted_token_id = target_ids[pred_idx]
            confidence = full_vocab_probs[i, predicted_token_id].item()
            
            # 单 Token 极简预测，完成长度恒为 1
            completion_tokens = 1
            sample_time_per_token = sample_latency / completion_tokens
            tps = completion_tokens / sample_latency if sample_latency > 0 else 0
            joules_per_token = sample_energy / completion_tokens if completion_tokens > 0 else 0

            results_list.append({
                "sample_id": indices[i],
                "ground_truth": truth_label,
                "predicted": pred_label,
                "correct": is_correct,
                "metrics": {
                    "confidence": round(confidence, 6),
                    "latency_sec": round(sample_latency, 4),
                    "prompt_tokens": input_len,
                    "completion_tokens": completion_tokens,
                    "tps": round(tps, 2),
                    "ms_per_token": round(sample_time_per_token * 1000, 2),
                    "max_mem_gb": round(batch_vram_gb, 4),
                    "energy_joules": round(sample_energy, 4),
                    "joules_per_token": round(joules_per_token, 4)
                }
            })
            
        del inputs, input_ids, attention_mask, outputs, final_token_logits, batch_target_logits, full_vocab_probs
        
        if (start_idx // args.batch_size) % 10 == 0:
            torch.cuda.empty_cache()
            
        if end_idx % 200 == 0:
            _save_results(save_path, correct_count, len(results_list), results_list, args.exit_layer)

    final_acc = _save_results(save_path, correct_count, len(results_list), results_list, args.exit_layer)
    print(f"\n[4/4] Finished Layer {args.exit_layer}. Accuracy: {final_acc:.2f}%")
    
    if HAS_NVML and device == "cuda":
        pynvml.nvmlShutdown()

if __name__ == "__main__":
    main()