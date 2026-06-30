
import argparse
import json
import os
import torch
import sys
import time
import threading
from tqdm import tqdm
import transformers
from transformers import AutoTokenizer

try:
    import pynvml
    HAS_NVML = True
except ImportError:
    HAS_NVML = False
    print("[WARNING] pynvml not installed. Energy consumption will not be recorded. Run: pip install pynvml")

current_file_path = os.path.abspath(__file__)
inference_dir = os.path.dirname(current_file_path)
src_dir = os.path.dirname(inference_dir)
scienceqa_dir = os.path.dirname(src_dir)
experiments_root = os.path.abspath(os.path.join(scienceqa_dir, "../.."))

if experiments_root not in sys.path:
    sys.path.insert(0, experiments_root)
if scienceqa_dir not in sys.path:
    sys.path.insert(0, scienceqa_dir)

from configs.prompter import Prompter
from src.Inference.inference_utils import load_and_truncate_model, parse_scienceqa_answer
from src.FineTune.utils import set_seed

class ResourceProfiler:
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

def main():
    parser = argparse.ArgumentParser(description='RouteLLM Inference')
    parser.add_argument('--test_dataset', type=str, default=os.getenv("TEST_DATASET", "data/raw/scienceqa/scienceq_test.json"))
    parser.add_argument('--base_model', type=str, required=True)
    parser.add_argument('--lora_weights', type=str, default="")
    parser.add_argument('--save_dir', type=str, required=True)
    parser.add_argument('--save_name', type=str, default=None)
    parser.add_argument('--batch_size', type=int, default=1) 
    parser.add_argument('--exit_layer', type=int, default=None)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    set_seed(42)
    
    if HAS_NVML and device == "cuda":
        pynvml.nvmlInit()
    
    os.makedirs(args.save_dir, exist_ok=True)
    layer_key = str(args.exit_layer) if args.exit_layer else "Full"
    
    if args.save_name:
        save_path = os.path.join(args.save_dir, args.save_name)
    else:
        save_path = os.path.join(args.save_dir, f"result_L{layer_key}.json")

    print(f"\n=== Configuration (Final Prod Mode) ===")
    print(f"Base Model: {args.base_model}")
    print(f"Batch Size: {args.batch_size}")
    print(f"Exit Layer: {layer_key}")
    print(f"=======================================\n")

    print("[1/4] Loading Tokenizer...")
    # 修改点 1：移除 LLaMA-2 专用的 use_fast=False 限制，增加 clean_up_tokenization_spaces=False
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, padding_side='left', clean_up_tokenization_spaces=False)
    
    # 修改点 2：更安全的 PAD 对齐逻辑，移除硬编码 32000 的判断
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    print("[2/4] Loading Model...")
    model = load_and_truncate_model(args.base_model, args.lora_weights, device, exit_layer=args.exit_layer)
    model.config.pad_token_id = tokenizer.pad_token_id
    emb_size = model.get_input_embeddings().weight.shape[0]

    data = json.load(open(args.test_dataset))
    prompter = Prompter(template_name="alpaca")
    model.eval()
    
    samples_data_list = []
    correct = 0
    
    print(f"[3/4] Starting Inference on {len(data)} samples...")
    
    for start_idx in tqdm(range(0, len(data), args.batch_size)):
        end_idx = min(start_idx + args.batch_size, len(data))
        batch = data[start_idx:end_idx]
        current_batch_size = len(batch)
        
        prompts = [prompter.generate_prompt(ex.get('instruction', ''), ex.get('input', '')) for ex in batch]
        answers = [str(ex["answer"]) for ex in batch]
        
        inputs = tokenizer(prompts, padding=True, return_tensors="pt")
        input_ids = inputs["input_ids"]
        attention_mask = inputs["attention_mask"]
        input_len = input_ids.shape[1] 
        
        if input_ids.max().item() >= emb_size:
            input_ids[input_ids >= emb_size] = 0

        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)

        with torch.no_grad():
            with ResourceProfiler(use_cuda=(device=="cuda")) as prof:
                gen_out = model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=128,
                    eos_token_id=tokenizer.eos_token_id,
                    pad_token_id=tokenizer.pad_token_id, 
                    return_dict_in_generate=True,
                    output_scores=True, 
                    use_cache=True,
                    do_sample=False
                )
        
        decoded_strs = tokenizer.batch_decode(gen_out.sequences, skip_special_tokens=True)
        
        batch_duration = prof.duration
        batch_energy = prof.energy_joules
        batch_vram_gb = prof.peak_vram_mb / 1024.0
        
        for i, raw_output in enumerate(decoded_strs):
            pred_label, extracted_text = parse_scienceqa_answer(raw_output, prompter)
            truth_label = answers[i]
            is_correct = (str(pred_label) == str(truth_label))
            
            if is_correct:
                correct += 1
                
            sample_latency = batch_duration / current_batch_size
            sample_energy = batch_energy / current_batch_size
            
            generated_tokens = gen_out.sequences[i][input_len:]
            num_new_tokens = (generated_tokens != tokenizer.pad_token_id).sum().item()
            num_new_tokens = max(1, num_new_tokens) 
            
            token_probs = []
            
            for step, step_logits in enumerate(gen_out.scores):
                if step >= len(generated_tokens): break 
                probs = torch.softmax(step_logits[i], dim=-1)
                generated_token_id = generated_tokens[step]
                
                if generated_token_id >= probs.shape[-1]:
                     prob_val = 0.0
                else:
                     prob_val = probs[generated_token_id].item()
                     
                token_probs.append(prob_val)
            
            sample_confidence = 0.0001
            
            if pred_label and str(pred_label).strip().upper() in ['A', 'B', 'C', 'D', 'E', 'F']:
                target_label = str(pred_label).strip().upper()
                
                for step_idx in range(len(token_probs) - 1, -1, -1):
                    tk_id = generated_tokens[step_idx]
                    tk_prob = token_probs[step_idx]
                    tk_str = tokenizer.decode([tk_id])
                    clean_tk = tk_str.strip().upper()
                    
                    if target_label in clean_tk and len(clean_tk) <= 3:
                        sample_confidence = tk_prob
                        break 

            sample_time_per_token = sample_latency / num_new_tokens
            tps = num_new_tokens / sample_latency if sample_latency > 0 else 0
            joules_per_token = sample_energy / num_new_tokens if num_new_tokens > 0 else 0
            
            sample_dict = {
                "instruction": batch[i].get("instruction", ""),
                "input": batch[i].get("input", ""),
                "output": batch[i].get("output", ""),  
                "model_outputs": {
                    layer_key: extracted_text
                },
                "metrics": {
                    layer_key: {
                        "is_correct": is_correct,
                        "pred_label": pred_label,
                        "confidence": round(sample_confidence, 6),
                        "latency_sec": round(sample_latency, 4),
                        "prompt_tokens": input_len,
                        "completion_tokens": num_new_tokens,
                        "tps": round(tps, 2),
                        "ms_per_token": round(sample_time_per_token * 1000, 2),
                        "max_mem_gb": round(batch_vram_gb, 4),
                        "energy_joules": round(sample_energy, 4),
                        "joules_per_token": round(joules_per_token, 4)
                    }
                }
            }
            
            samples_data_list.append(sample_dict)
                
        if end_idx % 100 == 0:
             _save_results(save_path, correct, len(samples_data_list), samples_data_list)

    final_acc = _save_results(save_path, correct, len(samples_data_list), samples_data_list)
    print(f"\n[4/4] Finished. Accuracy: {final_acc:.2f}%")
    
    if HAS_NVML and device == "cuda":
        pynvml.nvmlShutdown()

def _save_results(path, correct, total_len, samples_list):
    if total_len == 0: return 0.0
    acc = (correct / total_len) * 100
    
    data = {
        'acc': acc, 
        'correct': correct, 
        'len': total_len,
        'samples': samples_list
    }
    
    with open(path, 'w') as f:
        json.dump(data, f, indent=4, ensure_ascii=False)
    
    return acc

if __name__ == "__main__":
    main()