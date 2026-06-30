
import torch
import re
import sys
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoConfig, BitsAndBytesConfig

def load_and_truncate_model(base_model_path, lora_weights_path, device, exit_layer=None):
    """
    加载模型并根据 exit_layer 执行截断手术
    支持 8-bit 量化与双卡自动分片 (Pipeline Parallelism)
    """
    print(f"Loading base model from {base_model_path}...")
    config = AutoConfig.from_pretrained(base_model_path)
    
    # 1. 配置 8-bit 量化
    quantization_config = BitsAndBytesConfig(load_in_8bit=True)
    
    # 2. 加载基础模型
    # 强制使用 device_map="auto" 让 Accelerate 自动计算双卡显存并切片
    # 保留 torch_dtype=torch.bfloat16，确保未量化的层（如 lm_head）使用半精度以节省显存
    model = AutoModelForCausalLM.from_pretrained(
        base_model_path,
        config=config,
        quantization_config=quantization_config,
        torch_dtype=torch.bfloat16,
        device_map="auto" 
    )

    # 3. 加载 LoRA
    if lora_weights_path and lora_weights_path.strip():
        print(f"Loading LoRA adapters from {lora_weights_path}...")
        try:
            model = PeftModel.from_pretrained(
                model,
                lora_weights_path,
                torch_dtype=torch.bfloat16
            )
        except Exception as e:
            print(f"Error loading LoRA: {e}")
            raise e
    else:
        print("[INFO] No LoRA weights provided. Using Base Model only.")

    # 4. 执行物理截断逻辑
    total_layers = config.num_hidden_layers
    if exit_layer is not None and exit_layer < total_layers:
        print(f"\n[TRUNCATION] Applying Early Exit at Layer {exit_layer}...")
        _truncate_layers(model, exit_layer, device)
    else:
        print(f"\n[INFO] Using Full Model ({total_layers} layers).")

    # 5. 设置 Token IDs 对齐
    if model.config.pad_token_id is None or model.config.pad_token_id == 0:
        model.config.pad_token_id = model.config.eos_token_id
            
    return model

def _truncate_layers(model, keep_layers, device):
    """
    [内部函数] 物理移除模型后半部分的层，并清理 LoRA 配置
    """
    try:
        candidates = [
            model, 
            getattr(model, "model", None), 
            getattr(getattr(model, "base_model", None), "model", None), 
            getattr(getattr(getattr(model, "base_model", None), "model", None), "model", None) 
        ]
        
        layers_obj = None
        target_module = None
        
        for candidate in candidates:
            if candidate is not None and hasattr(candidate, "layers"):
                layers_obj = candidate.layers
                target_module = candidate
                break 
        
        if layers_obj is None:
            raise AttributeError("Could not locate '.layers' attribute in model structure.")

        original_count = len(layers_obj)

        target_module.layers = torch.nn.ModuleList(layers_obj[:keep_layers])
        model.config.num_hidden_layers = keep_layers
        
        if hasattr(model, "peft_config"):
            print("Cleaning PeftModel config for truncated layers...")
            for adapter_name in model.peft_config.keys():
                if hasattr(model.peft_config[adapter_name], 'target_modules'):
                    original_modules = model.peft_config[adapter_name].target_modules
                    new_modules = [
                        m for m in original_modules
                        if "lm_head" in m or any(f"layers.{i}." in m for i in range(keep_layers))
                    ]
                    model.peft_config[adapter_name].target_modules = new_modules
        
        print(f"Model truncated successfully: {original_count} -> {len(target_module.layers)} layers")
        
    except Exception as e:
        print(f"Error during truncation: {e}")
        import traceback
        traceback.print_exc()
        print("CRITICAL WARNING: Truncation failed, running with full model!")

def parse_scienceqa_answer(output_text, prompter):
    response = prompter.get_response(output_text)
    pattern = re.compile(r'The answer is ([A-Z]).')
    res = pattern.findall(response)
    
    if len(res) == 1:
        return res[0], response
    else:
        return "FAILED", response