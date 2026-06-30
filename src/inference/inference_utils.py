import torch
import re
import sys
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoConfig


def load_and_truncate_model(base_model_path, lora_weights_path, device, exit_layer=None):
    print(f"Loading base model from {base_model_path}...")
    config = AutoConfig.from_pretrained(base_model_path)

    if device == "cuda":
        model = AutoModelForCausalLM.from_pretrained(
            base_model_path,
            config=config,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            base_model_path,
            config=config,
            device_map={"": device},
            low_cpu_mem_usage=True
        )

    if lora_weights_path and lora_weights_path.strip():
        print(f"Loading LoRA adapters from {lora_weights_path}...")
        try:
            model = PeftModel.from_pretrained(
                model,
                lora_weights_path,
                torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
            )
        except Exception as e:
            print(f"Error loading LoRA: {e}")
            raise e
    else:
        print("[INFO] No LoRA weights provided. Using Base Model only.")

    total_layers = config.num_hidden_layers
    if exit_layer is not None and exit_layer < total_layers:
        print(f"\n[TRUNCATION] Applying Early Exit at Layer {exit_layer}...")
        _truncate_layers(model, exit_layer, device)
    else:
        print(f"[INFO] Using Full Model ({total_layers} layers).")

    if model.config.pad_token_id is None:
        model.config.pad_token_id = model.config.eos_token_id

    if torch.__version__ >= "2" and sys.platform != "win32":
        try:
            model = torch.compile(model)
        except Exception as e:
            print(f"Warning: torch.compile failed: {e}")

    return model


def _truncate_layers(model, keep_layers, device):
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
            raise AttributeError("Could not locate .layers attribute in model structure.")

        original_count = len(layers_obj)

        target_module.layers = torch.nn.ModuleList(layers_obj[:keep_layers])
        model.config.num_hidden_layers = keep_layers

        if hasattr(model, "peft_config"):
            print("Cleaning PeftModel config for truncated layers...")
            for adapter_name in model.peft_config.keys():
                if hasattr(model.peft_config[adapter_name], "target_modules"):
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
    pattern = re.compile(r"The answer is ([A-Z]).")
    res = pattern.findall(response)

    if len(res) == 1:
        return res[0], response
    else:
        return "FAILED", response
