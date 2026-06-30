
from datasets import load_from_disk, load_dataset, Dataset
import sys
import os
from typing import cast

# =================================================================
#  修复：健壮的路径注入逻辑 (彻底解耦硬编码的 "../")
# =================================================================
# 当前路径: .../Experiments/LlaMA3.1-8B/ScienceQA/src/Baseline/LoRA_FT
current_dir = os.path.dirname(os.path.abspath(__file__))

# 逐级向上解析父目录
baseline_dir = os.path.dirname(current_dir)      # -> Baseline
src_dir = os.path.dirname(baseline_dir)          # -> src
scienceqa_dir = os.path.dirname(src_dir)         # -> ScienceQA
llama_dir = os.path.dirname(scienceqa_dir)       # -> LlaMA3.1-8B
experiments_root = os.path.dirname(llama_dir)    # -> Experiments

# 将涉及模块导入的核心目录加入环境变量
if experiments_root not in sys.path:
    sys.path.insert(0, experiments_root)
if scienceqa_dir not in sys.path:
    sys.path.insert(0, scienceqa_dir)

# 导入 configs 中的 Prompter
from configs.prompter import Prompter

# =================================================================

def get_tokenizer_and_data(config_obj, tokenizer):
    """
    输入: 配置对象, Tokenizer
    输出: train_dataset, eval_dataset
    """
    prompter = Prompter(config_obj.PROMPT_TEMPLATE_NAME)

    if tokenizer.truncation_side != 'left':
        tokenizer.truncation_side = 'left'
    
    def tokenize(prompt, add_eos_token=True):
        result = tokenizer(
            prompt,
            truncation=True,
            max_length=config_obj.CUTOFF_LEN,
            padding=False,
            return_tensors=None,
        )
        if (result["input_ids"][-1] != tokenizer.eos_token_id and 
            len(result["input_ids"]) < config_obj.CUTOFF_LEN and add_eos_token):
            result["input_ids"].append(tokenizer.eos_token_id)
            result["attention_mask"].append(1)
        
        result["labels"] = result["input_ids"].copy()
        return result

    def generate_and_tokenize_prompt(data_point):
        full_prompt = prompter.generate_prompt(
            data_point["instruction"],
            data_point["input"],
            data_point["output"],
        )
        tokenized_full_prompt = tokenize(full_prompt)
        
        if not config_obj.TRAIN_ON_INPUTS:
            user_prompt = prompter.generate_prompt(
                data_point["instruction"], data_point["input"]
            )
            tokenized_user_prompt = tokenize(user_prompt, add_eos_token=config_obj.ADD_EOS_TOKEN)
            user_prompt_len = len(tokenized_user_prompt["input_ids"])

            if config_obj.ADD_EOS_TOKEN:
                user_prompt_len -= 1

            tokenized_full_prompt["labels"] = [
                -100
            ] * user_prompt_len + tokenized_full_prompt["labels"][user_prompt_len:]
            
        return tokenized_full_prompt

    # 加载数据
    data = load_from_disk(config_obj.DATA_PATH)
    print(f"Dataset loaded from {config_obj.DATA_PATH}, Size: {len(data['train'])}")
    
    train_data = data["train"].shuffle().map(generate_and_tokenize_prompt)
    # train_data = data["train"].select(range(20)).map(generate_and_tokenize_prompt)  # 仅使用前 n 个样本进行快速测试
    
    return train_data, None