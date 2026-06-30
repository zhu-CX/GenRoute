
from datasets import load_from_disk, load_dataset, Dataset
import sys
import os
from typing import cast

# 获取当前脚本所在绝对路径:
current_dir = os.path.dirname(os.path.abspath(__file__))

# 向上回退 5 层到达 Experiments 目录 (多加了一个 "..")
experiments_root = os.path.abspath(os.path.join(current_dir, "../../../../.."))

# 将 Experiments 目录加入环境变量，优先插入到最前面
if experiments_root not in sys.path:
    sys.path.insert(0, experiments_root)

# 导入 configs 中的 Prompter
from configs.prompter import Prompter

def get_tokenizer_and_data(config_obj, tokenizer):
    """
    输入: 配置对象, Tokenizer
    输出: train_dataset, eval_dataset
    """
    # 1. 初始化 Prompt 模板工具
    prompter = Prompter(config_obj.PROMPT_TEMPLATE_NAME)

    # 确保截断方向正确
    if tokenizer.truncation_side != 'left':
        tokenizer.truncation_side = 'left'
    
    # 2. 定义分词函数
    def tokenize(prompt, add_eos_token=True):
        result = tokenizer(
            prompt,
            truncation=True,
            max_length=config_obj.CUTOFF_LEN,
            padding=False,
            return_tensors=None,
        )
        # 手动添加 EOS token (如果需要)
        if (result["input_ids"][-1] != tokenizer.eos_token_id and 
            len(result["input_ids"]) < config_obj.CUTOFF_LEN and add_eos_token):
            result["input_ids"].append(tokenizer.eos_token_id)
            result["attention_mask"].append(1)
        
        result["labels"] = result["input_ids"].copy()
        return result

    # 3. 定义数据预处理函数 (将 instruction/input/output 转换为 token id)
    def generate_and_tokenize_prompt(data_point):
        # 1. 提取原始字段
        question = data_point["question"]
        # 使用 .get 防止个别数据缺少 subject 字段报错，默认 fallback 为 general knowledge
        subject = data_point.get("subject", "general knowledge") 
        choices = data_point["choices"]
        ans_idx = data_point["answer"]
        
        # 2. 映射 Instruction 和 Input (动态插入学科名称，激活 Base 模型先验知识)
        clean_subject = subject.replace("_", " ")
        mapped_instruction = f"The following is a multiple-choice question about {clean_subject}."
        
        mapped_input = (
            f"Question: {question}\n"
            f"Options:\n"
            f"A. {choices[0]}\n"
            f"B. {choices[1]}\n"
            f"C. {choices[2]}\n"
            f"D. {choices[3]}"
        )
        
        # 3. 构建 Output (🌟 核心修改：退回单 Token 极简预测，仅输出 " A")
        idx_to_letter = {0: "A", 1: "B", 2: "C", 3: "D"}
        mapped_output = f" {idx_to_letter[ans_idx]}"

        # 4. 调用 Prompter 生成完整文本
        full_prompt = prompter.generate_prompt(
            mapped_instruction,
            mapped_input,
            mapped_output
        )
            
        # 5. Tokenize (保持 add_eos_token=False，维持纯净续写)
        tokenized_full_prompt = tokenize(full_prompt, add_eos_token=False)
        
        # 6. Mask 逻辑：严格屏蔽 Answer: 之前的部分，仅对 mapped_output 计算 Loss
        if not config_obj.TRAIN_ON_INPUTS:
            user_prompt = prompter.generate_prompt(
                mapped_instruction, 
                mapped_input
            )
            tokenized_user_prompt = tokenize(user_prompt, add_eos_token=False)
            user_prompt_len = len(tokenized_user_prompt["input_ids"])

            # 将除了 mapped_output 之外的所有前缀标签置为 -100
            tokenized_full_prompt["labels"] = [
                -100
            ] * user_prompt_len + tokenized_full_prompt["labels"][user_prompt_len:]
            
        return tokenized_full_prompt

    # --- 4. 加载数据 ---
    data_path = config_obj.DATA_PATH
    print(f"Loading dataset from: {data_path}")

    try:
        if data_path.endswith(".json") or data_path.endswith(".jsonl"):
            data = load_dataset("json", data_files=data_path)
        elif os.path.exists(data_path):
            try:
                data = load_from_disk(data_path)
            except:
                data = load_dataset(data_path)
        else:
            data = load_dataset(data_path)
    except Exception as e:
        print(f"Error loading dataset: {e}")
        raise e

    if 'train' in data:
        raw_train_data = cast(Dataset, data["train"])
    else:
        raw_train_data = cast(Dataset, data)
        
    print(f"Dataset loaded. Train Size: {len(raw_train_data)}")
    
    # --- 5. 数据集映射与 Tokenize ---
    train_data = raw_train_data.shuffle(seed=config_obj.SEED).map(
        generate_and_tokenize_prompt,
        num_proc=8
    )
    
    return train_data, None