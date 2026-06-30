
import sys
import os
from transformers import AutoTokenizer

# 导入你的配置
from config import Config

# 解决导包路径问题 (复用你 data_utils 中的逻辑)
current_dir = os.path.dirname(os.path.abspath(__file__))
experiments_root = os.path.abspath(os.path.join(current_dir, "../../../.."))
if experiments_root not in sys.path:
    sys.path.append(experiments_root)

from configs.prompter import Prompter

def main():
    print("=== 1. 加载 Tokenizer ===")
    tokenizer = AutoTokenizer.from_pretrained(Config.BASE_MODEL_PATH)
    
    # LLaMA-3.1 Tokenizer 安全设置
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.truncation_side = 'left'

    print("=== 2. 初始化 Prompter ===")
    prompter = Prompter(Config.PROMPT_TEMPLATE_NAME, tokenizer=tokenizer)
    print(f"当前使用的模板引擎 A (原生 Chat): {prompter.use_native_chat_template}")

    # 构造一个 ScienceQA 的模拟单条样本
    dummy_data = {
        "instruction": "Please choose the correct answer for the following question based on the context.",
        "input": "Question: What is the capital of France?\nOptions:\n(A) London\n(B) Paris\n(C) Berlin\n(D) Rome",
        "output": "(B) Paris"
    }

    print("\n=== 3. 生成的完整 Prompt (Full Prompt) ===")
    full_prompt = prompter.generate_prompt(
        dummy_data["instruction"], 
        dummy_data["input"], 
        dummy_data["output"]
    )
    print("--------------------------------------------------")
    print(full_prompt)
    print("--------------------------------------------------")

    print("\n=== 4. Tokenizer 编码测试 ===")
    # 模拟 data_utils.py 中的 tokenize 逻辑
    def tokenize(prompt, add_eos_token=True):
        result = tokenizer(
            prompt,
            truncation=True,
            max_length=Config.CUTOFF_LEN,
            padding=False,
            return_tensors=None,
        )
        if (result["input_ids"][-1] != tokenizer.eos_token_id and 
            len(result["input_ids"]) < Config.CUTOFF_LEN and add_eos_token):
            result["input_ids"].append(tokenizer.eos_token_id)
            result["attention_mask"].append(1)
        
        result["labels"] = result["input_ids"].copy()
        return result

    tokenized_full = tokenize(full_prompt)
    
    # 模拟不将 Input 纳入 Loss 计算的逻辑 (TRAIN_ON_INPUTS = False)
    if not Config.TRAIN_ON_INPUTS:
        user_prompt = prompter.generate_prompt(
            dummy_data["instruction"], dummy_data["input"]
        )
        tokenized_user = tokenize(user_prompt, add_eos_token=Config.ADD_EOS_TOKEN)
        user_prompt_len = len(tokenized_user["input_ids"])

        if Config.ADD_EOS_TOKEN:
            user_prompt_len -= 1

        tokenized_full["labels"] = [
            -100
        ] * user_prompt_len + tokenized_full["labels"][user_prompt_len:]

    print(f"Total Token Length: {len(tokenized_full['input_ids'])}")
    
    # 打印前 15 个和最后 15 个 Token 及其对应的 Label
    print("\n=== 5. Input IDs 与 Labels 对齐检查 (前 15 个 Token) ===")
    for tok_id, lab_id in zip(tokenized_full["input_ids"][:15], tokenized_full["labels"][:15]):
        decoded = tokenizer.decode([tok_id])
        print(f"ID: {tok_id:<8} | Label: {lab_id:<5} | Token: {repr(decoded)}")
        
    print("\n=== 6. Input IDs 与 Labels 对齐检查 (最后 15 个 Token) ===")
    for tok_id, lab_id in zip(tokenized_full["input_ids"][-15:], tokenized_full["labels"][-15:]):
        decoded = tokenizer.decode([tok_id])
        print(f"ID: {tok_id:<8} | Label: {lab_id:<5} | Token: {repr(decoded)}")

if __name__ == "__main__":
    main()