from datasets import load_from_disk, load_dataset, Dataset
import sys
import os
from typing import cast

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

from src.configs.prompter import Prompter


def get_tokenizer_and_data(config_obj, tokenizer):
    prompter = Prompter(config_obj.PROMPT_TEMPLATE_NAME)

    if tokenizer.truncation_side != "left":
        tokenizer.truncation_side = "left"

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

    data = load_from_disk(config_obj.DATA_PATH)
    print(f"Dataset loaded from {config_obj.DATA_PATH}, Size: {len(data['train'])}")

    train_data = data["train"].shuffle().map(generate_and_tokenize_prompt)

    return train_data, None
