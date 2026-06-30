import json
import os.path as osp
from typing import Union

class Prompter(object):
    __slots__ = ("template", "tokenizer", "use_native_chat_template", "_verbose")

    def __init__(self, template_name: str = "", tokenizer=None, verbose: bool = False):
        self._verbose = verbose
        self.tokenizer = tokenizer
        self.template = None
        
        self.use_native_chat_template = (tokenizer is not None and not template_name)

        if not self.use_native_chat_template:
            if not template_name:
                template_name = "alpaca"
            base_path = osp.dirname(osp.abspath(__file__))
            file_name = osp.join(base_path, "templates", f"{template_name}.json")
            with open(file_name) as fp:
                self.template = json.load(fp)

    def generate_prompt(self, instruction: str, input: Union[None, str] = None, label: Union[None, str] = None) -> str:
        # 引擎 A：Qwen3 / Llama3 现代格式
        if self.use_native_chat_template:
            messages = [{"role": "system", "content": "You are a helpful assistant."}]
            user_content = f"{instruction}\n\n{input}" if input else instruction
            messages.append({"role": "user", "content": user_content})
            if label:
                messages.append({"role": "assistant", "content": label})

            return self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=not label
            )
        # 引擎 B：传统 Alpaca 拼接格式
        else:
            res = self.template["prompt_input"].format(instruction=instruction, input=input) if input else self.template["prompt_no_input"].format(instruction=instruction)
            return f"{res}{label}" if label else res

    def get_response(self, output: str) -> str:
        if self.use_native_chat_template:
            if "<|im_start|>assistant\n" in output:
                return output.split("<|im_start|>assistant\n")[1].replace("<|im_end|>", "").strip()
            return output.strip()
        else:
            split_str = self.template.get("response_split", "### Response:")
            return output.split(split_str)[1].strip() if split_str in output else output.strip()