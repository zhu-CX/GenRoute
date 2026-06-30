#!/usr/bin/env python3
"""
LLM Judge 评测脚本（本地 vLLM 版 · 批量评测）
以测试集 ground truth 为参考，评测各出口层的输出质量。
支持批量评测（一次评测 4 个出口层），降低 API 调用次数。
"""

import json
import os
import argparse
import yaml
from tqdm import tqdm
from openai import OpenAI


def parse_judge_response(content: str) -> dict:
    if not content:
        return None
    content = content.strip()
    if content.startswith("```"):
        content = content.replace("```json", "").replace("```", "").strip()
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        import re
        match = re.search(r'\{.*\}', content, re.DOTALL)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                pass
    return None


class LLMJudge:
    def __init__(self, config_path):
        api_key = os.getenv("LLM_API_KEY", "EMPTY")
        base_url = os.getenv("LLM_BASE_URL", "http://localhost:8000/v1")
        
        print(f"🔌 连接 LLM 服务: {base_url}")
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        
        self.config = self._load_yaml(config_path)
        self.model_name = self.config["model_config"]["default_model"]
        self.temperature = self.config["model_config"]["temperature"]
        self.system_prompt = self.config["system_prompt"]
        self.batch_user_template = self.config["batch_user_prompt_template"]

    def _load_yaml(self, path):
        with open(path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)

    def evaluate_batch(self, task):
        """一次评测 4 个出口层"""
        try:
            prompt = self.batch_user_template.format(
                instruction=task["instruction"],
                input=task["input"] or "N/A",
                ground_truth=task["ground_truth"],
                cand_14=task["candidates"].get("14", "N/A"),
                cand_20=task["candidates"].get("20", "N/A"),
                cand_26=task["candidates"].get("26", "N/A"),
                cand_32=task["candidates"].get("32", "N/A")
            )
        except KeyError as e:
            print(f"\n[⚠️ Template Error] Missing: {e}")
            return None

        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": prompt}
                ],
                temperature=self.temperature,
                response_format={"type": "json_object"},
                timeout=120
            )
            
            content = response.choices[0].message.content
            result = parse_judge_response(content)
            
            if result and isinstance(result, dict):
                # 验证返回格式
                valid = True
                for layer in ["14", "20", "26", "32"]:
                    if layer not in result or "score" not in result[layer]:
                        valid = False
                        break
                if valid:
                    return result
            return None
        except Exception as e:
            print(f"\n[⚠️ API Error] {e}")
            return None


def filter_pending_batch_tasks(data, eval_layers):
    """按样本分组，每个任务包含多个出口层"""
    samples = data.get("samples", [])
    pending = []
    
    for idx, item in enumerate(samples):
        ground_truth = item.get("ground_truth", "")
        if not ground_truth:
            continue
        
        # 检查是否有未评测的层
        has_pending = False
        for layer in eval_layers:
            layer_str = str(layer)
            analysis = item.get("quality_analysis", {}).get(layer_str, {})
            score = analysis.get("llm_score")
            if not (isinstance(score, int) and 0 <= score <= 10):
                has_pending = True
                break
        
        if not has_pending:
            continue
        
        # 收集所有出口层的候选答案
        candidates = {}
        for layer in eval_layers:
            layer_str = str(layer)
            cand = item.get("model_outputs", {}).get(layer_str, "")
            candidates[layer_str] = cand if cand else "N/A"
        
        pending.append({
            "task_id": f"item_{idx}",
            "item_idx": idx,
            "instruction": item.get("instruction", ""),
            "input": item.get("input", ""),
            "ground_truth": ground_truth,
            "candidates": candidates,
            "eval_layers": [str(l) for l in eval_layers]
        })
    
    return pending


def main(args):
    print(f"🚀 初始化 LLM 裁判程序（本地版 · 批量评测）...")
    print(f"📂 数据文件: {args.input_file}")
    print(f"📊 评测层: {args.eval_layers}")
    print(f"🎯 参考: 测试集 Ground Truth")
    
    with open(args.input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    eval_layers = [str(l) for l in args.eval_layers]
    
    judge = LLMJudge(args.config_path)
    pending = filter_pending_batch_tasks(data, args.eval_layers)
    
    if not pending:
        print("✅ 无待处理任务，退出。")
        return
    
    processed = 0
    total_layers = 0
    
    pbar = tqdm(pending, desc="🔍 LLM Judge 批量评测")
    
    for task in pbar:
        result = judge.evaluate_batch(task)
        
        if result:
            idx = task["item_idx"]
            if "quality_analysis" not in data["samples"][idx]:
                data["samples"][idx]["quality_analysis"] = {}
            
            for layer_str in task["eval_layers"]:
                if layer_str in result:
                    layer_result = result[layer_str]
                    if layer_str not in data["samples"][idx]["quality_analysis"]:
                        data["samples"][idx]["quality_analysis"][layer_str] = {}
                    data["samples"][idx]["quality_analysis"][layer_str]["llm_score"] = layer_result.get("score", -1)
                    data["samples"][idx]["quality_analysis"][layer_str]["llm_reason"] = layer_result.get("reason", "N/A")
                    total_layers += 1
        
        processed += 1
        pbar.set_postfix({"样本": processed, "层": total_layers})
        
        if processed % args.save_interval == 0:
            with open(args.input_file, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=4, ensure_ascii=False)
    
    with open(args.input_file, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=4, ensure_ascii=False)
    
    print(f"\n🎉 完成！评测 {processed} 样本，共 {total_layers} 层")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_file", type=str, required=True)
    parser.add_argument("--config_path", type=str, required=True)
    parser.add_argument("--eval_layers", type=int, nargs="+", default=[14, 20, 26, 32], help="评测层列表")
    parser.add_argument("--save_interval", type=int, default=50)
    args = parser.parse_args()
    main(args)
