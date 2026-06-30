#!/usr/bin/env python3
"""
LLM Judge 评测脚本（API 版 · 并发 · 批量评测）
以测试集 ground truth 为参考，使用 DashScope Qwen API 评测各出口层的输出质量。
支持批量评测（一次评测 4 个出口层），大幅降低 token 消耗。
"""

import json
import os
import re
import time
import yaml
import logging
import argparse
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from openai import OpenAI, RateLimitError
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def parse_judge_response(content: str) -> dict:
    if not content:
        return None
    content = content.strip()
    content = re.sub(r'^```(?:json)?\s*', '', content)
    content = re.sub(r'\s*```$', '', content).strip()
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        match = re.search(r'\{.*\}', content, re.DOTALL)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                pass
    return None


class ConcurrentBatchJudge:
    def __init__(self, api_key, base_url, model, config, max_concurrency=10, stop_event=None):
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.model = model
        self.max_concurrency = max_concurrency
        self.stop_event = stop_event
        mc = config.get("model_config", {})
        self.temperature = mc.get("temperature", 0.0)
        self.max_tokens = mc.get("max_tokens", 512)
        self.system_prompt = config["system_prompt"]
        self.batch_user_template = config["batch_user_prompt_template"]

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
            return {"error": f"Template missing: {e}"}

        for attempt in range(3):
            if self.stop_event and self.stop_event.is_set():
                return {"error": "Circuit Breaker"}
            try:
                resp = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": self.system_prompt},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                    response_format={"type": "json_object"},
                    timeout=120
                )
                result = parse_judge_response(resp.choices[0].message.content)
                if result and isinstance(result, dict):
                    # 验证返回格式
                    valid = True
                    for layer in ["14", "20", "26", "32"]:
                        if layer not in result or "score" not in result[layer]:
                            valid = False
                            break
                    if valid:
                        return result
                # 如果格式不对，重试
                if attempt < 2:
                    time.sleep(1)
                    continue
                return {"error": f"Invalid response format: {str(result)[:100]}"}
            except RateLimitError:
                wait = (2 ** attempt) * 5
                logger.warning(f"[429 限流] 等待 {wait}s 重试 ({attempt+1}/3)")
                time.sleep(wait)
            except Exception as e:
                status_code = getattr(e, 'status_code', None)
                err_msg = str(e).lower()
                is_quota_error = (
                    status_code in (402, 403) or
                    any(kw in err_msg for kw in ["insufficient", "balance", "payment", "quota", "欠费", "余额不足", "额度耗尽"])
                )
                if is_quota_error:
                    logger.critical("🚨 触发熔断：API 额度/余额已耗尽")
                    if self.stop_event:
                        self.stop_event.set()
                    return {"error": "Quota Exceeded"}
                if attempt < 2:
                    time.sleep(2)
                else:
                    return {"error": f"API Error: {str(e)[:60]}"}
        return {"error": "Max retries exceeded"}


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
    
    logger.info(f"🔍 筛选结果: {len(pending)} 条待评判样本（每条包含 {len(eval_layers)} 个出口层）")
    return pending


def save_checkpoint(data, path):
    tmp = path + ".tmp"
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=4, ensure_ascii=False)
    os.replace(tmp, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_file", type=str, required=True)
    parser.add_argument("--config_path", type=str, required=True)
    parser.add_argument("--eval_layers", type=int, nargs="+", default=[14, 20, 26, 32])
    parser.add_argument("--max_concurrency", type=int, default=10)
    parser.add_argument("--save_interval", type=int, default=50)
    args = parser.parse_args()

    with open(args.config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    with open(args.input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)

    api_key = os.getenv("LLM_API_KEY") or os.getenv("DASHSCOPE_API_KEY")
    base_url = os.getenv("LLM_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
    if not api_key:
        raise ValueError("请设置 LLM_API_KEY 或 DASHSCOPE_API_KEY")

    stop_event = threading.Event()
    data_lock = threading.Lock()

    model = config["model_config"]["default_model"]
    judge = ConcurrentBatchJudge(api_key, base_url, model, config, args.max_concurrency, stop_event)
    pending = filter_pending_batch_tasks(data, args.eval_layers)
    
    if not pending:
        logger.info("✅ 无待处理任务，退出。")
        return

    processed = 0
    total_layers = 0
    logger.info(f"🚀 开始批量评判，共 {len(pending)} 条样本...")
    
    with ThreadPoolExecutor(max_workers=args.max_concurrency) as executor:
        future_to_task = {executor.submit(judge.evaluate_batch, t): t for t in pending}
        for future in tqdm(as_completed(future_to_task), total=len(future_to_task), desc="🚀 评判进度"):
            if stop_event.is_set():
                logger.warning("⚠️ 收到停止信号，终止后续处理...")
                break
            task = future_to_task[future]
            try:
                result = future.result()
            except Exception:
                continue

            if result and result.get("error") == "Quota Exceeded":
                stop_event.set()
                logger.warning("🛑 额度已耗尽，安全退出。")
                break

            with data_lock:
                idx = task["item_idx"]
                if "quality_analysis" not in data["samples"][idx]:
                    data["samples"][idx]["quality_analysis"] = {}
                
                # 解析每层的评分
                if result and not result.get("error"):
                    for layer_str in task["eval_layers"]:
                        if layer_str in result:
                            layer_result = result[layer_str]
                            if "quality_analysis" not in data["samples"][idx]:
                                data["samples"][idx]["quality_analysis"] = {}
                            if layer_str not in data["samples"][idx]["quality_analysis"]:
                                data["samples"][idx]["quality_analysis"][layer_str] = {}
                            data["samples"][idx]["quality_analysis"][layer_str]["llm_score"] = layer_result.get("score", -1)
                            data["samples"][idx]["quality_analysis"][layer_str]["llm_reason"] = layer_result.get("reason", "N/A")
                            total_layers += 1
                
                processed += 1
                if processed % args.save_interval == 0:
                    save_checkpoint(data, args.input_file)
                    logger.info(f"💾 已保存检查点: {processed} 样本, {total_layers} 层评测完成")

    save_checkpoint(data, args.input_file)
    if stop_event.is_set():
        logger.warning(f"⏹️ 任务因额度不足提前终止。已保存进度，充值后重跑即可续跑。")
    else:
        logger.info(f"🎉 全部完成！评测 {processed} 样本，共 {total_layers} 层。")


if __name__ == "__main__":
    main()
