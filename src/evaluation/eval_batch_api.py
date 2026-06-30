#!/usr/bin/env python3
"""
LLM Judge 评测脚本（DashScope Batch API 版）
使用 HTTP API 实现 Batch 调用，支持 qwen-flash 等模型。

工作流程：
1. 加载数据并生成 JSONL 输入文件
2. 上传文件到 DashScope
3. 创建 Batch Job
4. 轮询任务状态
5. 下载并解析结果
"""

import json
import os
import time
import yaml
import argparse
import logging
import requests
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# DashScope API 配置
DASHSCOPE_BASE_URL = "https://dashscope.aliyuncs.com/api/v1"


def get_api_key():
    return os.getenv("DASHSCOPE_API_KEY") or os.getenv("LLM_API_KEY")


def load_config(config_path):
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def load_data(input_file):
    with open(input_file, 'r', encoding='utf-8') as f:
        return json.load(f)


def filter_pending_tasks(data, eval_layers):
    """筛选待评测的任务"""
    samples = data.get("samples", [])
    pending = []
    
    for idx, item in enumerate(samples):
        ground_truth = item.get("ground_truth", "")
        if not ground_truth:
            continue
        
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
        
        candidates = {}
        for layer in eval_layers:
            layer_str = str(layer)
            cand = item.get("model_outputs", {}).get(layer_str, "")
            candidates[layer_str] = cand if cand else "N/A"
        
        pending.append({
            "item_idx": idx,
            "instruction": item.get("instruction", ""),
            "input": item.get("input", ""),
            "ground_truth": ground_truth,
            "candidates": candidates,
            "eval_layers": [str(l) for l in eval_layers]
        })
    
    return pending


def generate_jsonl_input(pending_tasks, config, output_path):
    """生成 Batch API 所需的 JSONL 输入文件"""
    system_prompt = config["system_prompt"]
    batch_template = config["batch_user_prompt_template"]
    model = config["model_config"]["default_model"]
    
    with open(output_path, 'w', encoding='utf-8') as f:
        for task in pending_tasks:
            user_prompt = batch_template.format(
                instruction=task["instruction"],
                input=task["input"] or "N/A",
                ground_truth=task["ground_truth"],
                cand_14=task["candidates"].get("14", "N/A"),
                cand_20=task["candidates"].get("20", "N/A"),
                cand_26=task["candidates"].get("26", "N/A"),
                cand_32=task["candidates"].get("32", "N/A")
            )
            
            jsonl_item = {
                "custom_id": f"item_{task['item_idx']}",
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": {
                    "model": model,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt}
                    ],
                    "temperature": config["model_config"].get("temperature", 0.0),
                    "max_tokens": config["model_config"].get("max_tokens", 512),
                    "response_format": {"type": "json_object"}
                }
            }
            f.write(json.dumps(jsonl_item, ensure_ascii=False) + "\n")
    
    logger.info(f"📄 生成 JSONL 输入文件: {output_path} ({len(pending_tasks)} 条)")
    return output_path


def upload_file(file_path, api_key):
    """上传文件到 DashScope"""
    url = f"{DASHSCOPE_BASE_URL}/uploads"
    headers = {
        "Authorization": f"Bearer {api_key}"
    }
    
    with open(file_path, 'rb') as f:
        files = {'file': (os.path.basename(file_path), f, 'application/jsonl')}
        data = {'purpose': 'batch'}
        
        logger.info(f"📤 上传文件: {file_path}")
        response = requests.post(url, headers=headers, files=files, data=data)
        
        if response.status_code == 200:
            result = response.json()
            file_id = result.get('id')
            logger.info(f"✅ 文件上传成功: {file_id}")
            return file_id
        else:
            logger.error(f"❌ 文件上传失败: {response.status_code} - {response.text}")
            return None


def create_batch_job(file_id, model, api_key):
    """创建 Batch Job"""
    url = f"{DASHSCOPE_BASE_URL}/batches"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }
    
    payload = {
        "input_file_id": file_id,
        "model": model,
        "endpoint": "/v1/chat/completions"
    }
    
    logger.info(f"🚀 创建 Batch Job...")
    response = requests.post(url, headers=headers, json=payload)
    
    if response.status_code == 200:
        result = response.json()
        job_id = result.get('id')
        logger.info(f"✅ Batch Job 已创建: {job_id}")
        return job_id
    else:
        logger.error(f"❌ 创建 Batch Job 失败: {response.status_code} - {response.text}")
        return None


def poll_job_status(job_id, api_key, check_interval=30):
    """轮询 Batch Job 状态"""
    url = f"{DASHSCOPE_BASE_URL}/batches/{job_id}"
    headers = {
        "Authorization": f"Bearer {api_key}"
    }
    
    logger.info(f"⏳ 等待 Batch Job 完成...")
    
    while True:
        response = requests.get(url, headers=headers)
        
        if response.status_code == 200:
            result = response.json()
            status = result.get('status')
            
            logger.info(f"   状态: {status}")
            
            if status == "succeeded":
                logger.info(f"✅ Batch Job 完成!")
                return result
            elif status in ["failed", "cancelled"]:
                logger.error(f"❌ Batch Job 失败: {status}")
                return None
            else:
                time.sleep(check_interval)
        else:
            logger.error(f"❌ 查询状态失败: {response.status_code}")
            time.sleep(check_interval)


def download_and_parse_results(job_result, data, eval_layers, output_file):
    """下载并解析 Batch Job 结果"""
    output_file_id = job_result.get('output_file_id')
    if not output_file_id:
        logger.error("❌ 没有输出文件")
        return 0
    
    # 下载输出文件
    api_key = get_api_key()
    url = f"{DASHSCOPE_BASE_URL}/files/{output_file_id}/content"
    headers = {
        "Authorization": f"Bearer {api_key}"
    }
    
    logger.info(f"📥 下载结果文件...")
    response = requests.get(url, headers=headers)
    
    if response.status_code != 200:
        logger.error(f"❌ 下载失败: {response.status_code}")
        return 0
    
    # 保存原始输出
    output_path = output_file + ".batch_output.jsonl"
    with open(output_path, 'wb') as f:
        f.write(response.content)
    
    logger.info(f"📄 结果文件: {output_path}")
    
    # 解析结果
    processed = 0
    with open(output_path, 'r', encoding='utf-8') as f:
        for line in f:
            result = json.loads(line.strip())
            custom_id = result.get("custom_id", "")
            
            if custom_id.startswith("item_"):
                idx = int(custom_id.split("_")[1])
            else:
                continue
            
            response_body = result.get("response", {}).get("body", {})
            choices = response_body.get("choices", [])
            if not choices:
                continue
            
            content = choices[0].get("message", {}).get("content", "")
            
            try:
                if content.startswith("```"):
                    content = content.replace("```json", "").replace("```", "").strip()
                scores = json.loads(content)
            except json.JSONDecodeError:
                logger.warning(f"⚠️ JSON 解析失败: {custom_id}")
                continue
            
            if idx < len(data["samples"]):
                if "quality_analysis" not in data["samples"][idx]:
                    data["samples"][idx]["quality_analysis"] = {}
                
                for layer_str in eval_layers:
                    if layer_str in scores:
                        layer_result = scores[layer_str]
                        if layer_str not in data["samples"][idx]["quality_analysis"]:
                            data["samples"][idx]["quality_analysis"][layer_str] = {}
                        data["samples"][idx]["quality_analysis"][layer_str]["llm_score"] = layer_result.get("score", -1)
                        data["samples"][idx]["quality_analysis"][layer_str]["llm_reason"] = layer_result.get("reason", "N/A")
                        processed += 1
    
    # 保存更新后的数据
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=4, ensure_ascii=False)
    
    logger.info(f"✅ 解析完成: 处理 {processed} 层评测结果")
    return processed


def main():
    parser = argparse.ArgumentParser(description="LLM Judge Batch API 评测")
    parser.add_argument("--input_file", type=str, required=True)
    parser.add_argument("--config_path", type=str, required=True)
    parser.add_argument("--eval_layers", type=int, nargs="+", default=[14, 20, 26, 32])
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--check_interval", type=int, default=30)
    parser.add_argument("--output_dir", type=str, default=None)
    args = parser.parse_args()
    
    api_key = get_api_key()
    if not api_key:
        raise ValueError("请设置 DASHSCOPE_API_KEY 或 LLM_API_KEY")
    
    config = load_config(args.config_path)
    data = load_data(args.input_file)
    
    model = args.model or config["model_config"]["default_model"]
    logger.info(f"🤖 使用模型: {model}")
    
    pending = filter_pending_tasks(data, args.eval_layers)
    if not pending:
        logger.info("✅ 无待处理任务，退出。")
        return
    
    logger.info(f"📊 待评测样本: {len(pending)} 条")
    
    output_dir = args.output_dir or os.path.dirname(args.input_file)
    os.makedirs(output_dir, exist_ok=True)
    
    jsonl_path = os.path.join(output_dir, "batch_input.jsonl")
    
    # 1. 生成 JSONL 文件
    generate_jsonl_input(pending, config, jsonl_path)
    
    # 2. 上传文件
    file_id = upload_file(jsonl_path, api_key)
    if not file_id:
        return
    
    # 3. 创建 Batch Job
    job_id = create_batch_job(file_id, model, api_key)
    if not job_id:
        return
    
    # 4. 轮询状态
    job_result = poll_job_status(job_id, api_key, args.check_interval)
    if not job_result:
        return
    
    # 5. 下载并解析结果
    total_layers = download_and_parse_results(job_result, data, args.eval_layers, args.input_file)
    
    logger.info(f"🎉 全部完成! 评测 {len(pending)} 样本，共 {total_layers} 层")


if __name__ == "__main__":
    main()
