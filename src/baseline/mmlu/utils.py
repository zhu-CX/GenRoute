import random
import numpy as np
import torch
import logging
import sys
import os

class DualOutput:
    """
    智能双向流：
    1. 终端 (Terminal)：原样输出所有内容。
    2. 文件 (Log File)：过滤掉进度条动画（\r），只记录换行内容，覆盖写入。
    """
    def __init__(self, filename, original_stream):
        self.original_stream = original_stream
        # 使用 'w' (覆盖) 模式
        self.file = open(filename, "w", encoding="utf-8")

    def write(self, message):
        # 1. 终端输出 (必须保留)
        self.original_stream.write(message)
        self.original_stream.flush()

        # 2. 文件写入过滤逻辑
        if not message:
            return
            
        # 过滤 tqdm 进度条 (通常包含回车符 \r)
        if '\r' in message:
            return

        # 写入文件
        self.file.write(message)
        self.file.flush()

    def flush(self):
        self.original_stream.flush()
        self.file.flush()

    def isatty(self):
        return getattr(self.original_stream, 'isatty', lambda: False)()

def set_seed(seed):
    """设置全局随机种子"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    logging.info(f"Random seed set to {seed}")

def setup_logger(log_filename):
    """
    配置全局 Logger
    """
    # 1. 确保日志目录存在
    log_dir = os.path.dirname(log_filename)
    if log_dir and not os.path.exists(log_dir):
        os.makedirs(log_dir, exist_ok=True)

    # 2. 劫持 stdout 和 stderr
    # DualOutput 内部使用的是 "w" (覆盖) 模式
    if not isinstance(sys.stdout, DualOutput):
        sys.stdout = DualOutput(log_filename, sys.stdout)
    
    if not isinstance(sys.stderr, DualOutput):
        sys.stderr = DualOutput(log_filename, sys.stderr)

    # 3. 配置 logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(sys.stdout)
        ]
    )
    
    logging.getLogger("transformers").setLevel(logging.WARNING)
    
    return logging.getLogger(__name__)
