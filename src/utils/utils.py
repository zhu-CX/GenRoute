import random
import numpy as np
import torch
import logging
import sys
import os


class DualOutput:
    def __init__(self, filename, original_stream):
        self.original_stream = original_stream
        self.file = open(filename, "a", encoding="utf-8")

    def write(self, message):
        self.original_stream.write(message)
        self.original_stream.flush()

        if not message:
            return
        if "\r" in message:
            return

        self.file.write(message)
        self.file.flush()

    def flush(self):
        self.original_stream.flush()
        self.file.flush()

    def isatty(self):
        return getattr(self.original_stream, "isatty", lambda: False)()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    logging.info(f"Random seed set to {seed}")


def setup_logger(log_filename):
    log_dir = os.path.dirname(log_filename)
    if log_dir and not os.path.exists(log_dir):
        os.makedirs(log_dir, exist_ok=True)

    with open(log_filename, "w", encoding="utf-8") as f:
        pass

    if not isinstance(sys.stdout, DualOutput):
        sys.stdout = DualOutput(log_filename, sys.stdout)

    if not isinstance(sys.stderr, DualOutput):
        sys.stderr = DualOutput(log_filename, sys.stderr)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout)
        ]
    )

    logging.getLogger("transformers").setLevel(logging.WARNING)

    return logging.getLogger(__name__)
