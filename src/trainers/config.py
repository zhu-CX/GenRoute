import os

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))


class Config:
    BASE_MODEL_PATH = os.getenv("BASE_MODEL_PATH", "meta-llama/Llama-3.1-8B")
    DATA_PATH = os.getenv("DATA_PATH", os.path.join(ROOT_DIR, "data/raw/scienceqa"))
    OUTPUT_DIR = os.getenv("OUTPUT_DIR", os.path.join(ROOT_DIR, "models/llm/config_1"))
    LOG_DIR = os.getenv("LOG_DIR", os.path.join(ROOT_DIR, "logs/FineTune"))
    LOG_FILENAME = os.path.join(LOG_DIR, "train.log")

    SEED = 42
    CUTOFF_LEN = 1024
    NUM_EPOCHS = 10
    BATCH_SIZE = 8
    GRAD_ACCUMULATION = 8
    LEARNING_RATE = 3e-4
    WARMUP_STEPS = 100

    MODEL_TRUNCATION_LAYER = 0
    UNLOCK_HEAD_AND_NORM_WHEN_TRUNCATE = False

    LORA_R = 16
    LORA_ALPHA = 32
    LORA_DROPOUT = 0.05
    LORA_LAYERS_TO_TRANSFORM = None
    TARGET_MODULES = [
        "q_proj", "v_proj", "k_proj", "o_proj",
        "gate_proj", "down_proj", "up_proj", "lm_head"
    ]

    SOFT_EXITS = [14, 16, 18, 20, 22, 24, 26, 28, 30]
    SAVE_EPOCHS = [2, 3, 4, 5, 6, 8, 10]

    PROMPT_TEMPLATE_NAME = "alpaca"
    TRAIN_ON_INPUTS = False
    ADD_EOS_TOKEN = True

    SAVE_STRATEGY = "steps"
    SAVE_STEPS = 100
    SAVE_TOTAL_LIMIT = 2
