
import os
import sys

# =================================================================
# 🌟 修复 1：健壮的路径注入逻辑
# =================================================================
current_dir = os.path.dirname(os.path.abspath(__file__))
baseline_dir = os.path.dirname(current_dir)
src_dir = os.path.dirname(baseline_dir)
scienceqa_dir = os.path.dirname(src_dir)
llama_dir = os.path.dirname(scienceqa_dir)
experiments_root = os.path.dirname(llama_dir)

if experiments_root not in sys.path:
    sys.path.insert(0, experiments_root)
if scienceqa_dir not in sys.path:
    sys.path.insert(0, scienceqa_dir)
# =================================================================

import transformers
from transformers import AutoTokenizer, AutoConfig, AutoModelForCausalLM, BitsAndBytesConfig, TrainingArguments
from transformers import Trainer
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

from config import Config
from utils import setup_logger, set_seed
from data_utils import get_tokenizer_and_data
from callbacks import DetailedLoggingCallback, CustomSaveCallback


def main():
    if not os.path.exists(Config.LOG_DIR):
        os.makedirs(Config.LOG_DIR, exist_ok=True)
    
    logger = setup_logger(Config.LOG_FILENAME)
    set_seed(Config.SEED)
    logger.info("Environment initialized.")

    logger.info(f"Loading Llama 3.1 from {Config.BASE_MODEL_PATH}")
    tokenizer = AutoTokenizer.from_pretrained(
        Config.BASE_MODEL_PATH,
        clean_up_tokenization_spaces=False
    )
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "left"

    config = AutoConfig.from_pretrained(Config.BASE_MODEL_PATH)
    if config.pad_token_id is None:
        config.pad_token_id = tokenizer.eos_token_id

    # =================================================================
    # 🌟 修复 2：彻底移除自定义 device_map，使用 auto 防止 GPU 0 爆显存
    # =================================================================
    logger.info("Loading 8-bit model with device_map='auto'...")
    model = AutoModelForCausalLM.from_pretrained(
        Config.BASE_MODEL_PATH,
        config=config,
        quantization_config=BitsAndBytesConfig(load_in_8bit=True),
        device_map="auto"  # <--- 让 HuggingFace 自动在两张卡间均衡负载
    )

    model = prepare_model_for_kbit_training(model)

    modules_to_save = getattr(Config, "MODULES_TO_SAVE", None)
    if modules_to_save is None:
        modules_to_save = []

    # =================================================================
    # 🌟 修复 3：补全未定义的 truncation_layer 变量获取逻辑
    # =================================================================
    truncation_layer = getattr(Config, "MODEL_TRUNCATION_LAYER", 0)
    unlock_head = getattr(Config, "UNLOCK_HEAD_AND_NORM_WHEN_TRUNCATE", False)
    
    if truncation_layer > 0 and unlock_head:
        target_extras = ["lm_head", "norm"]
        for module_name in target_extras:
            if module_name not in modules_to_save:
                modules_to_save.append(module_name)
    
    layers_to_transform = getattr(Config, "LORA_LAYERS_TO_TRANSFORM", None)
    peft_config = LoraConfig(
        lora_alpha=Config.LORA_ALPHA,
        lora_dropout=Config.LORA_DROPOUT,
        r=Config.LORA_R,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=Config.TARGET_MODULES,
        layers_to_transform=layers_to_transform,
        modules_to_save=modules_to_save
    )
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    logger.info("Processing data...")
    train_data, val_data = get_tokenizer_and_data(Config, tokenizer)

    training_args = TrainingArguments(
        output_dir=Config.OUTPUT_DIR,
        per_device_train_batch_size=Config.BATCH_SIZE,
        gradient_accumulation_steps=Config.GRAD_ACCUMULATION,
        num_train_epochs=Config.NUM_EPOCHS,
        learning_rate=Config.LEARNING_RATE,
        warmup_steps=Config.WARMUP_STEPS,
        bf16=True,
        logging_steps=1,
        report_to="none",
        save_strategy="no",
        eval_strategy="no"
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_data,
        eval_dataset=val_data,
        processing_class=tokenizer,
        data_collator=transformers.DataCollatorForSeq2Seq(
            tokenizer, pad_to_multiple_of=8, return_tensors="pt", padding=True
        ),
        callbacks=[
            DetailedLoggingCallback(), 
            CustomSaveCallback(save_epochs=Config.SAVE_EPOCHS)
        ]
    )

    logger.info("Starting baseline training...")
    trainer.train()
    
    logger.info("Saving final model...")
    # =================================================================
    # 🌟 修复 4：防止最终保存时写入高达 1GB 的 lm_head 原始权重
    # =================================================================
    model.save_pretrained(Config.OUTPUT_DIR, save_embedding_layers=False)
    tokenizer.save_pretrained(Config.OUTPUT_DIR)
    logger.info("Training finished successfully.")

if __name__ == "__main__":
    main()