import os
import sys
import logging

current_dir = os.path.dirname(os.path.abspath(__file__))
experiments_root = os.path.abspath(os.path.join(current_dir, "../../../../.."))
if experiments_root not in sys.path:
    sys.path.insert(0, experiments_root)

import torch
import transformers
from transformers.trainer_utils import get_last_checkpoint
from transformers import (
    AutoTokenizer, 
    AutoConfig, 
    AutoModelForCausalLM, 
    BitsAndBytesConfig, 
    TrainingArguments,
    DataCollatorForSeq2Seq,
    Trainer  
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

from config import Config
from utils import setup_logger, set_seed
from data_utils import get_tokenizer_and_data
from callbacks import DetailedLoggingCallback, CustomSaveCallback

def truncate_model(model, target_layers):
    """
    物理截断模型，只保留前 N 层
    """
    if target_layers is None or target_layers <= 0:
        return model

    current_layers = len(model.model.layers)
    
    if target_layers >= current_layers:
        logging.info(f"Target layers ({target_layers}) >= Current layers ({current_layers}). No truncation needed.")
        return model

    logging.info(f"Truncating model from {current_layers} to {target_layers} layers...")
    
    # 物理截断
    model.model.layers = model.model.layers[:target_layers]
    model.config.num_hidden_layers = target_layers
    
    logging.info(f"Truncation successful. Model now has {target_layers} layers.")
    return model

def main():
    # 1. 初始化环境
    if not os.path.exists(Config.LOG_DIR):
        os.makedirs(Config.LOG_DIR, exist_ok=True)
    
    logger = setup_logger(Config.LOG_FILENAME)
    set_seed(Config.SEED)
    logger.info("Environment initialized.")

    # 2. 模型与分词器准备
    logger.info(f"Loading Llama 3.1 from {Config.BASE_MODEL_PATH}")
    tokenizer = AutoTokenizer.from_pretrained(Config.BASE_MODEL_PATH)
    
    if tokenizer.pad_token_id is None or tokenizer.pad_token_id == 0:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "right"

    config = AutoConfig.from_pretrained(Config.BASE_MODEL_PATH)
    config.pad_token_id = tokenizer.pad_token_id

    # 确定实际层数
    truncate_layers = getattr(Config, "TRUNCATE_LAYERS", None)
    total_layers = 32
    actual_layers = truncate_layers if truncate_layers and truncate_layers < total_layers else total_layers
    
    logger.info(f"Model config: total_layers={total_layers}, actual_layers={actual_layers}")

    # 使用 auto device_map
    model = AutoModelForCausalLM.from_pretrained(
        Config.BASE_MODEL_PATH,
        config=config,
        quantization_config=BitsAndBytesConfig(load_in_8bit=True),
        device_map="auto"
    )

    # 截断模型
    if truncate_layers and truncate_layers < total_layers:
        model = truncate_model(model, truncate_layers)

    model = prepare_model_for_kbit_training(model)

    # 3. LoRA 配置
    lora_layers_to_transform = getattr(Config, "LORA_LAYERS_TO_TRANSFORM", None)
    
    if truncate_layers and truncate_layers < total_layers and lora_layers_to_transform is None:
        lora_layers_to_transform = list(range(actual_layers))
        logger.info(f"Auto-set LoRA layers to transform: {lora_layers_to_transform}")

    peft_config = LoraConfig(
        lora_alpha=Config.LORA_ALPHA,
        lora_dropout=Config.LORA_DROPOUT,
        r=Config.LORA_R,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=Config.TARGET_MODULES,
        layers_to_transform=lora_layers_to_transform
    )
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    # 4. 数据预处理
    logger.info("Processing instruction data...")
    train_data, val_data = get_tokenizer_and_data(Config, tokenizer)

    # 5. TrainingArguments
    training_args = TrainingArguments(
        output_dir=Config.OUTPUT_DIR,
        per_device_train_batch_size=Config.BATCH_SIZE,
        gradient_accumulation_steps=Config.GRAD_ACCUMULATION,
        num_train_epochs=Config.NUM_EPOCHS,
        learning_rate=Config.LEARNING_RATE,
        warmup_steps=Config.WARMUP_STEPS,
        bf16=True, 
        logging_steps=10,
        report_to="none",
        save_strategy=getattr(Config, "SAVE_STRATEGY", "steps"),
        save_steps=getattr(Config, "SAVE_STEPS", 100),
        save_total_limit=getattr(Config, "SAVE_TOTAL_LIMIT", 2),
        eval_strategy="no",
        gradient_checkpointing=True
    )

    # 6. Trainer
    checkpoint = None
    if os.path.isdir(Config.OUTPUT_DIR):
        checkpoint = get_last_checkpoint(Config.OUTPUT_DIR)
        if checkpoint:
            logger.info(f"Checkpoint detected at {checkpoint}. Resuming...")
        else:
            logger.info("Starting fresh training.")

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_data,
        eval_dataset=val_data,
        processing_class=tokenizer,
        data_collator=DataCollatorForSeq2Seq(
            tokenizer, pad_to_multiple_of=8, return_tensors="pt", padding=True
        ),
        callbacks=[
            DetailedLoggingCallback(),
            CustomSaveCallback(save_epochs=Config.SAVE_EPOCHS)
        ]
    )

    # 7. 训练
    logger.info("Kicking off training sequence...")
    trainer.train(resume_from_checkpoint=checkpoint)
    
    logger.info("Saving the final merged artifacts...")
    model.save_pretrained(Config.OUTPUT_DIR, save_embedding_layers=False)
    tokenizer.save_pretrained(Config.OUTPUT_DIR)
    logger.info("Fine-tuning completed successfully.")

if __name__ == "__main__":
    main()
