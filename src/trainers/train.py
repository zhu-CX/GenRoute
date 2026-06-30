import os
import sys

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, "../.."))

if project_root not in sys.path:
    sys.path.insert(0, project_root)

from transformers.trainer_callback import PrinterCallback
import transformers
from transformers import AutoTokenizer, AutoConfig, AutoModelForCausalLM, BitsAndBytesConfig, TrainingArguments
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

from src.trainers.config import Config
from src.utils.utils import setup_logger, set_seed
from src.data.data_utils import get_tokenizer_and_data
from src.trainers.trainer import SoFTTrainer
from src.trainers.callbacks import DetailedLoggingCallback, CustomSaveCallback
from src.models.model_truncate import truncate_llama_model


def main():
    if not os.path.exists(Config.LOG_DIR):
        os.makedirs(Config.LOG_DIR, exist_ok=True)

    logger = setup_logger(Config.LOG_FILENAME)
    set_seed(Config.SEED)
    logger.info("Environment initialized.")

    logger.info(f"Loading model from {Config.BASE_MODEL_PATH}")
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

    custom_device_map = {
        "model.embed_tokens": 0,
        "model.rotary_emb": 0,
        "model.norm": 1,
        "lm_head": 1
    }

    truncation_layer = getattr(Config, "MODEL_TRUNCATION_LAYER", 0)
    num_layers = truncation_layer if (truncation_layer and truncation_layer > 0) else config.num_hidden_layers

    for i in range(num_layers):
        custom_device_map[f"model.layers.{i}"] = 0

    model = AutoModelForCausalLM.from_pretrained(
        Config.BASE_MODEL_PATH,
        config=config,
        quantization_config=BitsAndBytesConfig(load_in_8bit=True),
        device_map=custom_device_map
    )

    truncation_layer = getattr(Config, "MODEL_TRUNCATION_LAYER", None)
    if truncation_layer:
        logger.info(f"Applying Model Truncation to layer {truncation_layer}...")
        model = truncate_llama_model(model, truncation_layer)

    model = prepare_model_for_kbit_training(model)

    modules_to_save = getattr(Config, "MODULES_TO_SAVE", None)
    if modules_to_save is None:
        modules_to_save = []

    unlock_head = getattr(Config, "UNLOCK_HEAD_AND_NORM_WHEN_TRUNCATE", False)
    if truncation_layer and unlock_head:
        logger.info("Truncation active: Auto-unlocking lm_head and norm.")
        target_extras = ["lm_head", "norm"]
        for module_name in target_extras:
            if module_name not in modules_to_save:
                modules_to_save.append(module_name)

    logger.info(f"Final modules_to_save: {modules_to_save}")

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

    trainer = SoFTTrainer(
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
        ],
        exit_layers=Config.SOFT_EXITS
    )

    logger.info("Starting training...")
    trainer.train()

    logger.info("Saving final model...")
    model.save_pretrained(Config.OUTPUT_DIR)
    tokenizer.save_pretrained(Config.OUTPUT_DIR)
    logger.info("Training finished successfully.")


if __name__ == "__main__":
    main()
