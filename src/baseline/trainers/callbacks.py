
import os
import logging
import torch.distributed as dist
from transformers import TrainerCallback

logger = logging.getLogger(__name__)

class DetailedLoggingCallback(TrainerCallback):
    """详细记录每个 Epoch 的开始和结束"""
    def on_epoch_begin(self, args, state, control, **kwargs):
        logger.info(f"Starting Epoch {int(round(state.epoch)) + 1}/{args.num_train_epochs}")

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs and 'loss' in logs:
            logger.info(f"Step {state.global_step}: {logs}")

class CustomSaveCallback(TrainerCallback):
    """仅在指定的 Epoch 保存模型"""
    def __init__(self, save_epochs):
        self.save_epochs = save_epochs

    def on_epoch_end(self, args, state, control, **kwargs):
        # 仅在主进程保存
        rank = dist.get_rank() if dist.is_initialized() else 0
        if rank != 0: return

        current_epoch = round(state.epoch)
        if current_epoch in self.save_epochs:
            save_dir = os.path.join(args.output_dir, f"epoch_{current_epoch}")
            os.makedirs(save_dir, exist_ok=True)
            logger.info(f"Saving checkpoint to {save_dir}")
            
            # 保存 Model 和 Tokenizer
            if 'model' in kwargs: 
                kwargs['model'].save_pretrained(save_dir, save_embedding_layers=False)
            if 'tokenizer' in kwargs: 
                kwargs['tokenizer'].save_pretrained(save_dir)
        else:
            logger.info(f"Skipping save for epoch {current_epoch}.")