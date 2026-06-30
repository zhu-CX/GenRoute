
import logging
import torch.nn as nn

logger = logging.getLogger(__name__)

def truncate_llama_model(model, target_layers: int):
    """
    对 Llama 模型进行物理截断。
    
    Args:
        model: HuggingFace AutoModel
        target_layers (int): 目标保留的层数 (例如 24)
    
    Returns:
        model: 截断后的模型
    """
    if target_layers is None or target_layers <= 0:
        return model

    # 获取当前层数
    # Llama 结构的层通常在 model.model.layers
    try:
        current_layers = len(model.model.layers)
        layers_list = model.model.layers
    except AttributeError:
        # 兼容一些被 PEFT 包装后的情况，或者不同版本的 HF 结构
        if hasattr(model, "layers"):
             current_layers = len(model.layers)
             layers_list = model.layers
        else:
            logger.warning("Could not find 'model.model.layers'. Truncation skipped.")
            return model

    if target_layers >= current_layers:
        logger.info(f"Target layers ({target_layers}) >= Current layers ({current_layers}). No truncation needed.")
        return model

    logger.info(f"✂️  Truncating model layers from {current_layers} to {target_layers}...")

    # [核心操作] 切片截断
    # PyTorch 的 ModuleList 支持切片，这会物理移除后续层
    model.model.layers = layers_list[:target_layers]
    
    # [关键] 更新 Config，否则后续前向传播可能会报错
    model.config.num_hidden_layers = target_layers
    
    # 验证
    assert len(model.model.layers) == target_layers
    logger.info(f"✅ Truncation successful. Model is now {target_layers} layers deep.")
    
    return model