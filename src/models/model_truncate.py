import logging
import torch.nn as nn

logger = logging.getLogger(__name__)


def truncate_llama_model(model, target_layers: int):
    if target_layers is None or target_layers <= 0:
        return model

    try:
        current_layers = len(model.model.layers)
        layers_list = model.model.layers
    except AttributeError:
        if hasattr(model, "layers"):
            current_layers = len(model.layers)
            layers_list = model.layers
        else:
            logger.warning("Could not find model.model.layers. Truncation skipped.")
            return model

    if target_layers >= current_layers:
        logger.info(f"Target layers ({target_layers}) >= Current layers ({current_layers}). No truncation needed.")
        return model

    logger.info(f"Truncating model layers from {current_layers} to {target_layers}...")

    model.model.layers = layers_list[:target_layers]
    model.config.num_hidden_layers = target_layers

    assert len(model.model.layers) == target_layers
    logger.info(f"Truncation successful. Model is now {target_layers} layers deep.")

    return model
