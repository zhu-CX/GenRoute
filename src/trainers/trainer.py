import torch
import torch.nn as nn
from transformers import Trainer
import logging

logger = logging.getLogger(__name__)


class SoFTTrainer(Trainer):
    def __init__(self, *args, exit_layers=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.exit_layers = exit_layers or []

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.get("labels")

        outputs = model(**inputs, output_hidden_states=True)
        loss_final = outputs.loss

        base_model_ref = model.base_model.model
        try:
            base_norm_layer = base_model_ref.norm
            base_lm_head = base_model_ref.lm_head
        except AttributeError:
            base_norm_layer = base_model_ref.model.norm
            base_lm_head = base_model_ref.lm_head

        loss_fct = nn.CrossEntropyLoss()

        shift_labels = labels[..., 1:].contiguous().view(-1)

        early_exit_losses = []
        all_hidden_states = outputs.hidden_states

        for layer_index in self.exit_layers:
            hidden_state_early = all_hidden_states[layer_index]

            normed_hidden = base_norm_layer(hidden_state_early)
            logits_early = base_lm_head(normed_hidden)

            shift_logits = logits_early[..., :-1, :].contiguous()
            shift_logits_flat = shift_logits.view(-1, model.config.vocab_size)

            loss_early = loss_fct(shift_logits_flat, shift_labels.to(shift_logits_flat.device))
            early_exit_losses.append(loss_early)

        device = loss_final.device
        all_losses = [l.to(device) for l in early_exit_losses] + [loss_final]

        stacked_losses = torch.stack(all_losses)
        total_loss = stacked_losses.mean()

        if self.state.global_step % 10 == 0 and self.state.global_step > 0:
            pass

        return (total_loss, outputs) if return_outputs else total_loss
