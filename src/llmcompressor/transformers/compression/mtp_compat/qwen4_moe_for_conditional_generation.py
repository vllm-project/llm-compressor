"""Checkpoint mappings for the native Qwen4-MoE MTP decoder."""

from transformers import PreTrainedConfig, PreTrainedModel
from transformers.conversion_mapping import get_checkpoint_conversion_mapping
from transformers.core_model_loading import PrefixChange, WeightRenaming
from transformers.modeling_layers import MtpModel


class Qwen4MoeMtpModel(MtpModel):
    @staticmethod
    def get_mtp_config(model: PreTrainedModel) -> PreTrainedConfig:
        config = model.config.get_mtp_config()
        if config.num_hidden_layers != 1:
            raise ValueError("Qwen4-MoE MTP requires one prediction layer")
        return config

    @staticmethod
    def get_mtp_weight_conversions():
        # The release stores the decoder under layers.0 and fusion at the root.
        # Explicit prefixes round-trip both weights and quantization scales.
        return [
            PrefixChange(prefix_to_remove="mtp"),
            WeightRenaming(r"^layers\.0\.", "layers.0.mtp_block."),
            WeightRenaming(r"^fc_embedding\.", "layers.0.e_proj."),
            WeightRenaming(r"^fc_hidden\.", "layers.0.h_proj."),
            WeightRenaming(r"^pre_fc_norm_embedding\.", "layers.0.enorm."),
            WeightRenaming(r"^pre_fc_norm_hidden\.", "layers.0.hnorm."),
            WeightRenaming(
                r"^hyper_connection_mixer\.", "layers.0.hyper_connection_mixer."
            ),
            # The multimodal backbone scopes its expert mappings to language_model.
            # Apply the text mappings directly to the MTP decoder's experts.
            *get_checkpoint_conversion_mapping("qwen4_moe_text"),
        ]

    def get_weight_conversions(self, main_model: PreTrainedModel):
        return self.get_mtp_weight_conversions()
