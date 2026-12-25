"""MTP adaptations for the Glm5NextForConditionalGeneration architecture.

GLM-5.3-Flash stores its MTP draft layer (checkpoint key ``layers.45``) with
DSA attention + MoE but *without* the mHC hyper-connection weights carried by
the backbone decoder layers. Transformers' ``Glm5NextTextDecoderLayer`` builds
``attn_hc``/``ffn_hc`` unconditionally and its ``forward`` dereferences them,
so the draft layer needs a dedicated no-HC subclass. The checkpoint keys also
live under the VLM ``model.language_model.*`` prefix (not a text model's
``model.*``), which ``GlmMoeDsaMtpModel`` does not handle.

Apart from the prefix, the draft follows the GLM-MoE-DSA layout, so this
adapter reuses its config and checkpoint mappings and only pins the draft
layer class, the norm class, and the VLM prefix.
"""

import torch.nn as nn
from transformers import PreTrainedModel
from transformers.core_model_loading import PrefixChange
from transformers.modeling_layers import MtpLayer
from transformers.models.glm5_next.modeling_glm5_next import (
    Glm5NextTextDecoderLayer,
    Glm5NextTextRMSNorm,
)

from .glm_moe_dsa_for_causal_lm import GlmMoeDsaMtpModel


class Glm5NextMtpDecoderLayer(Glm5NextTextDecoderLayer):
    """Glm5NextTextDecoderLayer minus the mHC hyper-connection streams."""

    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        # The draft layer has no mHC hyper-connection weights in the checkpoint.
        del self.attn_hc
        del self.ffn_hc

    def forward(
        self,
        hidden_states,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        use_cache=False,
        position_embeddings=None,
        prev_topk_indices=None,
        **kwargs,
    ):
        # Plain pre-norm residual path (no hyper-connection streams). Returns a
        # single tensor to match MtpLayer.forward, which assigns the block
        # output directly to `hidden_states` before post-norm.
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        # The draft layer always has DSA attention (see `get_mtp_config`).
        hidden_states, _, _ = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            position_embeddings=position_embeddings,
            prev_topk_indices=prev_topk_indices,
            **kwargs,
        )
        hidden_states = residual + hidden_states
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        return residual + hidden_states


class Glm5NextMtpModel(GlmMoeDsaMtpModel):
    @staticmethod
    def get_mtp_weight_conversions():
        # The renamings are those of GLM-MoE-DSA. Only the prefix differs: the
        # draft keys of the VLM checkpoint carry the text model's prefix.
        renamings = [
            conversion
            for conversion in GlmMoeDsaMtpModel.get_mtp_weight_conversions()
            if not isinstance(conversion, PrefixChange)
        ]
        return [PrefixChange(prefix_to_remove="model.language_model"), *renamings]

    def __init__(self, main_model: PreTrainedModel, num_mtp_layers: int):
        # Reimplement MtpModel.__init__ so we can pin the draft decoder layer
        # class (no-HC) and the norm class. The base implementation infers
        # layer_cls = type(backbone.layers[-1]) -- the HC backbone layer -- and
        # norm_cls by name from the same layer; both are wrong for the draft.
        PreTrainedModel.__init__(self, main_model.config.get_mtp_config())
        self.loss_type = "ForCausalLM"
        self.num_mtp_layers = num_mtp_layers
        self.use_post_norm = True
        self.use_shared_post_norm = False
        if hasattr(self.config, "chain_hidden_post_norm"):
            self.use_post_norm = False
            self.use_shared_post_norm = self.config.chain_hidden_post_norm

        self.layers = nn.ModuleList(
            [
                MtpLayer(
                    self.config,
                    Glm5NextMtpDecoderLayer,
                    Glm5NextTextRMSNorm,
                    k,
                    self.use_post_norm,
                )
                for k in range(num_mtp_layers)
            ]
        )
        if self.use_shared_post_norm:
            self.shared_post_norm = Glm5NextTextRMSNorm(
                self.config.hidden_size, eps=self.config.rms_norm_eps
            )

        self.tie_with_main_model(main_model)
        # GLM-5.3-Flash uses a flat (axial) RoPE with no per-layer RoPE parameter
        # tables, so there is nothing to pass as `layer_type` to the rotary
        # embedding. Keep the attribute (MtpModel.forward_layer reads it), but it
        # is always False. Do NOT copy the upstream `nested_rope_parameter_keys(...)`
        # lookup here: that came from a Transformers where `Glm5NextTextConfig`
        # still had `rope_parameters`; the modular build deletes it
        # (`rope_parameters = AttributeError()`), so touching
        # `self.config.rope_parameters` raises AttributeError.
        self.has_per_layer_rope = False
        self.post_init()
