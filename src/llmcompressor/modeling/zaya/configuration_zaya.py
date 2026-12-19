# SPDX-License-Identifier: Apache-2.0
"""Configuration for the ZAYA1 hybrid MoE decoder."""

from transformers import PretrainedConfig

__all__ = ["ZayaConfig"]


class ZayaConfig(PretrainedConfig):
    """Configuration for :class:`ZayaForCausalLM`.

    ZAYA1 is a hybrid MoE decoder. Every layer runs attention whose q/k/v are
    produced by a stateful Compressed Convolutional Attention (CCA) projection,
    followed by a top-1 MoE whose router carries a hidden state from layer to
    layer and owns an extra "skip" expert that performs no computation.

    The field names mirror the Hugging Face checkpoint
    ``Zyphra-staging/Zaya1.5-8B-Diffusion-Final`` config exactly so that
    ``from_pretrained`` round-trips without a conversion map.
    """

    model_type = "zaya"

    def __init__(
        self,
        vocab_size: int = 262272,
        hidden_size: int = 2048,
        num_hidden_layers: int = 40,
        num_attention_heads: int = 8,
        num_key_value_heads: int = 2,
        head_dim: int = 128,
        moe_intermediate_size: int = 2048,
        num_experts: int = 16,
        num_experts_per_tok: int = 1,
        router_hidden_size: int = 256,
        hidden_act: str = "silu",
        rms_norm_eps: float = 1e-5,
        max_position_embeddings: int = 131072,
        rope_theta: float = 5000000.0,
        partial_rotary_factor: float = 0.5,
        rope_parameters: dict | None = None,
        layer_types: list[str] | None = None,
        cca_time0: int = 2,
        cca_time1: int = 2,
        attention_bias: bool = False,
        attention_dropout: float = 0.0,
        lm_head_bias: bool = False,
        sliding_window: int | None = None,
        tidar: dict | None = None,
        initializer_range: float = 0.02,
        output_router_logits: bool = False,
        tie_word_embeddings: bool = True,
        pad_token_id: int = 0,
        bos_token_id: int = 2,
        eos_token_id: int = 106,
        **kwargs,
    ):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.moe_intermediate_size = moe_intermediate_size
        self.num_experts = num_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.router_hidden_size = router_hidden_size
        self.hidden_act = hidden_act
        self.rms_norm_eps = rms_norm_eps
        self.max_position_embeddings = max_position_embeddings
        self.rope_theta = rope_theta
        self.partial_rotary_factor = partial_rotary_factor
        self.cca_time0 = cca_time0
        self.cca_time1 = cca_time1
        self.attention_bias = attention_bias
        self.attention_dropout = attention_dropout
        self.lm_head_bias = lm_head_bias
        self.sliding_window = sliding_window
        self.tidar = tidar
        self.initializer_range = initializer_range
        self.output_router_logits = output_router_logits

        if layer_types is None:
            layer_types = ["hybrid"] * num_hidden_layers
        self.layer_types = layer_types

        if rope_parameters is None:
            rope_parameters = {
                "rope_type": "default",
                "hybrid": {
                    "partial_rotary_factor": partial_rotary_factor,
                    "rope_theta": rope_theta,
                    "rope_type": "default",
                },
            }
        self.rope_parameters = rope_parameters

        super().__init__(
            tie_word_embeddings=tie_word_embeddings,
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            **kwargs,
        )
