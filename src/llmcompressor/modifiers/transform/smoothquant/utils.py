import functools
from collections import namedtuple

from loguru import logger

__all__ = [
    "get_layer_mappings_from_architecture",
    "MAPPINGS_REGISTRY",
    "DEFAULT_SMOOTHQUANT_MAPPINGS",
    "GEMMA_SMOOTHQUANT_MAPPINGS",
    "GEMMA3_VLM_SMOOTHQUANT_MAPPINGS",
    "COHERE_SMOOTHQUANT_MAPPINGS",
    "COHERE2_MOE_SMOOTHQUANT_MAPPINGS",
]

LayerMapType = tuple[list[str], str]
LayerMap: LayerMapType = namedtuple("LayerMap", ["balance_layers", "smooth_layers"])

DEFAULT_SMOOTHQUANT_MAPPINGS: list[LayerMap] = [
    LayerMap(
        balance_layers=["re:.*q_proj", "re:.*k_proj", "re:.*v_proj"],
        smooth_layers="re:.*input_layernorm",
    ),
    LayerMap(
        balance_layers=["re:.*gate_proj", "re:.*up_proj"],
        smooth_layers="re:.*post_attention_layernorm",
    ),
]
# Gemma2/Gemma3 layers have four norms. post_attention_layernorm normalizes the
# attention output before the residual add, and pre_feedforward_layernorm is the
# norm that feeds the MLP, so the MLP balance layers belong to the latter.
GEMMA_SMOOTHQUANT_MAPPINGS: list[LayerMap] = [
    LayerMap(
        balance_layers=["re:.*q_proj$", "re:.*k_proj$", "re:.*v_proj$"],
        smooth_layers="re:.*input_layernorm$",
    ),
    LayerMap(
        balance_layers=["re:.*gate_proj$", "re:.*up_proj$"],
        smooth_layers="re:.*pre_feedforward_layernorm$",
    ),
]
# The SigLIP vision tower of Gemma3ForConditionalGeneration also has
# q/k/v_proj modules, but no input_layernorm, so the attention balance layers
# are scoped to the language model.
GEMMA3_VLM_SMOOTHQUANT_MAPPINGS: list[LayerMap] = [
    LayerMap(
        balance_layers=[
            "re:.*language_model.*q_proj$",
            "re:.*language_model.*k_proj$",
            "re:.*language_model.*v_proj$",
        ],
        smooth_layers="re:.*input_layernorm$",
    ),
    GEMMA_SMOOTHQUANT_MAPPINGS[1],
]
MIXTRAL_SMOOTHQUANT_MAPPINGS: list[LayerMap] = [
    LayerMap(
        balance_layers=["re:.*q_proj", "re:.*k_proj", "re:.*v_proj"],
        smooth_layers="re:.*input_layernorm",
    ),
]
BLOOM_SMOOTHQUANT_MAPPINGS: list[LayerMap] = [
    LayerMap(
        balance_layers=["re:.*query_key_value"],
        smooth_layers="re:.*input_layernorm",
    ),
    LayerMap(
        balance_layers=["re:.*dense_h_to_4h"],
        smooth_layers="re:.*post_attention_layernorm",
    ),
]
PHI3_VISION_SMOOTHQUANT_MAPPINGS: list[LayerMap] = [
    LayerMap(
        balance_layers=["re:.*qkv_proj"],
        smooth_layers="re:.*input_layernorm",
    ),
    LayerMap(
        balance_layers=["re:.*gate_up_proj"],
        smooth_layers="re:.*post_attention_layernorm",
    ),
]
WHISPER_V2_SMOOTHQUANT_MAPPINGS: list[LayerMap] = [
    LayerMap(
        balance_layers=["re:.*k_proj", "re:.*v_proj", "re:.*q_proj"],
        smooth_layers="re:.*self_attn_layer_norm",
    ),
    LayerMap(
        balance_layers=["re:.*fc1"],
        smooth_layers="re:.*final_layer_norm",
    ),
]

DEEPSEEK_V2_SMOOTHQUANT_MAPPINGS: list[LayerMap] = [
    LayerMap(
        balance_layers=["re:.*q(_a)?_proj$", "re:.*kv_a_proj_with_mqa"],
        smooth_layers="re:.*input_layernorm",
    ),
]

# MLP smoothing (post_attention_layernorm) is intentionally omitted for MoE.
# A single smoothing scale across all experts causes inter-expert imbalance,
# degrading PPL even with the router gate properly balanced. This matches
# the Mixtral convention in this repo and TensorRT-LLM's approach:
QWEN_MOE_SMOOTHQUANT_MAPPINGS: list[LayerMap] = [
    LayerMap(
        balance_layers=["re:.*q_proj$", "re:.*k_proj$", "re:.*v_proj$"],
        smooth_layers="re:.*input_layernorm$",
    ),
]


COHERE_SMOOTHQUANT_MAPPINGS: list[LayerMap] = [
    LayerMap(
        balance_layers=[
            "re:.*self_attn\\.q_proj$",
            "re:.*self_attn\\.k_proj$",
            "re:.*self_attn\\.v_proj$",
            "re:.*mlp\\.gate_proj$",
            "re:.*mlp\\.up_proj$",
        ],
        smooth_layers="re:.*input_layernorm$",
    ),
]

# Cohere2MoE keeps Cohere's parallel block (a single input_layernorm feeds the
# attention and the MLP simultaneously), so the Mixtral/Qwen-MoE convention of
# smoothing attention only is not available here: every consumer of
# input_layernorm must be balanced, or the smoothing stops being an identity
# transform. The unscoped gate_proj/up_proj patterns cover both the leading
# dense layer's MLP (mlp.gate_proj/up_proj, first_k_dense_replace) and every
# expert (mlp.experts.N.gate_proj/up_proj). The router (mlp.gate) is
# intentionally omitted — it is absent on the dense layer (the same constraint
# the Glm4MoeLite AWQ mapping documents), so on routed layers routing logits
# see the smoothed activations uncompensated and top-k selection can shift on
# near-tie tokens. That tradeoff is shared with the Glm4MoeLite/GlmMoeDsa AWQ
# mappings and is unavoidable here: skipping MLP smoothing entirely (the
# Mixtral/Qwen-MoE convention) would also disable attention smoothing, since
# the parallel block shares one norm.
COHERE2_MOE_SMOOTHQUANT_MAPPINGS: list[LayerMap] = [
    LayerMap(
        balance_layers=[
            "re:.*self_attn\\.q_proj$",
            "re:.*self_attn\\.k_proj$",
            "re:.*self_attn\\.v_proj$",
            "re:.*gate_proj$",
            "re:.*up_proj$",
        ],
        smooth_layers="re:.*input_layernorm$",
    ),
]

AFMOE_SMOOTHQUANT_MAPPINGS: list[LayerMap] = [
    LayerMap(
        balance_layers=[
            "re:.*self_attn\\.q_proj",
            "re:.*self_attn\\.k_proj",
            "re:.*self_attn\\.v_proj",
            "re:.*self_attn\\.gate_proj",
        ],
        smooth_layers="re:.*input_layernorm",
    ),
    LayerMap(
        balance_layers=["re:.*mlp.*gate_proj", "re:.*mlp.*up_proj"],
        smooth_layers="re:.*pre_mlp_layernorm",
    ),
]


# Registry of layer mappings for different architectures
#   Add more mappings here
MAPPINGS_REGISTRY: dict[str, list[LayerMap]] = {
    "BloomForCausalLM": BLOOM_SMOOTHQUANT_MAPPINGS,
    "ChatGLMForConditionalGeneration": BLOOM_SMOOTHQUANT_MAPPINGS,
    "CohereForCausalLM": COHERE_SMOOTHQUANT_MAPPINGS,
    "Cohere2ForCausalLM": COHERE_SMOOTHQUANT_MAPPINGS,
    "Cohere2MoeForCausalLM": COHERE2_MOE_SMOOTHQUANT_MAPPINGS,
    "Cohere2VisionForConditionalGeneration": COHERE_SMOOTHQUANT_MAPPINGS,
    "DeepseekV2ForCausalLM": DEEPSEEK_V2_SMOOTHQUANT_MAPPINGS,
    "DeepseekV3ForCausalLM": DEEPSEEK_V2_SMOOTHQUANT_MAPPINGS,
    "Ernie4_5_MoeForCausalLM": MIXTRAL_SMOOTHQUANT_MAPPINGS,
    "Gemma2ForCausalLM": GEMMA_SMOOTHQUANT_MAPPINGS,
    "Gemma3ForCausalLM": GEMMA_SMOOTHQUANT_MAPPINGS,
    "Gemma3ForConditionalGeneration": GEMMA3_VLM_SMOOTHQUANT_MAPPINGS,
    "Glm4MoeForCausalLM": DEFAULT_SMOOTHQUANT_MAPPINGS,
    "Glm4MoeLiteForCausalLM": DEEPSEEK_V2_SMOOTHQUANT_MAPPINGS,
    "GlmMoeDsaForCausalLM": DEEPSEEK_V2_SMOOTHQUANT_MAPPINGS,
    "GraniteForCausalLM": DEFAULT_SMOOTHQUANT_MAPPINGS,
    "Llama4ForConditionalGeneration": DEFAULT_SMOOTHQUANT_MAPPINGS,
    "LlamaForCausalLM": DEFAULT_SMOOTHQUANT_MAPPINGS,
    "Mistral3ForConditionalGeneration": DEFAULT_SMOOTHQUANT_MAPPINGS,
    "MistralForCausalLM": DEFAULT_SMOOTHQUANT_MAPPINGS,
    "MixtralForCausalLM": MIXTRAL_SMOOTHQUANT_MAPPINGS,
    "NanbeigeForCausalLM": DEFAULT_SMOOTHQUANT_MAPPINGS,
    "Phi3ForCausalLM": PHI3_VISION_SMOOTHQUANT_MAPPINGS,
    "Phi3VForCausalLM": PHI3_VISION_SMOOTHQUANT_MAPPINGS,
    "Qwen2ForCausalLM": DEFAULT_SMOOTHQUANT_MAPPINGS,
    "Qwen2_5OmniModel": DEFAULT_SMOOTHQUANT_MAPPINGS,
    "Qwen2_5OmniThinkerForConditionalGeneration": DEFAULT_SMOOTHQUANT_MAPPINGS,
    "Qwen2_5_VLForConditionalGeneration": DEFAULT_SMOOTHQUANT_MAPPINGS,
    "Qwen3ForCausalLM": DEFAULT_SMOOTHQUANT_MAPPINGS,
    "Qwen2MoeForCausalLM": QWEN_MOE_SMOOTHQUANT_MAPPINGS,
    "Qwen3MoeForCausalLM": QWEN_MOE_SMOOTHQUANT_MAPPINGS,
    "SeedOssForCausalLM": DEFAULT_SMOOTHQUANT_MAPPINGS,
    "WhisperForConditionalGeneration": WHISPER_V2_SMOOTHQUANT_MAPPINGS,
    "AfmoeForCausalLM": AFMOE_SMOOTHQUANT_MAPPINGS,
}


def get_layer_mappings_from_architecture(architecture: str) -> list[LayerMap]:
    """
    :param architecture: str: The architecture of the model
    :return: list: The layer mappings for the given architecture
    """

    if architecture not in MAPPINGS_REGISTRY:
        logger.info(
            f"Architecture {architecture} not found in mappings. "
            f"Using default mappings: {DEFAULT_SMOOTHQUANT_MAPPINGS}"
        )

    return MAPPINGS_REGISTRY.get(architecture, DEFAULT_SMOOTHQUANT_MAPPINGS)


def handle_mapping_resolution_errors(func):
    """
    Decorator to catch any errors that occur when resolving mappings and provide a
    helpful error message to the user pointing them to the README
    """

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except Exception as original_exception:
            readme_location = (
                "https://github.com/vllm-project/llm-compressor/tree/main/"
                "src/llmcompressor/modifiers/transform/smoothquant"
            )
            raise RuntimeError(
                f"Error resolving mappings for given architecture."
                f"Please refer to the README at {readme_location} for more information."
            ) from original_exception

    return wrapper
