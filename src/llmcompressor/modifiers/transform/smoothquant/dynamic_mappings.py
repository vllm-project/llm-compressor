"""
Dynamic SmoothQuant mapping builders for architectures that need model-aware logic.
"""

import re
from collections.abc import Callable

from loguru import logger
from torch.nn import Module

from llmcompressor.modifiers.transform.smoothquant.utils import (
    DEFAULT_SMOOTHQUANT_MAPPINGS,
    MAPPINGS_REGISTRY,
    LayerMap,
)
from llmcompressor.modifiers.transform.utils.hybrid_attention import (
    get_config_layer_types,
)

__all__ = [
    "SMOOTHQUANT_DYNAMIC_MAPPING_REGISTRY",
    "build_gemma4_smoothquant_mappings",
    "get_layer_mappings_from_model",
]


def get_layer_mappings_from_model(model: Module) -> list[LayerMap]:
    """
    Infer SmoothQuant mappings from a model.

    Checks the dynamic mapping registry first for model-aware builders, then falls back
    to the static architecture registry, then to the default mappings.

    :param model: model instance used to infer mappings
    :return: list of SmoothQuant LayerMap entries for the model
    """
    architecture = model.__class__.__name__

    if architecture in SMOOTHQUANT_DYNAMIC_MAPPING_REGISTRY:
        return SMOOTHQUANT_DYNAMIC_MAPPING_REGISTRY[architecture](model)

    if architecture in MAPPINGS_REGISTRY:
        return MAPPINGS_REGISTRY[architecture]

    logger.info(
        f"Architecture {architecture} not found in mappings. "
        f"Using default mappings: {DEFAULT_SMOOTHQUANT_MAPPINGS}"
    )
    return DEFAULT_SMOOTHQUANT_MAPPINGS


def _build_qwen3_5_smoothquant_mappings(
    model: Module, mlp_balance_layers: list[str]
) -> list[LayerMap]:
    """
    Shared SmoothQuant mapping builder for Qwen3.5 hybrid-attention models.

    Restricts the attention input_layernorm regex to the indices of
    full-attention layers (linear-attention layers do not expose q/k/v
    projections), and uses the caller-provided MLP balance layers for the
    post_attention_layernorm mapping.
    """
    layer_types = get_config_layer_types(model)
    if layer_types is None:
        raise ValueError(
            "Qwen3.5 SmoothQuant mappings require model.config.text_config."
            "layer_types (or model.config.layer_types) to identify full_attention "
            "layers."
        )

    full_attn_indices = [
        str(index)
        for index, layer_type in enumerate(layer_types)
        if layer_type == "full_attention"
    ]
    if not full_attn_indices:
        raise ValueError(
            "Qwen3.5 SmoothQuant mappings require at least one full_attention "
            "layer in layer_types."
        )

    joined = "|".join(full_attn_indices)
    smooth_pattern = rf"re:.*layers\.({joined})\.input_layernorm$"

    return [
        LayerMap(
            balance_layers=[
                "re:.*self_attn\\.q_proj$",
                "re:.*self_attn\\.k_proj$",
                "re:.*self_attn\\.v_proj$",
            ],
            smooth_layers=smooth_pattern,
        ),
        LayerMap(
            balance_layers=mlp_balance_layers,
            smooth_layers="re:.*post_attention_layernorm$",
        ),
    ]


def build_qwen3_5_moe_smoothquant_mappings(model: Module) -> list[LayerMap]:
    """
    Build SmoothQuant mappings for Qwen3.5 MoE hybrid-attention models.

    Only full-attention layers expose self_attn q/k/v projections, so the input
    layernorm regex must be restricted to those layer indices. The shared expert MLP
    remains safe to smooth with the standard post-attention layernorm mapping.
    """
    return _build_qwen3_5_smoothquant_mappings(
        model,
        mlp_balance_layers=[
            "re:.*mlp\\.shared_expert\\.gate_proj$",
            "re:.*mlp\\.shared_expert\\.up_proj$",
        ],
    )


def build_qwen3_5_dense_smoothquant_mappings(model: Module) -> list[LayerMap]:
    """
    Build SmoothQuant mappings for dense Qwen3.5 hybrid-attention models.

    Dense Qwen3.5 variants expose a regular ``mlp.gate_proj``/``mlp.up_proj``
    pair instead of the MoE ``shared_expert`` submodule.
    """
    return _build_qwen3_5_smoothquant_mappings(
        model,
        mlp_balance_layers=[
            "re:.*mlp\\.gate_proj$",
            "re:.*mlp\\.up_proj$",
        ],
    )


def build_gemma4_smoothquant_mappings(model: Module) -> list[LayerMap]:
    """
    Build SmoothQuant mappings for Gemma 4 text decoder layers.

    Gemma 4 layers have four norms. ``post_attention_layernorm`` normalizes the
    attention output before the residual add, and the MLP reads
    ``pre_feedforward_layernorm``, so the default ``post_attention_layernorm`` ->
    ``gate_proj``/``up_proj`` mapping is not an identity transform.

    The attention projections also differ per layer: KV-shared layers reuse an
    earlier layer's keys and values and only have ``q_proj``, and with
    ``attention_k_eq_v`` full-attention layers have no ``v_proj``. Layers are
    therefore grouped by the projections they actually have. In MoE layers the
    router reads the residual stream and the experts read
    ``pre_feedforward_layernorm_2``, so ``pre_feedforward_layernorm`` only feeds
    the dense ``mlp``.
    """
    groups: dict[tuple[str, ...], list[str]] = {}
    layer_names = []
    for name, module in model.named_modules():
        if not module.__class__.__name__.endswith("TextDecoderLayer"):
            continue
        attention = getattr(module, "self_attn", None)
        if attention is None:
            continue
        projections = tuple(
            proj
            for proj in ("q_proj", "k_proj", "v_proj")
            if getattr(attention, proj, None) is not None
        )
        groups.setdefault(projections, []).append(re.escape(name))
        layer_names.append(re.escape(name))

    if not layer_names:
        raise ValueError("Gemma 4 SmoothQuant mappings found no text decoder layers.")

    mappings = []
    for projections, names in groups.items():
        if not projections:
            continue
        layers = "|".join(names)
        mappings.append(
            LayerMap(
                balance_layers=[
                    rf"re:^({layers})\.self_attn\.{proj}$" for proj in projections
                ],
                smooth_layers=rf"re:^({layers})\.input_layernorm$",
            )
        )

    layers = "|".join(layer_names)
    mappings.append(
        LayerMap(
            balance_layers=[
                rf"re:^({layers})\.mlp\.gate_proj$",
                rf"re:^({layers})\.mlp\.up_proj$",
            ],
            smooth_layers=rf"re:^({layers})\.pre_feedforward_layernorm$",
        )
    )
    return mappings


SMOOTHQUANT_DYNAMIC_MAPPING_REGISTRY: dict[str, Callable[[Module], list[LayerMap]]] = {
    "Gemma4ForCausalLM": build_gemma4_smoothquant_mappings,
    "Gemma4ForConditionalGeneration": build_gemma4_smoothquant_mappings,
    "Qwen3_5MoeForConditionalGeneration": build_qwen3_5_moe_smoothquant_mappings,
    "Qwen3_5MoeForCausalLM": build_qwen3_5_moe_smoothquant_mappings,
    "Qwen3_5ForCausalLM": build_qwen3_5_dense_smoothquant_mappings,
    "Qwen3_5ForConditionalGeneration": build_qwen3_5_dense_smoothquant_mappings,
}
