"""
Dynamic AWQ mapping builders for hybrid attention models.

Models with hybrid attention (mix of full self-attention and linear/Gated
DeltaNet attention) need layer-index-specific AWQ mappings that vary by
model size. This module provides runtime detection and mapping generation
for such architectures (e.g. Qwen3Next, Qwen3.5).
"""

import re
from collections.abc import Callable

from loguru import logger
from torch.nn import Module
from transformers import PreTrainedModel

from llmcompressor.modifiers.transform.awq.mappings import (
    AWQ_MAPPING_REGISTRY,
    AWQMapping,
    default_mappings,
)
from llmcompressor.modifiers.transform.utils.hybrid_attention import (
    get_hybrid_attention_config,
)
from llmcompressor.modifiers.utils.pytorch_helpers import is_moe_model

__all__ = ["AWQ_DYNAMIC_MAPPING_REGISTRY", "get_layer_mappings_from_model"]


def get_layer_mappings_from_model(model: Module) -> list[AWQMapping]:
    """
    Infer AWQ mappings from a model. Checks the dynamic mapping registry
    first (for models needing runtime-generated mappings), then falls back
    to the static registry, then to default mappings.

    :param model: the model to infer mappings for
    :return: list of AWQMapping for the model
    """
    model_name = model.__class__.__name__

    if model_name in AWQ_DYNAMIC_MAPPING_REGISTRY:
        mappings = AWQ_DYNAMIC_MAPPING_REGISTRY[model_name](model)
        if mappings is not None:
            return mappings

    if model_name in AWQ_MAPPING_REGISTRY:
        return AWQ_MAPPING_REGISTRY[model_name]

    logger.info(
        f"Architecture {model_name} not found in mappings. "
        f"Using default mappings: {default_mappings}"
    )
    return default_mappings


def build_hybrid_attention_mappings(model: Module) -> list[AWQMapping] | None:
    """
    Dynamically build AWQ mappings for models with hybrid attention
    (full self-attention + linear/Gated DeltaNet attention), such as
    Qwen3Next and Qwen3.5.

    Reads layer_types from the model config to determine which layers use
    full vs linear attention, then inspects the model's module names to
    detect the correct linear attention projection names and MLP structure.

    Returns None if the model is not a hybrid attention model.
    """
    result = get_hybrid_attention_config(model)
    if result is None:
        return None

    layer_types, num_layers = result

    full_indices = [i for i in range(num_layers) if layer_types[i] == "full_attention"]
    linear_indices = [
        i for i in range(num_layers) if layer_types[i] == "linear_attention"
    ]

    if not full_indices or not linear_indices:
        logger.warning(
            "Hybrid attention model detected but could not find indices for "
            "both full and linear attention layers. Falling back."
        )
        return None

    full_re = "|".join(str(i) for i in full_indices)
    linear_re = "|".join(str(i) for i in linear_indices)

    linear_proj_names = _detect_linear_attn_projections(model)
    is_moe = is_moe_model(model)

    mappings = []

    # Full attention layers: input_layernorm -> q/k/v_proj
    mappings.append(
        AWQMapping(
            f"re:.*layers\\.({full_re})\\.input_layernorm$",
            [
                "re:.*self_attn.q_proj$",
                "re:.*self_attn.k_proj$",
                "re:.*self_attn.v_proj$",
            ],
        )
    )

    # Linear attention layers: input_layernorm -> linear_attn projections
    if linear_proj_names:
        mappings.append(
            AWQMapping(
                f"re:.*layers\\.({linear_re})\\.input_layernorm$",
                [f"re:.*linear_attn.{p}$" for p in linear_proj_names],
            )
        )

    # MLP mappings depend on whether the model uses MoE
    if is_moe:
        mappings.append(
            AWQMapping(
                "re:.*post_attention_layernorm$",
                [
                    # TODO: should add "re:.*mlp.gate.weight$" but is a Parameter
                    "re:.*mlp.experts.*.gate_proj$",
                    "re:.*mlp.experts.*.up_proj$",
                    "re:.*mlp.shared_expert_gate$",
                    "re:.*mlp.shared_expert.gate_proj$",
                    "re:.*mlp.shared_expert.up_proj$",
                ],
            )
        )
    else:
        mappings.append(
            AWQMapping(
                "re:.*post_attention_layernorm$",
                ["re:.*gate_proj$", "re:.*up_proj$"],
            )
        )

    mappings.append(AWQMapping("re:.*up_proj$", ["re:.*down_proj$"]))

    logger.info(
        f"Built dynamic hybrid attention AWQ mappings: "
        f"{len(full_indices)} full-attention layers, "
        f"{len(linear_indices)} linear-attention layers, "
        f"linear projections: {linear_proj_names}, MoE: {is_moe}"
    )

    return mappings


def build_step3p5_mappings(model: Module) -> list[AWQMapping] | None:
    """
    Dynamically build AWQ mappings for Step3p5 models.

    Step-3.5-Flash uses dense FFN layers early in the stack and MoE FFN layers
    later in the stack. The dense and MoE post-attention mappings must be
    layer-index-specific so AWQ only groups each norm with balance layers that
    exist in the same decoder layer.
    """
    dense_indices, moe_indices = _detect_step3p5_ffn_layer_indices(model)

    if not dense_indices and not moe_indices:
        logger.warning(
            "Step3p5 model detected but dense/MoE FFN layer indices could not be "
            "inferred. Falling back."
        )
        return None

    mappings = [
        AWQMapping(
            "re:.*input_layernorm$",
            [
                "re:.*self_attn.q_proj$",
                "re:.*self_attn.k_proj$",
                "re:.*self_attn.v_proj$",
                "re:.*self_attn.g_proj$",
            ],
        ),
        AWQMapping("re:.*self_attn.v_proj$", ["re:.*self_attn.o_proj$"]),
    ]

    if dense_indices:
        dense_re = "|".join(str(i) for i in dense_indices)
        mappings.append(
            AWQMapping(
                f"re:.*layers\\.({dense_re})\\.post_attention_layernorm$",
                [
                    "re:.*mlp.gate_proj$",
                    "re:.*mlp.up_proj$",
                ],
            )
        )

    if moe_indices:
        moe_re = "|".join(str(i) for i in moe_indices)
        mappings.append(
            AWQMapping(
                f"re:.*layers\\.({moe_re})\\.post_attention_layernorm$",
                [
                    "re:.*moe.gate$",
                    "re:.*moe.gate_proj$",
                    "re:.*moe.up_proj$",
                    "re:.*share_expert.gate_proj$",
                    "re:.*share_expert.up_proj$",
                ],
            )
        )

    # The packed moe.up_proj -> moe.down_proj path is intentionally excluded
    # because AWQ's smooth-layer update assumes a 1D/2D smooth weight.
    mappings.append(
        AWQMapping(
            "re:.*(mlp|share_expert).up_proj$",
            ["re:.*(mlp|share_expert).down_proj$"],
        )
    )

    logger.info(
        f"Built dynamic Step3p5 AWQ mappings: "
        f"{len(dense_indices)} dense layers, {len(moe_indices)} MoE layers"
    )

    return mappings


def build_mixed_moe_mappings(model: Module) -> list[AWQMapping] | None:
    """
    Build AWQ mappings for MoE models whose leading decoder layers are dense.

    Dense layers have no router, so the FFN norm mapping must be layer-index-specific
    for each norm to be grouped with balance layers from its own decoder layer. The
    router stays a balance layer on MoE layers since it reads the smoothed norm.
    """
    dense, moe = set(), set()
    for name, _ in model.named_modules():
        if match := _MIXED_MOE_FFN_PATTERN.search(name):
            layers = moe if match.group("router") else dense
            layers.add(int(match.group("idx")))
    dense -= moe

    if not dense and not moe:
        return None

    model_name = model.__class__.__name__
    norm = _MIXED_MOE_FFN_NORMS[model_name]
    ffn_mappings = []
    for indices, has_router in ((dense, False), (moe, True)):
        if not indices:
            continue

        layer = rf"re:.*layers\.({'|'.join(map(str, sorted(indices)))})\."
        balance = [rf"{layer}mlp\..*gate_proj$", rf"{layer}mlp\..*up_proj$"]
        if has_router:
            balance.insert(0, rf"{layer}mlp\.(router\.)?gate$")

        ffn_mappings.append(AWQMapping(rf"{layer}{norm}$", balance))

    # replace the static FFN norm mapping in place, keeping the order of the others
    mappings = list(AWQ_MAPPING_REGISTRY[model_name])
    position = next(
        (i for i, m in enumerate(mappings) if m.smooth_layer.endswith(f"{norm}$")),
        None,
    )
    if position is None:
        # the registry entry was overridden without an FFN norm mapping
        return None
    mappings[position : position + 1] = ffn_mappings

    return mappings


def build_gemma4_mappings(model: PreTrainedModel) -> list[AWQMapping] | None:
    """
    Build AWQ mappings for Gemma4ForConditionalGeneration and
    Gemma4UnifiedForConditionalGeneration.

    Gemma4 has hybrid attention with two types of layers:
    - sliding_attention layers: have separate k_proj and v_proj (GQA)
    - full_attention layers: share k=v projection (no separate v_proj)

    For sliding_attention layers with GQA, the v_proj -> o_proj mapping is
    skipped since it would hit a GQA dimension mismatch. For full_attention
    layers, k and v are shared, so the k_proj -> o_proj mapping is also
    skipped since altering k_proj would change the attention behavior.
    """
    config = model.config
    text_config = config.get_text_config()
    layer_types = getattr(text_config, "layer_types", None)
    num_layers = getattr(text_config, "num_hidden_layers", None)

    if layer_types is None or num_layers is None:
        return None

    # Find sliding and full attention layer indices
    sliding_indices = [
        i for i, t in enumerate(layer_types[:num_layers]) if t == "sliding_attention"
    ]
    full_indices = [
        i for i, t in enumerate(layer_types[:num_layers]) if t == "full_attention"
    ]

    if not sliding_indices and not full_indices:
        return None

    mappings = []

    # Sliding attention layers: input_layernorm -> q/k/v_proj
    # Balance layers must also be scoped to sliding layers only to avoid
    # matching full attention layers which don't have v_proj
    if sliding_indices:
        sliding_re = "|".join(str(i) for i in sliding_indices)
        mappings.append(
            AWQMapping(
                f"re:.*layers\\.({sliding_re})\\.input_layernorm$",
                [
                    f"re:.*layers\\.({sliding_re})\\.self_attn\\.q_proj$",
                    f"re:.*layers\\.({sliding_re})\\.self_attn\\.k_proj$",
                    f"re:.*layers\\.({sliding_re})\\.self_attn\\.v_proj$",
                ],
            )
        )
        # No v_proj -> o_proj mapping due to GQA dimension mismatch is unsupported

    # Full attention layers: input_layernorm -> q/k_proj (k=v, no separate v_proj)
    # Balance layers scoped to full attention layers only
    # Note: can't do k_proj -> o_proj mapping since that would alter the attention
    if full_indices:
        full_re = "|".join(str(i) for i in full_indices)
        mappings.append(
            AWQMapping(
                f"re:.*layers\\.({full_re})\\.input_layernorm$",
                [
                    f"re:.*layers\\.({full_re})\\.self_attn\\.q_proj$",
                    f"re:.*layers\\.({full_re})\\.self_attn\\.k_proj$",
                ],
            )
        )
        # No k_proj -> o_proj mapping, altering k_proj would change attention behavior

    all_re = "|".join(str(i) for i in range(num_layers))
    is_moe = bool(getattr(text_config, "enable_moe_block", False))

    # Dense MLP: pre_feedforward_layernorm -> mlp gate/up_proj
    mappings.append(
        AWQMapping(
            f"re:.*layers\\.({all_re})\\.pre_feedforward_layernorm$",
            [
                f"re:.*layers\\.({all_re})\\.mlp\\.gate_proj$",
                f"re:.*layers\\.({all_re})\\.mlp\\.up_proj$",
            ],
        )
    )

    # MoE experts: pre_feedforward_layernorm_2 -> experts gate/up_proj
    if is_moe:
        mappings.append(
            AWQMapping(
                f"re:.*layers\\.({all_re})\\.pre_feedforward_layernorm_2$",
                [
                    f"re:.*layers\\.({all_re})\\.experts\\..*\\.gate_proj$",
                    f"re:.*layers\\.({all_re})\\.experts\\..*\\.up_proj$",
                ],
            )
        )

    mappings.append(AWQMapping("re:.*up_proj$", ["re:.*down_proj$"]))

    logger.info(
        f"Built dynamic Gemma4 AWQ mappings: "
        f"{len(sliding_indices)} sliding-attention layers, "
        f"{len(full_indices)} full-attention layers (k=v), MoE: {is_moe}"
    )

    return mappings


# Builders may require a `PreTrainedModel` even though the public entrypoint
# accepts any `Module`, so the value type is relaxed to `Callable[...]`
AWQ_DYNAMIC_MAPPING_REGISTRY: dict[str, Callable[..., list[AWQMapping] | None]] = {
    "AfmoeForCausalLM": build_mixed_moe_mappings,
    "DeepseekV3ForCausalLM": build_mixed_moe_mappings,
    "Gemma4ForConditionalGeneration": build_gemma4_mappings,
    "Gemma4UnifiedForConditionalGeneration": build_gemma4_mappings,
    "Glm4MoeForCausalLM": build_mixed_moe_mappings,
    "Qwen3NextForCausalLM": build_hybrid_attention_mappings,
    "Qwen3_5ForCausalLM": build_hybrid_attention_mappings,
    "Qwen3_5ForConditionalGeneration": build_hybrid_attention_mappings,
    "Qwen3_5MoeForCausalLM": build_hybrid_attention_mappings,
    "Qwen3_5MoeForConditionalGeneration": build_hybrid_attention_mappings,
    "Step3p5ForCausalLM": build_step3p5_mappings,
}


# the norm which feeds the FFN in each architecture
_MIXED_MOE_FFN_NORMS = {
    "AfmoeForCausalLM": "pre_mlp_layernorm",
    "DeepseekV3ForCausalLM": "post_attention_layernorm",
    "Glm4MoeForCausalLM": "post_attention_layernorm",
}
# only MoE layers have a router
_MIXED_MOE_FFN_PATTERN = re.compile(
    r"(?:^|\.)layers\.(?P<idx>\d+)\.mlp(?P<router>\.(router\.)?gate)?(?:\.|$)"
)


def _detect_linear_attn_projections(model: Module) -> list[str]:
    """
    Detect the linear attention projection names by inspecting the first
    linear_attention layer's submodules.

    Different architectures use different projection layouts:
      - Qwen3Next: in_proj_qkvz, in_proj_ba
      - Qwen3.5:   in_proj_qkv, in_proj_z, in_proj_b, in_proj_a
    """
    proj_names = []
    for name, _ in model.named_modules():
        if ".linear_attn." not in name:
            continue
        # Extract the submodule name after linear_attn.
        sub = name.rsplit("linear_attn.", 1)[-1]
        # Only include input projection layers (in_proj_*)
        if sub.startswith("in_proj_"):
            proj_names.append(sub)
    # Deduplicate while preserving order (same projections repeat per layer)
    return list(dict.fromkeys(proj_names))


_STEP3P5_FFN_LAYER_PATTERN = re.compile(
    r"(?:^|\.)layers\.(?P<idx>\d+)\.(?P<ffn>mlp|moe|share_expert)(?:\.|$)"
)


def _detect_step3p5_ffn_layer_indices(model: Module) -> tuple[list[int], list[int]]:
    """
    Detect which Step3p5 decoder layers use dense MLPs and which use MoE blocks.
    """
    dense_indices: set[int] = set()
    moe_indices: set[int] = set()

    for name, _ in model.named_modules():
        match = _STEP3P5_FFN_LAYER_PATTERN.search(name)
        if match is None:
            continue

        layer_idx = int(match.group("idx"))
        ffn_type = match.group("ffn")
        if ffn_type == "mlp":
            dense_indices.add(layer_idx)
        else:
            moe_indices.add(layer_idx)

    return sorted(dense_indices), sorted(moe_indices)
