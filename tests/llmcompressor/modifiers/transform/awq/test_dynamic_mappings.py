import pytest
import torch
import transformers
from compressed_tensors.quantization import (
    QuantizationArgs,
    QuantizationScheme,
    QuantizationStrategy,
    QuantizationType,
    apply_quantization_config,
)
from compressed_tensors.utils import match_modules_set
from torch.nn import Linear

from llmcompressor.core import State
from llmcompressor.modifiers.quantization import QuantizationModifier
from llmcompressor.modifiers.transform.awq import AWQModifier
from llmcompressor.modifiers.transform.awq.dynamic_mappings import (
    AWQ_DYNAMIC_MAPPING_REGISTRY,
    _detect_linear_attn_projections,
    _detect_step3p5_ffn_layer_indices,
    build_gemma4_mappings,
    build_hybrid_attention_mappings,
    build_step3p5_mappings,
    get_layer_mappings_from_model,
)
from llmcompressor.modifiers.transform.awq.mappings import (
    AWQ_MAPPING_REGISTRY,
    _exaone4_mappings,
    _qwen2_5_vl_mappings,
    default_mappings,
)
from llmcompressor.modifiers.transform.utils.hybrid_attention import (
    get_hybrid_attention_config,
)


def _make_hybrid_model(
    num_layers=4,
    full_attention_interval=4,
    linear_proj_names=("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a"),
    moe=False,
    num_experts=2,
    use_text_config=False,
):
    """Build a minimal hybrid attention model for testing."""
    layer_types = [
        (
            "full_attention"
            if i % full_attention_interval == full_attention_interval - 1
            else "linear_attention"
        )
        for i in range(num_layers)
    ]

    layers = []
    for i in range(num_layers):
        if layer_types[i] == "full_attention":
            attn = torch.nn.ModuleDict(
                {
                    "q_proj": Linear(8, 8),
                    "k_proj": Linear(8, 8),
                    "v_proj": Linear(8, 8),
                    "o_proj": Linear(8, 8),
                }
            )
            layer = torch.nn.ModuleDict({"self_attn": attn})
        else:
            attn = torch.nn.ModuleDict(
                {name: Linear(8, 8) for name in linear_proj_names}
            )
            attn["norm"] = torch.nn.LayerNorm(8)
            attn["out_proj"] = Linear(8, 8)
            layer = torch.nn.ModuleDict({"linear_attn": attn})

        if moe:
            experts = torch.nn.ModuleList(
                [
                    torch.nn.ModuleDict(
                        {
                            "gate_proj": Linear(8, 8),
                            "up_proj": Linear(8, 8),
                            "down_proj": Linear(8, 8),
                        }
                    )
                    for _ in range(num_experts)
                ]
            )
            shared = torch.nn.ModuleDict(
                {
                    "gate_proj": Linear(8, 8),
                    "up_proj": Linear(8, 8),
                    "down_proj": Linear(8, 8),
                }
            )
            layer["mlp"] = torch.nn.ModuleDict(
                {
                    "experts": experts,
                    "shared_expert": shared,
                }
            )
        else:
            layer["mlp"] = torch.nn.ModuleDict(
                {
                    "gate_proj": Linear(8, 8),
                    "up_proj": Linear(8, 8),
                    "down_proj": Linear(8, 8),
                }
            )

        layer["input_layernorm"] = torch.nn.LayerNorm(8)
        layer["post_attention_layernorm"] = torch.nn.LayerNorm(8)
        layers.append(layer)

    model = torch.nn.ModuleDict(
        {
            "model": torch.nn.ModuleDict(
                {
                    "layers": torch.nn.ModuleList(layers),
                }
            )
        }
    )

    # Attach a config
    config_attrs = {
        "num_hidden_layers": num_layers,
        "layer_types": layer_types,
    }
    if moe:
        config_attrs["num_local_experts"] = num_experts
    config = type("Config", (), config_attrs)()

    if use_text_config:
        model.config = type("Config", (), {"text_config": config})()
    else:
        model.config = config

    return model


def _make_standard_model():
    """Build a minimal standard (non-hybrid) attention model."""
    layers = []
    for _ in range(4):
        layer = torch.nn.ModuleDict(
            {
                "self_attn": torch.nn.ModuleDict(
                    {
                        "q_proj": Linear(8, 8),
                        "k_proj": Linear(8, 8),
                        "v_proj": Linear(8, 8),
                        "o_proj": Linear(8, 8),
                    }
                ),
                "mlp": torch.nn.ModuleDict(
                    {
                        "gate_proj": Linear(8, 8),
                        "up_proj": Linear(8, 8),
                        "down_proj": Linear(8, 8),
                    }
                ),
                "input_layernorm": torch.nn.LayerNorm(8),
                "post_attention_layernorm": torch.nn.LayerNorm(8),
            }
        )
        layers.append(layer)

    model = torch.nn.ModuleDict(
        {
            "model": torch.nn.ModuleDict(
                {
                    "layers": torch.nn.ModuleList(layers),
                }
            )
        }
    )
    # No layer_types in config = not hybrid
    model.config = type("Config", (), {"num_hidden_layers": 4})()
    return model


def _make_step3p5_model(num_layers=6, moe_start=2):
    """Build a minimal Step3p5-shaped model with dense and MoE FFN layers."""
    layers = []
    for i in range(num_layers):
        layer = torch.nn.ModuleDict(
            {
                "self_attn": torch.nn.ModuleDict(
                    {
                        "q_proj": Linear(8, 8),
                        "k_proj": Linear(8, 8),
                        "v_proj": Linear(8, 8),
                        "g_proj": Linear(8, 8),
                        "o_proj": Linear(8, 8),
                    }
                ),
                "input_layernorm": torch.nn.LayerNorm(8),
                "post_attention_layernorm": torch.nn.LayerNorm(8),
            }
        )

        if i < moe_start:
            layer["mlp"] = torch.nn.ModuleDict(
                {
                    "gate_proj": Linear(8, 8),
                    "up_proj": Linear(8, 8),
                    "down_proj": Linear(8, 8),
                }
            )
        else:
            layer["moe"] = torch.nn.ModuleDict(
                {
                    "gate": Linear(8, 8),
                    "gate_proj": Linear(8, 8),
                    "up_proj": Linear(8, 8),
                    "down_proj": Linear(8, 8),
                }
            )
            layer["share_expert"] = torch.nn.ModuleDict(
                {
                    "gate_proj": Linear(8, 8),
                    "up_proj": Linear(8, 8),
                    "down_proj": Linear(8, 8),
                }
            )

        layers.append(layer)

    model = torch.nn.ModuleDict(
        {
            "model": torch.nn.ModuleDict(
                {
                    "layers": torch.nn.ModuleList(layers),
                }
            )
        }
    )
    model.config = type("Config", (), {"num_hidden_layers": num_layers})()
    return model


@pytest.mark.unit
class TestGetHybridAttentionConfig:
    def test_returns_config_for_hybrid_model(self):
        model = _make_hybrid_model(num_layers=8)
        result = get_hybrid_attention_config(model)
        assert result is not None
        layer_types, num_layers = result
        assert num_layers == 8
        assert layer_types.count("full_attention") == 2
        assert layer_types.count("linear_attention") == 6

    def test_returns_none_for_standard_model(self):
        model = _make_standard_model()
        assert get_hybrid_attention_config(model) is None

    def test_reads_text_config_for_vl_models(self):
        model = _make_hybrid_model(num_layers=4, use_text_config=True)
        result = get_hybrid_attention_config(model)
        assert result is not None
        _, num_layers = result
        assert num_layers == 4

    def test_returns_none_without_config(self):
        model = torch.nn.Linear(4, 4)
        assert get_hybrid_attention_config(model) is None


@pytest.mark.unit
class TestDetectLinearAttnProjections:
    def test_qwen3_5_projections(self):
        model = _make_hybrid_model(
            linear_proj_names=("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a")
        )
        projs = _detect_linear_attn_projections(model)
        assert projs == ["in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a"]

    def test_qwen3next_projections(self):
        model = _make_hybrid_model(linear_proj_names=("in_proj_qkvz", "in_proj_ba"))
        projs = _detect_linear_attn_projections(model)
        assert projs == ["in_proj_qkvz", "in_proj_ba"]

    def test_deduplicates_across_layers(self):
        model = _make_hybrid_model(num_layers=8)
        projs = _detect_linear_attn_projections(model)
        # 6 linear layers but should only return unique projection names
        assert len(projs) == len(set(projs))


@pytest.mark.unit
class TestStep3p5Mappings:
    def test_detects_dense_and_moe_ffn_layer_indices(self):
        model = _make_step3p5_model(num_layers=6, moe_start=2)
        dense_indices, moe_indices = _detect_step3p5_ffn_layer_indices(model)
        assert dense_indices == [0, 1]
        assert moe_indices == [2, 3, 4, 5]

    def test_builds_split_dense_and_moe_mappings(self):
        model = _make_step3p5_model(num_layers=6, moe_start=2)
        mappings = build_step3p5_mappings(model)
        assert mappings is not None
        assert len(mappings) == 5

        dense_mapping = mappings[2]
        assert "0|1" in dense_mapping.smooth_layer
        assert all("mlp." in balance for balance in dense_mapping.balance_layers)

        moe_mapping = mappings[3]
        assert "2|3|4|5" in moe_mapping.smooth_layer
        assert any("moe." in balance for balance in moe_mapping.balance_layers)
        assert any("share_expert." in balance for balance in moe_mapping.balance_layers)
        assert not any("mlp." in balance for balance in moe_mapping.balance_layers)

    def test_dynamic_registry_model_uses_step3p5_dynamic_path(self):
        model = _make_step3p5_model(num_layers=6, moe_start=2)
        model.__class__ = type("Step3p5ForCausalLM", (model.__class__,), {})
        assert model.__class__.__name__ in AWQ_DYNAMIC_MAPPING_REGISTRY

        mappings = get_layer_mappings_from_model(model)
        assert len(mappings) == 5
        assert mappings[2].smooth_layer.endswith("(0|1)\\.post_attention_layernorm$")
        assert mappings[3].smooth_layer.endswith(
            "(2|3|4|5)\\.post_attention_layernorm$"
        )

    def test_step3p5_mappings_resolve_per_layer(self):
        model = _make_step3p5_model(num_layers=6, moe_start=2)
        mappings = build_step3p5_mappings(model)
        assert mappings is not None

        apply_quantization_config(
            model,
            config=QuantizationModifier(
                scheme="W4A16_ASYM"
            ).resolve_quantization_config(),
        )
        awq = AWQModifier(mappings=mappings)
        awq._set_resolved_mappings(model)

        post_attention_mappings = [
            mapping
            for mapping in awq._resolved_mappings
            if mapping.smooth_name.endswith("post_attention_layernorm")
        ]
        assert len(post_attention_mappings) == 6

        dense_mappings = [
            mapping
            for mapping in post_attention_mappings
            if ".layers.0." in mapping.smooth_name
            or ".layers.1." in mapping.smooth_name
        ]
        assert len(dense_mappings) == 2
        assert all(
            all(".mlp." in name for name in mapping.balance_names)
            for mapping in dense_mappings
        )

        moe_mappings = [
            mapping
            for mapping in post_attention_mappings
            if ".layers.2." in mapping.smooth_name
            or ".layers.3." in mapping.smooth_name
            or ".layers.4." in mapping.smooth_name
            or ".layers.5." in mapping.smooth_name
        ]
        assert len(moe_mappings) == 4
        assert all(
            all(
                ".moe." in name or ".share_expert." in name
                for name in mapping.balance_names
            )
            for mapping in moe_mappings
        )


GEMMA4_NUM_LAYERS = 6  # tiny model, only for resolution checks -- not accuracy
GEMMA4_NUM_SLIDING_LAYERS = 5  # layers 0-4; layer 5 is the only full_attention layer
GEMMA4_NUM_EXPERTS = 2


def _make_tiny_gemma4(moe=False, device="meta"):
    """Build a tiny Gemma4 -- no hub download, no weights.

    With 6 layers, only layer 5 is a full_attention layer. attention_k_eq_v=True
    makes full_attention layers reuse the key projection as the value projection
    (v_proj is None), which is the layout the Gemma4 mappings target.
    """
    from transformers import (
        Gemma4Config,
        Gemma4ForConditionalGeneration,
        Gemma4TextConfig,
    )

    moe_kwargs = (
        {
            "num_experts": GEMMA4_NUM_EXPERTS,
            "top_k_experts": 2,
            "moe_intermediate_size": 64,
        }
        if moe
        else {}
    )
    text_config = Gemma4TextConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=GEMMA4_NUM_LAYERS,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=64,
        attention_k_eq_v=True,
        enable_moe_block=moe,
        **moe_kwargs,
    )
    config = Gemma4Config(text_config=text_config)
    if device == "meta":
        with torch.device("meta"):
            return Gemma4ForConditionalGeneration(config)
    return Gemma4ForConditionalGeneration(config)


@pytest.mark.unit
class TestGemma4Mappings:
    def test_registry_entries_use_gemma4_builder(self):
        for model_name in (
            "Gemma4ForConditionalGeneration",
            "Gemma4UnifiedForConditionalGeneration",
        ):
            assert AWQ_DYNAMIC_MAPPING_REGISTRY[model_name] is build_gemma4_mappings

    def test_builds_sliding_and_full_scoped_mappings(self):
        model = _make_tiny_gemma4()
        mappings = build_gemma4_mappings(model)
        assert mappings is not None
        assert len(mappings) == 4

        # Sliding attention layers 0-4: input_layernorm -> q/k/v_proj
        sliding_mapping = mappings[0]
        assert sliding_mapping.smooth_layer.endswith(
            "layers\\.(0|1|2|3|4)\\.input_layernorm$"
        )
        assert len(sliding_mapping.balance_layers) == 3

        # Full attention layer 5: k == v, so only q/k_proj are balanced
        full_mapping = mappings[1]
        assert full_mapping.smooth_layer.endswith("layers\\.(5)\\.input_layernorm$")
        assert len(full_mapping.balance_layers) == 2

        # Dense MLP: pre_feedforward_layernorm -> mlp gate/up_proj
        mlp_mapping = mappings[2]
        assert mlp_mapping.smooth_layer.endswith("pre_feedforward_layernorm$")
        assert all("mlp" in balance for balance in mlp_mapping.balance_layers)
        assert not any("experts" in balance for balance in mlp_mapping.balance_layers)

    def test_v_proj_only_balanced_on_sliding_layers(self):
        model = _make_tiny_gemma4()
        mappings = build_gemma4_mappings(model)

        # the structure the mappings assume: v_proj only exists where k != v
        names = {name for name, _ in model.named_modules()}
        assert "model.language_model.layers.0.self_attn.v_proj" in names
        assert "model.language_model.layers.5.self_attn.v_proj" not in names

        assert any("v_proj" in b for b in mappings[0].balance_layers)
        assert not any("v_proj" in b for b in mappings[1].balance_layers)

    def test_mappings_resolve_one_group_per_layer(self):
        model = _make_tiny_gemma4()
        mappings = build_gemma4_mappings(model)

        # sliding, full, dense MLP, up -> down
        expected_groups = [
            GEMMA4_NUM_SLIDING_LAYERS,
            GEMMA4_NUM_LAYERS - GEMMA4_NUM_SLIDING_LAYERS,
            GEMMA4_NUM_LAYERS,
            GEMMA4_NUM_LAYERS,
        ]
        for mapping, expected in zip(mappings, expected_groups):
            groups = list(
                match_modules_set(
                    model, (mapping.smooth_layer, *mapping.balance_layers)
                )
            )
            assert len(groups) == expected, mapping.smooth_layer
            for group in groups:
                assert len(group[0]) == 1, "each mapping needs exactly one smooth layer"
                assert all(len(balance) == 1 for balance in group[1:])

    def test_moe_model_balances_experts_via_second_prenorm(self):
        from llmcompressor.modeling.restructures.moe.linearize import linearize_moe

        # linearize_moe is not meta-device compatible; the tiny model is cheap on cpu
        model = _make_tiny_gemma4(moe=True, device="cpu")
        linearize_moe(model)

        mappings = build_gemma4_mappings(model)
        assert mappings is not None
        assert len(mappings) == 5

        # experts are only reachable through pre_feedforward_layernorm_2
        expert_mapping = mappings[3]
        assert expert_mapping.smooth_layer.endswith("pre_feedforward_layernorm_2$")
        assert all("experts" in b for b in expert_mapping.balance_layers)

        # the dense MLP mapping must not pull in expert weights
        mlp_mapping = mappings[2]
        assert mlp_mapping.smooth_layer.endswith("pre_feedforward_layernorm$")
        assert all("mlp" in b for b in mlp_mapping.balance_layers)
        assert not any("experts" in b for b in mlp_mapping.balance_layers)

        groups = list(
            match_modules_set(
                model, (expert_mapping.smooth_layer, *expert_mapping.balance_layers)
            )
        )
        assert len(groups) == GEMMA4_NUM_LAYERS
        # every expert of a layer is balanced against its pre_feedforward_layernorm_2
        for group in groups:
            assert len(group[0]) == 1
            assert all(len(balance) == GEMMA4_NUM_EXPERTS for balance in group[1:])

    def test_layer_types_shorter_than_num_layers_is_handled(self):
        model = _make_tiny_gemma4()
        # a truncated layer_types must not raise an IndexError
        model.config.text_config.layer_types = ["sliding_attention"]
        mappings = build_gemma4_mappings(model)
        assert mappings is not None
        # only layer 0 is mapped as a sliding attention layer
        assert mappings[0].smooth_layer.endswith("layers\\.(0)\\.input_layernorm$")


@pytest.mark.unit
class TestMoeDetectionInMappings:
    def test_moe_model_gets_expert_mlp_mappings(self):
        model = _make_hybrid_model(moe=True, num_experts=4)
        mappings = build_hybrid_attention_mappings(model)
        assert mappings is not None
        mlp_mapping = mappings[2]
        assert any("experts" in b for b in mlp_mapping.balance_layers)

    def test_dense_model_gets_simple_mlp_mappings(self):
        model = _make_hybrid_model(moe=False)
        mappings = build_hybrid_attention_mappings(model)
        assert mappings is not None
        mlp_mapping = mappings[2]
        assert not any("experts" in b for b in mlp_mapping.balance_layers)


@pytest.mark.unit
class TestBuildHybridAttentionMappings:
    def test_qwen3_5_dense(self):
        """Qwen3.5-style: 8 layers, dense MLP, 4 separate linear projections."""
        model = _make_hybrid_model(
            num_layers=8,
            linear_proj_names=("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a"),
            moe=False,
        )
        mappings = build_hybrid_attention_mappings(model)
        assert mappings is not None
        assert len(mappings) == 4

        # Full attention: layers 3, 7
        full_attn_mapping = mappings[0]
        assert "3|7" in full_attn_mapping.smooth_layer
        assert len(full_attn_mapping.balance_layers) == 3  # q, k, v

        # Linear attention: layers 0,1,2,4,5,6
        linear_mapping = mappings[1]
        assert "0|1|2|4|5|6" in linear_mapping.smooth_layer
        assert len(linear_mapping.balance_layers) == 4  # qkv, z, b, a

        # MLP: dense
        mlp_mapping = mappings[2]
        assert any("gate_proj" in b for b in mlp_mapping.balance_layers)
        assert not any("experts" in b for b in mlp_mapping.balance_layers)

    def test_qwen3next_moe(self):
        """Qwen3Next-style: MoE, 2 fused linear projections."""
        model = _make_hybrid_model(
            num_layers=8,
            linear_proj_names=("in_proj_qkvz", "in_proj_ba"),
            moe=True,
            num_experts=4,
        )
        mappings = build_hybrid_attention_mappings(model)
        assert mappings is not None

        linear_mapping = mappings[1]
        assert len(linear_mapping.balance_layers) == 2  # qkvz, ba

        mlp_mapping = mappings[2]
        assert any("experts" in b for b in mlp_mapping.balance_layers)
        assert any("shared_expert" in b for b in mlp_mapping.balance_layers)

    def test_returns_none_for_standard_model(self):
        model = _make_standard_model()
        assert build_hybrid_attention_mappings(model) is None

    def test_layer_indices_scale_with_model_size(self):
        """Verify dynamic indices work for different layer counts."""
        for num_layers in (24, 48, 64):
            model = _make_hybrid_model(num_layers=num_layers)
            mappings = build_hybrid_attention_mappings(model)
            assert mappings is not None

            full_re = mappings[0].smooth_layer
            linear_re = mappings[1].smooth_layer

            # Count indices in the regex
            full_count = full_re.count("|") + 1
            linear_count = linear_re.count("|") + 1

            expected_full = num_layers // 4
            expected_linear = num_layers - expected_full
            assert full_count == expected_full
            assert linear_count == expected_linear


@pytest.mark.unit
class TestGetLayerMappingsFromModel:
    def test_dynamic_registry_model_uses_dynamic_path(self):
        model = _make_hybrid_model(num_layers=8)
        # Fake the class name to match a dynamic registry entry
        model.__class__ = type(
            "Qwen3_5ForConditionalGeneration", (model.__class__,), {}
        )
        assert model.__class__.__name__ in AWQ_DYNAMIC_MAPPING_REGISTRY
        mappings = get_layer_mappings_from_model(model)
        assert len(mappings) == 4
        assert any("|" in m.smooth_layer for m in mappings)

    def test_static_registry_model_uses_static_path(self):
        model = _make_standard_model()
        model.__class__ = type("LlamaForCausalLM", (model.__class__,), {})
        mappings = get_layer_mappings_from_model(model)
        assert len(mappings) == 4
        assert not any("|" in m.smooth_layer for m in mappings)

    def test_nanbeige_model_uses_static_default_mappings(self):
        model = _make_standard_model()
        model.__class__ = type("NanbeigeForCausalLM", (model.__class__,), {})

        model_name = model.__class__.__name__

        assert AWQ_MAPPING_REGISTRY[model_name] == default_mappings
        assert get_layer_mappings_from_model(model) == default_mappings

    def test_unknown_model_gets_default_mappings(self):
        model = _make_standard_model()
        model.__class__ = type("SomeNewModelNobodyKnows", (model.__class__,), {})
        mappings = get_layer_mappings_from_model(model)
        assert len(mappings) == 4
        assert not any("|" in m.smooth_layer for m in mappings)

    def test_vl_model_reads_text_config(self):
        model = _make_hybrid_model(num_layers=4, use_text_config=True)
        model.__class__ = type(
            "Qwen3_5ForConditionalGeneration", (model.__class__,), {}
        )
        mappings = get_layer_mappings_from_model(model)
        assert mappings is not None
        assert len(mappings) == 4


QWEN2_5_VL_TEXT_LAYERS = 2  # tiny model, only for resolution checks -- not accuracy
QWEN2_5_VL_VISION_BLOCKS = 2


def _make_tiny_qwen2_5_vl():
    """Build a tiny Qwen2.5-VL on the meta device -- no hub download, no weights.

    Both the text layers and the vision blocks are >1: the vision blocks are what
    make the MLP mapping collapse, so a single-block config would not reproduce it.
    """
    import torch
    from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration

    config = Qwen2_5_VLConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=QWEN2_5_VL_TEXT_LAYERS,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=64,
        vision_config={
            "depth": QWEN2_5_VL_VISION_BLOCKS,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_heads": 2,
            "in_chans": 3,
            "patch_size": 14,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
            "out_hidden_size": 64,
        },
    )
    with torch.device("meta"):
        model = Qwen2_5_VLForConditionalGeneration(config)
    return model


def _mlp_mapping(mappings):
    """The `post_attention_layernorm -> gate/up` entry, which is the one that breaks."""
    return next(
        mapping
        for mapping in mappings
        if "post_attention_layernorm" in mapping.smooth_layer
        and any("gate_proj" in layer for layer in mapping.balance_layers)
    )


class TestQwen2_5_VLMappings:
    def test_registry_points_to_vl_specific_mappings(self):
        from llmcompressor.modifiers.transform.awq.mappings import (
            AWQ_MAPPING_REGISTRY,
            default_mappings,
        )

        entry = AWQ_MAPPING_REGISTRY["Qwen2_5_VLForConditionalGeneration"]
        assert entry is _qwen2_5_vl_mappings
        assert entry is not default_mappings

    def test_vision_tower_collides_only_on_mlp_names(self):
        """Only the MLP projections collide; the attention names do not.

        This is why the attention mappings can stay unscoped while the MLP ones
        must be scoped -- and it is the property that makes the fix minimal.
        """
        import re

        model = _make_tiny_qwen2_5_vl()
        names = [name for name, _ in model.named_modules()]

        def prefixes(pattern):
            hits = [n for n in names if re.search(pattern, n)]
            return {n.split(".blocks")[0].split(".layers")[0] for n in hits}

        # MLP projections exist in both the language model and the vision tower
        for pattern in (r"gate_proj$", r"up_proj$", r"down_proj$"):
            hits = [n for n in names if re.search(pattern, n)]
            assert any("visual." in n for n in hits), f"{pattern} should hit vision"
            assert any(
                "language_model." in n for n in hits
            ), f"{pattern} should hit text"

        # Attention projections only exist in the language model
        for pattern in (
            r"input_layernorm$",
            r"q_proj$",
            r"k_proj$",
            r"v_proj$",
            r"o_proj$",
        ):
            hits = [n for n in names if re.search(pattern, n)]
            assert hits, f"{pattern} matched nothing"
            assert not any(
                "visual." in n for n in hits
            ), f"{pattern} unexpectedly hits vision"

    def test_default_mappings_collapse_on_vl_tree(self):
        """Pin the bug: default_mappings' MLP entry collapses into a single group.

        If upstream ever fixes this another way (e.g. by threading the ignore list
        into match_modules_set), this test fails and the registry entry added here
        can be dropped.
        """
        from llmcompressor.modifiers.transform.awq.mappings import default_mappings

        model = _make_tiny_qwen2_5_vl()
        mapping = _mlp_mapping(default_mappings)

        groups = list(
            match_modules_set(model, (mapping.smooth_layer, *mapping.balance_layers))
        )
        assert groups, "default_mappings should match something"
        assert len(groups) == 1 and len(groups[0][0]) > 1, (
            "default_mappings did not collapse on this tree -- upstream may have fixed "
            "the underlying issue another way, making this mapping entry unnecessary"
        )

        # The collapse is caused by the vision tower being pulled into the balance set
        module_to_name = {module: name for name, module in model.named_modules()}
        balance_names = [
            module_to_name[module] for sub in groups[0][1:] for module in sub
        ]
        assert any("visual." in name for name in balance_names)

    def test_vl_mappings_resolve_one_group_per_layer(self):
        """The fix: every mapping resolves to one group of one module per target."""
        from llmcompressor.modifiers.transform.awq.mappings import _qwen2_5_vl_mappings

        model = _make_tiny_qwen2_5_vl()
        assert len(_qwen2_5_vl_mappings) == 4

        for mapping in _qwen2_5_vl_mappings:
            groups = list(
                match_modules_set(
                    model, (mapping.smooth_layer, *mapping.balance_layers)
                )
            )
            assert len(groups) == QWEN2_5_VL_TEXT_LAYERS, (
                f"{mapping.smooth_layer}: expected one group per decoder layer, "
                f"got {len(groups)} (1 means the resolution collapsed)"
            )
            for smooth, *balances in groups:
                assert len(smooth) == 1, "each mapping needs exactly one smooth layer"
                assert all(len(balance) == 1 for balance in balances)

    def test_vision_tower_is_untouched_by_vl_mappings(self):
        """No vision module may end up in any resolved group."""
        import re

        from llmcompressor.modifiers.transform.awq.mappings import _qwen2_5_vl_mappings

        model = _make_tiny_qwen2_5_vl()
        module_to_name = {module: name for name, module in model.named_modules()}

        for mapping in _qwen2_5_vl_mappings:
            for group in match_modules_set(
                model, (mapping.smooth_layer, *mapping.balance_layers)
            ):
                for sub in group:
                    for module in sub:
                        name = module_to_name[module]
                        assert not re.search(
                            r"visual\.", name
                        ), f"vision module was included: {name}"


QWEN4_ARCHITECTURES = (
    "Qwen4ForCausalLM",
    "Qwen4ForConditionalGeneration",
    "Qwen4MoeForCausalLM",
    "Qwen4MoeForConditionalGeneration",
    "Qwen4ExpForCausalLM",
    "Qwen4ExpForConditionalGeneration",
)

_QWEN4_ARCH_SPECS = {
    "Qwen4ForCausalLM": ("Qwen4TextConfig", None, False),
    "Qwen4ForConditionalGeneration": ("Qwen4TextConfig", "Qwen4Config", False),
    "Qwen4MoeForCausalLM": ("Qwen4MoeTextConfig", None, True),
    "Qwen4MoeForConditionalGeneration": ("Qwen4MoeTextConfig", "Qwen4MoeConfig", True),
    "Qwen4ExpForCausalLM": ("Qwen4ExpTextConfig", None, True),
    "Qwen4ExpForConditionalGeneration": ("Qwen4ExpTextConfig", "Qwen4ExpConfig", True),
}

_QWEN4_GROUP16_SCHEME = QuantizationScheme(
    targets=["Linear"],
    weights=QuantizationArgs(
        num_bits=4,
        type=QuantizationType.INT,
        strategy=QuantizationStrategy.GROUP,
        group_size=16,
        symmetric=False,
        dynamic=False,
    ),
)


def _make_qwen4_stub():
    """Minimal 2-layer hybrid MoE+VL Qwen4-shaped tree (no layernorms)."""
    h, kv = 64, 32

    def ffn():
        return torch.nn.ModuleDict(
            {
                "gate_proj": Linear(h, h),
                "up_proj": Linear(h, h),
                "down_proj": Linear(h, h),
            }
        )

    layers = [
        torch.nn.ModuleDict(
            {
                "attn_hyper_connection": torch.nn.ModuleDict(
                    {"input_mix_weight_down": Linear(h * 4, 16)}
                ),
                "linear_attn": torch.nn.ModuleDict(
                    {"in_proj_qkv": Linear(h, h * 2), "out_proj": Linear(h, h)}
                ),
                "mlp": torch.nn.ModuleDict(
                    {
                        "experts": torch.nn.ModuleList([ffn(), ffn()]),
                        "shared_expert": ffn(),
                    }
                ),
            }
        ),
        torch.nn.ModuleDict(
            {
                "ple": torch.nn.ModuleDict(
                    {"key_proj": Linear(h, h * 4), "value_proj": Linear(h, h)}
                ),
                "self_attn": torch.nn.ModuleDict(
                    {
                        "q_proj": Linear(h, h * 2),
                        "k_proj": Linear(h, kv),
                        "v_proj": Linear(h, kv),
                        "o_proj": Linear(h, h),
                    }
                ),
                "mlp": torch.nn.ModuleDict(
                    {
                        "experts": torch.nn.ModuleList([ffn(), ffn()]),
                        "shared_expert": ffn(),
                    }
                ),
            }
        ),
    ]
    visual = torch.nn.ModuleDict(
        {
            "blocks": torch.nn.ModuleList(
                [
                    torch.nn.ModuleDict(
                        {
                            "attn": torch.nn.ModuleDict(
                                {"qkv": Linear(32, 96), "proj": Linear(32, 32)}
                            ),
                            "mlp": torch.nn.ModuleDict(
                                {
                                    "linear_fc1": Linear(32, 64),
                                    "linear_fc2": Linear(64, 32),
                                }
                            ),
                        }
                    )
                ]
            )
        }
    )
    model = torch.nn.ModuleDict(
        {
            "model": torch.nn.ModuleDict(
                {
                    "language_model": torch.nn.ModuleDict(
                        {"layers": torch.nn.ModuleList(layers)}
                    ),
                    "visual": visual,
                }
            )
        }
    )
    text_cfg = type(
        "Config",
        (),
        {"num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16},
    )()
    model.config = type(
        "Config",
        (),
        {"text_config": text_cfg, "get_text_config": lambda self: self.text_config},
    )()
    model.__class__ = type("Qwen4MoeForConditionalGeneration", (model.__class__,), {})
    return model


def _make_tiny_qwen4(arch: str, *, num_experts_per_tok: int = 1):
    """Build a real tiny transformers Qwen4* model, skipping if absent."""
    text_cfg_name, top_cfg_name, is_moe = _QWEN4_ARCH_SPECS[arch]
    model_cls = getattr(transformers, arch, None)
    text_cfg_cls = getattr(transformers, text_cfg_name, None)
    top_cfg_cls = getattr(transformers, top_cfg_name, None) if top_cfg_name else None
    if model_cls is None or text_cfg_cls is None or (top_cfg_name and not top_cfg_cls):
        pytest.skip(f"installed transformers has no {arch} model definition")

    text_kwargs = dict(
        vocab_size=64,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        layer_types=["linear_attention", "full_attention"],
        max_position_embeddings=64,
        hc_count=4,
        hc_lowrank=16,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=16,
        indexer_budget=32,
        indexer_compress_ratio=4,
    )
    if is_moe:
        text_kwargs.update(
            num_experts=2,
            num_experts_per_tok=num_experts_per_tok,
            moe_intermediate_size=64,
            shared_expert_intermediate_size=64,
            ple_layer_ids=[1],
            ple_embed_dim=32,
            ple_conv_kernel_size=4,
            ngram_size=2,
            heads_per_ngram=2,
            ngram_vocab_size_base=64,
            make_ngram_vocab_size_divisible_by=16,
            split_ngram_parts=2,
        )
    else:
        text_kwargs["intermediate_size"] = 128

    text_cfg = text_cfg_cls(**text_kwargs)
    if top_cfg_cls is not None:
        config = top_cfg_cls(
            text_config=text_cfg.to_dict(),
            vision_config=dict(
                depth=1,
                hidden_size=32,
                intermediate_size=64,
                num_heads=2,
                in_channels=3,
                patch_size=14,
                spatial_merge_size=2,
                temporal_patch_size=2,
                out_hidden_size=64,
            ),
        )
    else:
        config = text_cfg

    model = model_cls(config)
    if is_moe:
        from llmcompressor.modeling.moe.linearize import linearize_moe

        linearize_moe(model)
    return model, is_moe


@pytest.mark.unit
class TestQwen4Mappings:
    @pytest.mark.parametrize("arch", QWEN4_ARCHITECTURES)
    def test_all_qwen4_architectures_registered(self, arch):
        model = type(arch, (torch.nn.Module,), {})()
        assert AWQ_MAPPING_REGISTRY[arch] is _exaone4_mappings
        assert get_layer_mappings_from_model(model) is _exaone4_mappings

    def test_default_mappings_crash_without_layernorms(self):
        model = _make_qwen4_stub()

        with pytest.raises(ValueError, match="input_layernorm"):
            list(
                match_modules_set(
                    model,
                    (
                        default_mappings[0].smooth_layer,
                        *default_mappings[0].balance_layers,
                    ),
                )
            )

        with pytest.raises(ValueError, match="post_attention_layernorm"):
            list(
                match_modules_set(
                    model,
                    (
                        default_mappings[2].smooth_layer,
                        *default_mappings[2].balance_layers,
                    ),
                )
            )

    def test_qwen4_mappings_resolve_without_collisions(self):
        model = _make_qwen4_stub()
        apply_quantization_config(
            model,
            config=QuantizationModifier(
                config_groups={"group_0": _QWEN4_GROUP16_SCHEME},
                ignore=["re:.*visual.*"],
            ).resolve_quantization_config(),
        )

        awq_default = AWQModifier(grouped_query_smoothing=False)
        awq_default.on_initialize(State(model=model))
        assert awq_default.mappings is _exaone4_mappings
        awq_default._set_resolved_mappings(model)
        assert len(awq_default._resolved_mappings) == 6

        awq_gqa = AWQModifier(grouped_query_smoothing=True)
        awq_gqa.on_initialize(State(model=model))
        awq_gqa._set_resolved_mappings(model)
        assert len(awq_gqa._resolved_mappings) == 7
        for rm in awq_gqa._resolved_mappings:
            assert all(
                bad not in rm.smooth_name
                for bad in ("visual.", "linear_attn.", "hyper_connection", ".ple.")
            )
        gqa_resolved = [rm for rm in awq_gqa._resolved_mappings if rm.is_gqa]
        assert len(gqa_resolved) == 1 and gqa_resolved[0].gqa_dim == 16

    @pytest.mark.parametrize("arch", QWEN4_ARCHITECTURES)
    def test_real_transformers_qwen4_models_resolve(self, arch):
        model, is_moe = _make_tiny_qwen4(arch)
        expected_v, expected_up = 1, 6 if is_moe else 2

        with pytest.raises(ValueError, match="input_layernorm"):
            list(
                match_modules_set(
                    model,
                    (
                        default_mappings[0].smooth_layer,
                        *default_mappings[0].balance_layers,
                    ),
                )
            )

        apply_quantization_config(
            model,
            config=QuantizationModifier(
                config_groups={"group_0": _QWEN4_GROUP16_SCHEME},
                ignore=["lm_head", "re:.*visual.*"],
            ).resolve_quantization_config(),
        )

        awq_default = AWQModifier(grouped_query_smoothing=False)
        awq_default.on_initialize(State(model=model))
        assert awq_default.mappings is _exaone4_mappings
        awq_default._set_resolved_mappings(model)
        assert len(awq_default._resolved_mappings) == expected_up

        awq_gqa = AWQModifier(grouped_query_smoothing=True)
        awq_gqa.on_initialize(State(model=model))
        awq_gqa._set_resolved_mappings(model)
        assert len(awq_gqa._resolved_mappings) == expected_v + expected_up
        assert all("visual." not in rm.smooth_name for rm in awq_gqa._resolved_mappings)

    @pytest.mark.parametrize("arch", ("Qwen4ForCausalLM", "Qwen4ExpForCausalLM"))
    @torch.no_grad()
    def test_real_transformers_qwen4_smoothing_invariance(self, arch):
        """AWQ smoothing preserves FP logits across gated QSA and SwiGLU/MoE."""
        torch.manual_seed(0)
        model, is_moe = _make_tiny_qwen4(arch, num_experts_per_tok=2)
        model.eval()

        apply_quantization_config(
            model,
            config=QuantizationModifier(
                config_groups={"group_0": _QWEN4_GROUP16_SCHEME},
                ignore=["lm_head"],
            ).resolve_quantization_config(),
        )
        for module in model.modules():
            module.quantization_enabled = False

        awq = AWQModifier(grouped_query_smoothing=True, offload_device=None)
        awq.on_initialize(State(model=model))
        awq._set_resolved_mappings(model)

        qsa_o_proj = model.model.layers[1].self_attn.o_proj
        down_proj = (
            model.model.layers[0].mlp.experts[0].down_proj
            if is_moe
            else model.model.layers[0].mlp.down_proj
        )
        orig_o_weight = qsa_o_proj.weight.clone()
        orig_down_weight = down_proj.weight.clone()

        input_ids = torch.randint(0, 64, (2, 8))
        awq._setup_activation_cache_hooks()
        try:
            expected_logits = model(input_ids=input_ids).logits
        finally:
            awq.remove_hooks()

        awq._apply_smoothing(model)

        assert not torch.allclose(qsa_o_proj.weight, orig_o_weight)
        assert not torch.allclose(down_proj.weight, orig_down_weight)
        actual_logits = model(input_ids=input_ids).logits
        torch.testing.assert_close(actual_logits, expected_logits, atol=1e-5, rtol=1e-5)
        assert not awq._parent_args_cache
        assert not awq._smooth_activation_stats
