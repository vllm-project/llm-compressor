from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from llmcompressor.modifiers.transform.smoothquant.dynamic_mappings import (
    SMOOTHQUANT_DYNAMIC_MAPPING_REGISTRY,
    build_qwen3_5_dense_smoothquant_mappings,
    build_qwen3_5_moe_smoothquant_mappings,
    get_layer_mappings_from_model,
)
from llmcompressor.modifiers.transform.smoothquant.utils import (
    COHERE2_MOE_SMOOTHQUANT_MAPPINGS,
    COHERE_SMOOTHQUANT_MAPPINGS,
    DEEPSEEK_V2_SMOOTHQUANT_MAPPINGS,
    DEFAULT_SMOOTHQUANT_MAPPINGS,
    MAPPINGS_REGISTRY,
    PHI3_VISION_SMOOTHQUANT_MAPPINGS,
    get_layer_mappings_from_architecture,
    handle_mapping_resolution_errors,
)

smoothquant_dynamic_mappings = (
    "llmcompressor.modifiers.transform.smoothquant.dynamic_mappings"
)
smoothquant_utils = "llmcompressor.modifiers.transform.smoothquant.utils"


@pytest.mark.unit
def test_handle_mapping_resolution_errors():
    README_LOCATION = (
        "https://github.com/vllm-project/llm-compressor/tree/main/"
        "src/llmcompressor/modifiers/transform/smoothquant"
    )

    @handle_mapping_resolution_errors
    def func_that_raises_exception():
        raise ValueError("An error occurred")

    with pytest.raises(RuntimeError) as excinfo:
        func_that_raises_exception()

    assert "Error resolving mappings for given architecture." in str(excinfo.value)
    assert "Please refer to the README at" in str(excinfo.value)
    assert README_LOCATION in str(excinfo.value)


@pytest.mark.unit
@patch(
    f"{smoothquant_utils}.MAPPINGS_REGISTRY", {"arch1": "mapping1", "arch2": "mapping2"}
)
@patch(f"{smoothquant_utils}.DEFAULT_SMOOTHQUANT_MAPPINGS", "default_mapping")
def test_get_layer_mappings_from_architecture():
    # Test when architecture is in MAPPINGS_REGISTRY
    assert get_layer_mappings_from_architecture("arch1") == "mapping1"

    # Test when architecture is not in MAPPINGS_REGISTRY
    assert get_layer_mappings_from_architecture("arch3") == "default_mapping"


@pytest.mark.unit
@pytest.mark.parametrize(
    "architecture,expected_mappings",
    [
        ("CohereForCausalLM", COHERE_SMOOTHQUANT_MAPPINGS),
        ("Cohere2ForCausalLM", COHERE_SMOOTHQUANT_MAPPINGS),
        ("Cohere2MoeForCausalLM", COHERE2_MOE_SMOOTHQUANT_MAPPINGS),
        ("Cohere2VisionForConditionalGeneration", COHERE_SMOOTHQUANT_MAPPINGS),
    ],
)
def test_new_architecture_mappings_resolve(architecture, expected_mappings):
    assert architecture in MAPPINGS_REGISTRY
    resolved = get_layer_mappings_from_architecture(architecture)
    assert resolved is expected_mappings
    assert resolved is not DEFAULT_SMOOTHQUANT_MAPPINGS


@pytest.mark.unit
@pytest.mark.parametrize(
    "architecture,expected_mappings",
    [
        ("DeepseekV3ForCausalLM", DEEPSEEK_V2_SMOOTHQUANT_MAPPINGS),
        ("Glm4MoeLiteForCausalLM", DEEPSEEK_V2_SMOOTHQUANT_MAPPINGS),
        ("Phi3ForCausalLM", PHI3_VISION_SMOOTHQUANT_MAPPINGS),
    ],
)
def test_specialized_architecture_overrides_default(architecture, expected_mappings):
    assert architecture in MAPPINGS_REGISTRY
    resolved = get_layer_mappings_from_architecture(architecture)
    assert resolved is expected_mappings
    assert resolved is not DEFAULT_SMOOTHQUANT_MAPPINGS


@pytest.mark.unit
def test_build_qwen3_5_moe_smoothquant_mappings_uses_text_config_layer_types():
    model = type("Qwen3_5MoeForConditionalGeneration", (), {})()
    model.config = SimpleNamespace(
        text_config=SimpleNamespace(
            layer_types=[
                "linear_attention",
                "full_attention",
                "linear_attention",
                "full_attention",
            ]
        )
    )

    mappings = build_qwen3_5_moe_smoothquant_mappings(model)

    assert mappings[0].smooth_layers == "re:.*layers\\.(1|3)\\.input_layernorm$"
    assert mappings[0].balance_layers == [
        "re:.*self_attn\\.q_proj$",
        "re:.*self_attn\\.k_proj$",
        "re:.*self_attn\\.v_proj$",
    ]
    assert mappings[1].smooth_layers == "re:.*post_attention_layernorm$"
    assert mappings[1].balance_layers == [
        "re:.*mlp\\.shared_expert\\.gate_proj$",
        "re:.*mlp\\.shared_expert\\.up_proj$",
    ]


@pytest.mark.unit
def test_build_qwen3_5_dense_smoothquant_mappings_uses_dense_mlp_layers():
    model = type("Qwen3_5ForCausalLM", (), {})()
    model.config = SimpleNamespace(
        text_config=SimpleNamespace(
            layer_types=[
                "linear_attention",
                "full_attention",
                "linear_attention",
                "full_attention",
            ]
        )
    )

    mappings = build_qwen3_5_dense_smoothquant_mappings(model)

    assert mappings[0].smooth_layers == "re:.*layers\\.(1|3)\\.input_layernorm$"
    assert mappings[1].smooth_layers == "re:.*post_attention_layernorm$"
    assert mappings[1].balance_layers == [
        "re:.*mlp\\.gate_proj$",
        "re:.*mlp\\.up_proj$",
    ]


@pytest.mark.unit
def test_build_qwen3_5_moe_smoothquant_mappings_requires_layer_types():
    model = type("Qwen3_5MoeForConditionalGeneration", (), {})()
    model.config = SimpleNamespace(text_config=SimpleNamespace(layer_types=None))

    with pytest.raises(ValueError, match="layer_types"):
        build_qwen3_5_moe_smoothquant_mappings(model)


@pytest.mark.unit
def test_get_layer_mappings_from_model_uses_dynamic_registry():
    model = type("Qwen3_5MoeForConditionalGeneration", (), {})()
    model.config = SimpleNamespace(
        text_config=SimpleNamespace(layer_types=["full_attention"])
    )

    mappings = get_layer_mappings_from_model(model)

    assert model.__class__.__name__ in SMOOTHQUANT_DYNAMIC_MAPPING_REGISTRY
    assert mappings[0].smooth_layers == "re:.*layers\\.(0)\\.input_layernorm$"


@pytest.mark.unit
@pytest.mark.parametrize(
    ("architecture", "expected_balance_layers"),
    [
        (
            "Qwen3_5ForCausalLM",
            ["re:.*mlp\\.gate_proj$", "re:.*mlp\\.up_proj$"],
        ),
        (
            "Qwen3_5ForConditionalGeneration",
            ["re:.*mlp\\.gate_proj$", "re:.*mlp\\.up_proj$"],
        ),
        (
            "Qwen3_5MoeForCausalLM",
            [
                "re:.*mlp\\.shared_expert\\.gate_proj$",
                "re:.*mlp\\.shared_expert\\.up_proj$",
            ],
        ),
        (
            "Qwen3_5MoeForConditionalGeneration",
            [
                "re:.*mlp\\.shared_expert\\.gate_proj$",
                "re:.*mlp\\.shared_expert\\.up_proj$",
            ],
        ),
    ],
)
def test_qwen3_5_architectures_use_dynamic_registry(
    architecture, expected_balance_layers
):
    model = type(architecture, (), {})()
    model.config = SimpleNamespace(
        text_config=SimpleNamespace(layer_types=["linear_attention", "full_attention"])
    )

    mappings = get_layer_mappings_from_model(model)

    assert architecture in SMOOTHQUANT_DYNAMIC_MAPPING_REGISTRY
    assert mappings[0].smooth_layers == "re:.*layers\\.(1)\\.input_layernorm$"
    assert mappings[1].balance_layers == expected_balance_layers


@pytest.mark.unit
@patch(
    f"{smoothquant_dynamic_mappings}.MAPPINGS_REGISTRY",
    {"arch1": "mapping1", "arch2": "mapping2"},
)
@patch(
    f"{smoothquant_dynamic_mappings}.DEFAULT_SMOOTHQUANT_MAPPINGS", "default_mapping"
)
@patch(f"{smoothquant_dynamic_mappings}.SMOOTHQUANT_DYNAMIC_MAPPING_REGISTRY", {})
def test_get_layer_mappings_from_model_falls_back_to_static_and_default():
    arch1 = type("arch1", (), {})()
    arch3 = type("arch3", (), {})()

    assert get_layer_mappings_from_model(arch1) == "mapping1"
    assert get_layer_mappings_from_model(arch3) == "default_mapping"


@pytest.mark.unit
def test_granite_for_causal_lm_in_registry():
    """Sanity: GraniteForCausalLM is wired to the standard default mapping."""
    assert "GraniteForCausalLM" in MAPPINGS_REGISTRY
    assert (
        get_layer_mappings_from_architecture("GraniteForCausalLM")
        is DEFAULT_SMOOTHQUANT_MAPPINGS
    )


@pytest.mark.unit
def test_granite_default_mapping_regex_matches_real_module_tree():
    """Construct GraniteForCausalLM on the meta device with a tiny config
    and assert DEFAULT_SMOOTHQUANT_MAPPINGS' regex matches expected
    attention + MLP modules per layer. No HF Hub downloads, no weight
    allocation. Validates the registry entry added in this PR.
    """
    import re

    import torch
    from transformers import GraniteConfig, GraniteForCausalLM

    config = GraniteConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=100,
    )
    with torch.device("meta"):
        model = GraniteForCausalLM(config)

    module_names = [name for name, _ in model.named_modules()]

    for layer_map in DEFAULT_SMOOTHQUANT_MAPPINGS:
        smooth_pat = layer_map.smooth_layers.removeprefix("re:")
        smooth_re = re.compile(smooth_pat)
        smooth_hits = [n for n in module_names if smooth_re.search(n)]
        assert smooth_hits, (
            f"GraniteForCausalLM: smooth pattern {smooth_pat!r} matched no "
            f"modules; sample names: {module_names[:20]}"
        )
        for balance_pat_raw in layer_map.balance_layers:
            balance_pat = balance_pat_raw.removeprefix("re:")
            balance_re = re.compile(balance_pat)
            balance_hits = [n for n in module_names if balance_re.search(n)]
            assert balance_hits, (
                f"GraniteForCausalLM: balance pattern {balance_pat!r} matched "
                f"no modules; sample names: {module_names[:20]}"
            )


@pytest.mark.unit
def test_glm4_moe_lite_mapping_regex_matches_real_module_tree():
    """Glm4MoeLiteForCausalLM has no SmoothQuant entry, so it silently fell
    back to DEFAULT_SMOOTHQUANT_MAPPINGS' plain q_proj/k_proj/v_proj regex,
    which never matches this arch's MLA attention layer names
    (q_a_proj/kv_a_proj_with_mqa) -- attention smoothing was a silent no-op.

    Construct Glm4MoeLiteForCausalLM on the meta device with a tiny config
    and assert the newly-registered DEEPSEEK_V2_SMOOTHQUANT_MAPPINGS regex
    actually matches its real MLA attention module names. No HF Hub
    downloads, no weight allocation.
    """
    import re

    import torch
    from transformers import Glm4MoeLiteConfig, Glm4MoeLiteForCausalLM

    config = Glm4MoeLiteConfig(
        vocab_size=100,
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        n_shared_experts=1,
        n_routed_experts=4,
        num_experts_per_tok=2,
        kv_lora_rank=32,
        q_lora_rank=32,
        qk_rope_head_dim=8,
        v_head_dim=16,
        qk_nope_head_dim=8,
    )
    with torch.device("meta"):
        model = Glm4MoeLiteForCausalLM(config)

    module_names = [name for name, _ in model.named_modules()]

    assert get_layer_mappings_from_architecture("Glm4MoeLiteForCausalLM") is (
        DEEPSEEK_V2_SMOOTHQUANT_MAPPINGS
    )

    for layer_map in DEEPSEEK_V2_SMOOTHQUANT_MAPPINGS:
        smooth_pat = layer_map.smooth_layers.removeprefix("re:")
        smooth_re = re.compile(smooth_pat)
        smooth_hits = [n for n in module_names if smooth_re.search(n)]
        assert smooth_hits, (
            f"Glm4MoeLiteForCausalLM: smooth pattern {smooth_pat!r} matched "
            f"no modules; sample names: {module_names[:20]}"
        )
        for balance_pat_raw in layer_map.balance_layers:
            balance_pat = balance_pat_raw.removeprefix("re:")
            balance_re = re.compile(balance_pat)
            balance_hits = [n for n in module_names if balance_re.search(n)]
            assert balance_hits, (
                f"Glm4MoeLiteForCausalLM: balance pattern {balance_pat!r} "
                f"matched no modules; sample names: {module_names[:20]}"
            )

    # The previous fallback (DEFAULT_SMOOTHQUANT_MAPPINGS) is the actual bug:
    # its plain q_proj/k_proj/v_proj balance layers never match this arch's
    # MLA attention naming, so attention smoothing was silently a no-op.
    default_balance_pats = [
        p.removeprefix("re:")
        for m in DEFAULT_SMOOTHQUANT_MAPPINGS
        for p in m.balance_layers
    ]
    attn_module_names = [n for n in module_names if "self_attn" in n]
    for pat in default_balance_pats:
        compiled = re.compile(pat)
        hits = [n for n in attn_module_names if compiled.search(n)]
        assert not hits, (
            f"Glm4MoeLiteForCausalLM: DEFAULT_SMOOTHQUANT_MAPPINGS balance "
            f"pattern {pat!r} unexpectedly matched {hits} -- if this now "
            f"matches, the silent-fallback bug this test guards against may "
            f"no longer apply"
        )


@pytest.mark.unit
def test_nanbeige_default_mapping_regex_matches_standard_module_tree():
    """NanbeigeForCausalLM has a standard q/k/v/o + gate/up/down decoder layout
    (confirmed by the merged AWQ mapping PR #2966, which registers it under
    `default_mappings` there), but has no SmoothQuant registry entry, so it
    silently falls back to DEFAULT_SMOOTHQUANT_MAPPINGS anyway -- this PR
    makes that explicit rather than implicit.

    NanbeigeForCausalLM requires trust_remote_code and isn't importable from
    transformers directly, so -- following the same precedent as the merged
    AWQ PR's test (test_nanbeige_model_uses_static_default_mappings) -- build
    a minimal synthetic module tree with the documented standard layer names
    and confirm the regex matches it.
    """
    import re

    import torch

    layers = []
    for _ in range(2):
        layer = torch.nn.ModuleDict(
            {
                "self_attn": torch.nn.ModuleDict(
                    {
                        "q_proj": torch.nn.Linear(8, 8),
                        "k_proj": torch.nn.Linear(8, 8),
                        "v_proj": torch.nn.Linear(8, 8),
                        "o_proj": torch.nn.Linear(8, 8),
                    }
                ),
                "mlp": torch.nn.ModuleDict(
                    {
                        "gate_proj": torch.nn.Linear(8, 8),
                        "up_proj": torch.nn.Linear(8, 8),
                        "down_proj": torch.nn.Linear(8, 8),
                    }
                ),
                "input_layernorm": torch.nn.LayerNorm(8),
                "post_attention_layernorm": torch.nn.LayerNorm(8),
            }
        )
        layers.append(layer)
    model = torch.nn.ModuleDict({"layers": torch.nn.ModuleList(layers)})

    module_names = [name for name, _ in model.named_modules()]

    assert (
        get_layer_mappings_from_architecture("NanbeigeForCausalLM")
        is DEFAULT_SMOOTHQUANT_MAPPINGS
    )

    for layer_map in DEFAULT_SMOOTHQUANT_MAPPINGS:
        smooth_pat = layer_map.smooth_layers.removeprefix("re:")
        smooth_hits = [n for n in module_names if re.search(smooth_pat, n)]
        assert smooth_hits, (
            f"NanbeigeForCausalLM: smooth pattern {smooth_pat!r} matched no "
            f"modules; sample names: {module_names[:20]}"
        )
        for balance_pat_raw in layer_map.balance_layers:
            balance_pat = balance_pat_raw.removeprefix("re:")
            balance_hits = [n for n in module_names if re.search(balance_pat, n)]
            assert balance_hits, (
                f"NanbeigeForCausalLM: balance pattern {balance_pat!r} matched "
                f"no modules; sample names: {module_names[:20]}"
            )


_TINY_GEMMA_TEXT = dict(
    vocab_size=64,
    hidden_size=32,
    intermediate_size=64,
    num_hidden_layers=2,
    num_attention_heads=2,
    num_key_value_heads=1,
    head_dim=16,
)


def _tiny_gemma(model_type: str) -> torch.nn.Module:
    from transformers import (
        AutoConfig,
        AutoModelForCausalLM,
        Gemma3Config,
        Gemma3ForConditionalGeneration,
    )

    torch.manual_seed(0)
    if model_type == "gemma3":
        config = Gemma3Config(
            text_config=_TINY_GEMMA_TEXT,
            vision_config=dict(
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=1,
                num_attention_heads=2,
                image_size=28,
                patch_size=14,
            ),
            mm_tokens_per_image=4,
            image_token_index=63,
            boi_token_index=61,
            eoi_token_index=62,
        )
        return Gemma3ForConditionalGeneration(config).eval()

    config = AutoConfig.for_model(model_type, **_TINY_GEMMA_TEXT)
    return AutoModelForCausalLM.from_config(config).eval()


@pytest.mark.unit
@pytest.mark.parametrize("model_type", ["gemma2", "gemma3_text", "gemma3"])
def test_gemma_smooth_layer_output_feeds_balance_layers(model_type):
    """SmoothQuant divides the smooth layer's weight by the scales and multiplies
    the balance layers' weights by them. That is only an identity transform when
    the smooth layer's output is exactly the input of every balance layer.

    Gemma2/Gemma3 apply post_attention_layernorm to the attention output before
    the residual add; the MLP reads pre_feedforward_layernorm instead.
    """
    from llmcompressor.modifiers.transform.smoothquant.base import (
        SmoothQuantModifier,
    )

    model = _tiny_gemma(model_type)
    modifier = SmoothQuantModifier()
    modifier.mappings = modifier._infer_mappings_from_model(model)
    resolved = modifier._resolve_mappings(model)
    assert len(resolved) == 2 * _TINY_GEMMA_TEXT["num_hidden_layers"]

    outputs, inputs, handles = {}, {}, []
    for mapping in resolved:
        handles.append(
            mapping.smooth_layer.register_forward_hook(
                lambda mod, args, out: outputs.__setitem__(mod, out)
            )
        )
        for balance_layer in mapping.balance_layers:
            handles.append(
                balance_layer.register_forward_hook(
                    lambda mod, args, out: inputs.__setitem__(mod, args[0])
                )
            )

    with torch.no_grad():
        model(torch.randint(0, 64, (1, 8)))
    for handle in handles:
        handle.remove()

    for mapping in resolved:
        for balance_layer in mapping.balance_layers:
            assert torch.equal(outputs[mapping.smooth_layer], inputs[balance_layer]), (
                f"{mapping.smooth_name} does not feed a balance layer of its mapping"
            )
