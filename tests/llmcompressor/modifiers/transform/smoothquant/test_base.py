import pytest
import torch
from compressed_tensors.utils import getattr_chain
from transformers import AutoModelForCausalLM, AutoTokenizer

from llmcompressor import oneshot
from llmcompressor.core import State
from llmcompressor.modifiers.factory import ModifierFactory
from llmcompressor.modifiers.transform.smoothquant.base import (
    SmoothQuantModifier,
)


@pytest.mark.unit
@pytest.mark.usefixtures("setup_modifier_factory")
def test_smooth_quant_is_registered():
    smoothing_strength = 0.3
    mappings = [(["layer1", "layer2"], "layer3")]
    modifier = ModifierFactory.create(
        type_="SmoothQuantModifier",
        allow_experimental=False,
        allow_registered=True,
        smoothing_strength=smoothing_strength,
        mappings=mappings,
    )

    assert isinstance(
        modifier, SmoothQuantModifier
    ), "PyTorch SmoothQuant not registered"
    assert modifier.smoothing_strength == smoothing_strength
    assert modifier.mappings == mappings


@pytest.mark.unit
@pytest.mark.usefixtures("setup_modifier_factory")
def test_smooth_quant_defaults():
    default_sq = SmoothQuantModifier()
    assert default_sq.smoothing_strength == 0.5


@pytest.mark.unit
def test_override_defaults():
    strength = 0.7
    dummy_map = [(["layer1", "layer2"], "layer3")]
    non_default_sq = SmoothQuantModifier(
        smoothing_strength=strength, mappings=dummy_map
    )

    assert non_default_sq.smoothing_strength == strength
    assert non_default_sq.mappings == dummy_map


@pytest.mark.unit
def test_moe_all_experts_smoothed():
    """
    Test that SmoothQuant smooths ALL experts in MoE models, not just expert.0.

    Verifies that all experts are included in balance_layers when resolving
    mappings for MoE models with multiple experts.
    """
    num_experts = 8
    hidden_size = 256

    experts = torch.nn.ModuleList(
        [
            torch.nn.ModuleDict(
                {
                    "w1": torch.nn.Linear(hidden_size, hidden_size),
                    "w2": torch.nn.Linear(hidden_size, hidden_size),
                }
            )
            for _ in range(num_experts)
        ]
    )

    model = torch.nn.ModuleDict(
        {
            "layers": torch.nn.ModuleList(
                [
                    torch.nn.ModuleDict(
                        {
                            "input_layernorm": torch.nn.LayerNorm(hidden_size),
                            "mlp": torch.nn.ModuleDict(
                                {
                                    "gate": torch.nn.Linear(hidden_size, num_experts),
                                    "experts": experts,
                                }
                            ),
                        }
                    )
                ]
            )
        }
    )

    sq = SmoothQuantModifier(
        smoothing_strength=0.8,
        mappings=[(["re:.*experts.*w1"], "re:.*input_layernorm")],
        ignore=["re:.*gate"],
    )

    resolved_mappings = sq._resolve_mappings(model)

    assert len(resolved_mappings) == 1
    mapping = resolved_mappings[0]

    assert "input_layernorm" in mapping.smooth_name
    assert (
        len(mapping.balance_layers) == num_experts
    ), f"Expected {num_experts} balance layers, got {len(mapping.balance_layers)}"

    # Verify no duplicates
    balance_layer_ids = [id(layer) for layer in mapping.balance_layers]
    assert len(balance_layer_ids) == len(set(balance_layer_ids))

    # Verify correct layers
    expected_expert_w1s = {experts[i].w1 for i in range(num_experts)}
    assert set(mapping.balance_layers) == expected_expert_w1s


@pytest.mark.unit
def test_moe_multiple_layers_all_experts_smoothed():
    """
    Test SmoothQuant with multiple MoE layers to ensure all experts across
    all layers are smoothed correctly.
    """
    num_layers = 2
    num_experts = 4
    hidden_size = 128

    def create_moe_layer():
        experts = torch.nn.ModuleList(
            [
                torch.nn.ModuleDict(
                    {
                        "w1": torch.nn.Linear(hidden_size, hidden_size),
                        "w2": torch.nn.Linear(hidden_size, hidden_size),
                    }
                )
                for _ in range(num_experts)
            ]
        )

        return torch.nn.ModuleDict(
            {
                "input_layernorm": torch.nn.LayerNorm(hidden_size),
                "mlp": torch.nn.ModuleDict(
                    {
                        "gate": torch.nn.Linear(hidden_size, num_experts),
                        "experts": experts,
                    }
                ),
            }
        )

    model = torch.nn.ModuleDict(
        {"layers": torch.nn.ModuleList([create_moe_layer() for _ in range(num_layers)])}
    )

    sq = SmoothQuantModifier(
        smoothing_strength=0.8,
        mappings=[(["re:.*experts.*w1"], "re:.*input_layernorm")],
        ignore=["re:.*gate"],
    )

    resolved_mappings = sq._resolve_mappings(model)

    assert len(resolved_mappings) == num_layers

    for i, mapping in enumerate(resolved_mappings):
        assert len(mapping.balance_layers) == num_experts, (
            f"Layer {i}: Expected {num_experts} balance layers, "
            f"got {len(mapping.balance_layers)}"
        )

        # Verify all balance layers are unique
        balance_layer_ids = [id(layer) for layer in mapping.balance_layers]
        assert len(balance_layer_ids) == len(set(balance_layer_ids))


@pytest.mark.unit
def test_ignore_behavior():
    """Test that mapping is skipped when ALL layers are in ignore list"""
    hidden_size = 64

    model = torch.nn.ModuleDict(
        {
            "decoder": torch.nn.ModuleDict(
                {
                    "input_layernorm": torch.nn.LayerNorm(hidden_size),
                    "self_attn": torch.nn.ModuleDict(
                        {
                            "q_proj": torch.nn.Linear(hidden_size, hidden_size),
                            "k_proj": torch.nn.Linear(hidden_size, hidden_size),
                            "v_proj": torch.nn.Linear(hidden_size, hidden_size),
                        }
                    ),
                }
            )
        }
    )

    # Test case 1: Some balance layers ignored - mapping should proceed
    sq = SmoothQuantModifier(
        smoothing_strength=0.5,
        mappings=[
            (["re:.*q_proj", "re:.*k_proj", "re:.*v_proj"], "re:.*input_layernorm")
        ],
        ignore=["re:.*q_proj", "re:.*k_proj"],  # Only 2 of 3 balance layers ignored
    )

    resolved_mappings = sq._resolve_mappings(model)
    # Mapping should exist because v_proj is not ignored
    assert len(resolved_mappings) == 1

    # Test case 2: All layers ignored - mapping should be skipped
    sq2 = SmoothQuantModifier(
        smoothing_strength=0.5,
        mappings=[
            (["re:.*q_proj", "re:.*k_proj", "re:.*v_proj"], "re:.*input_layernorm")
        ],
        ignore=[
            "re:.*input_layernorm",
            "re:.*q_proj",
            "re:.*k_proj",
            "re:.*v_proj",
        ],
    )

    resolved_mappings2 = sq2._resolve_mappings(model)
    # Mapping should be skipped because all layers are ignored
    assert len(resolved_mappings2) == 0


@pytest.mark.smoke
@pytest.mark.integration
def test_smoothquant_e2e():
    """
    Test that SmoothQuant applied via oneshot actually transforms weights correctly.

    Runs oneshot with SmoothQuantModifier on a small model and verifies:
        1. Weights actually changed (smoothing was applied)
        2. The model output is approximately preserved (the SmoothQuant invariant)
    """
    model_id = "nm-testing/tinysmokellama-3.2"
    model = AutoModelForCausalLM.from_pretrained(model_id)
    tokenizer = AutoTokenizer.from_pretrained(model_id)

    # Record original weights for layers that should be smoothed
    orig_weights = {
        name: param.clone()
        for name, param in model.named_parameters()
        if "input_layernorm" in name or "q_proj.weight" in name
    }

    # Get original model output
    sample_input = tokenizer("Hello world", return_tensors="pt")
    with torch.no_grad():
        before_smooth = model(**sample_input).logits

    oneshot(
        model=model,
        dataset="open_platypus",
        splits="train[:10%]",
        recipe=SmoothQuantModifier(smoothing_strength=0.5),
        num_calibration_samples=4,
        max_seq_length=128,
    )

    # 1. Verify weights actually changed
    for name, orig_param in orig_weights.items():
        current_param = getattr_chain(model, name)
        assert not torch.equal(
            orig_param, current_param.to(orig_param.device)
        ), f"Weight {name} was not modified by SmoothQuant"

    # 2. Verify model output is approximately preserved (SmoothQuant invariant)
    with torch.no_grad():
        after_smooth = model(**sample_input).logits

    torch.testing.assert_close(
        before_smooth, after_smooth.to(before_smooth.device), atol=0.1, rtol=0.1
    )


@pytest.mark.unit
def test_estimate_sequential_memory():
    model = torch.nn.ModuleDict(
        {
            "input_layernorm": torch.nn.LayerNorm(64),
            "q_proj": torch.nn.Linear(64, 128),
            "k_proj": torch.nn.Linear(64, 32),
            "o_proj": torch.nn.Linear(128, 64),
        }
    )
    sq = SmoothQuantModifier(
        mappings=[(["re:.*q_proj", "re:.*k_proj"], "re:.*input_layernorm")]
    )
    state = State(model=model)
    state.data.calib = [None]  # only checked to exist
    sq.on_initialize(state)

    # per-channel min and max of the smoothed layer's output
    assert sq.estimate_sequential_memory(model["input_layernorm"], 10) == (
        2 * 64 * 4,
        0,
    )
    # a copy of each balance layer's weight while smoothing
    assert sq.estimate_sequential_memory(model["q_proj"], 10) == (0, 128 * 64 * 4)
    assert sq.estimate_sequential_memory(model["k_proj"], 10) == (0, 32 * 64 * 4)
    # modules outside the mappings keep nothing
    assert sq.estimate_sequential_memory(model["o_proj"], 10) == (0, 0)
    assert sq.estimate_sequential_memory(model, 10) == (0, 0)


def _tiny_smoothquant_config(model_type: str):
    from transformers import (
        Glm4MoeConfig,
        Llama4TextConfig,
        LlamaConfig,
        Qwen3_5MoeTextConfig,
    )

    common = dict(
        vocab_size=64,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=16,
        dtype="float32",
    )
    if model_type == "llama":
        return LlamaConfig(intermediate_size=64, **common)
    if model_type == "glm4_moe":
        # layer 0 is dense, layer 1 has a router, routed and shared experts
        return Glm4MoeConfig(
            intermediate_size=64,
            moe_intermediate_size=16,
            n_routed_experts=4,
            num_experts_per_tok=2,
            n_shared_experts=1,
            first_k_dense_replace=1,
            n_group=1,
            topk_group=1,
            **common,
        )
    if model_type == "llama4":
        # layer 0 is dense, layer 1 has a router, routed and a shared expert
        return Llama4TextConfig(
            intermediate_size=16,
            intermediate_size_mlp=64,
            num_local_experts=4,
            num_experts_per_tok=1,
            interleave_moe_layer_step=2,
            no_rope_layers=[1, 1],
            attention_chunk_size=64,
            **common,
        )
    if model_type == "qwen3_5_moe":
        return Qwen3_5MoeTextConfig(
            moe_intermediate_size=16,
            shared_expert_intermediate_size=16,
            num_experts=4,
            num_experts_per_tok=2,
            layer_types=["linear_attention", "full_attention"],
            **common,
        )
    raise ValueError(model_type)


@pytest.mark.unit
@pytest.mark.parametrize("model_type", ["llama", "glm4_moe", "llama4", "qwen3_5_moe"])
def test_smoothquant_preserves_moe_model_outputs(tmp_path, model_type):
    """
    SmoothQuant alone must not change a model's outputs. For an MoE block, the
    post-attention norm feeds the router and every expert, so balancing only some
    of its consumers (e.g. the gate_proj/up_proj layers, which miss the router)
    changes the outputs before any quantization is applied.
    """
    from datasets import Dataset
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast

    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(
        _tiny_smoothquant_config(model_type), attn_implementation="eager"
    ).eval()
    # spread the norm weights so that smoothing scales differ per channel
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith("layernorm.weight"):
                param.copy_(torch.rand_like(param) * 2 + 0.5)
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(
            models.WordLevel({"[UNK]": 0, "[PAD]": 1}, unk_token="[UNK]")
        ),
        unk_token="[UNK]",
        pad_token="[PAD]",
    )
    model.save_pretrained(tmp_path)
    tokenizer.save_pretrained(tmp_path)
    model = AutoModelForCausalLM.from_pretrained(
        tmp_path, dtype=torch.float32, attn_implementation="eager"
    ).eval()

    input_ids = torch.randint(0, 64, (1, 16))
    attn_norm = getattr_chain(model, "model.layers.1.input_layernorm.weight").clone()
    with torch.no_grad():
        before = model(input_ids).logits

    dataset = Dataset.from_dict(
        {"input_ids": [torch.randint(0, 64, (16,)).tolist() for _ in range(4)]}
    )
    oneshot(
        model=model,
        processor=tokenizer,
        dataset=dataset,
        recipe=SmoothQuantModifier(smoothing_strength=0.8),
        num_calibration_samples=4,
        max_seq_length=16,
    )

    # attention smoothing still runs
    assert not torch.equal(
        attn_norm, getattr_chain(model, "model.layers.1.input_layernorm.weight").cpu()
    )
    with torch.no_grad():
        after = model(input_ids.to(model.device)).logits.cpu()
    torch.testing.assert_close(after, before, atol=1e-4, rtol=1e-4)
