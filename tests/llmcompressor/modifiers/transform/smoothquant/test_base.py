import pytest
import torch
from compressed_tensors.utils import getattr_chain
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    WhisperConfig,
    WhisperFeatureExtractor,
    WhisperForConditionalGeneration,
)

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


@pytest.mark.unit
def test_smoothquant_preserves_whisper_outputs(tmp_path):
    """
    SmoothQuant alone must not change a model's outputs. Whisper decoder layers have
    q/k/v_proj in both self_attn and encoder_attn, and only the self_attn ones read
    from self_attn_layer_norm.
    """
    torch.manual_seed(0)
    config = WhisperConfig(
        vocab_size=64,
        d_model=32,
        encoder_layers=1,
        decoder_layers=2,
        encoder_attention_heads=2,
        decoder_attention_heads=2,
        encoder_ffn_dim=64,
        decoder_ffn_dim=64,
        num_mel_bins=8,
        max_source_positions=16,
        max_target_positions=16,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        decoder_start_token_id=1,
    )
    model = WhisperForConditionalGeneration(config)
    # spread the norm weights so that smoothing scales differ per channel
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith("layer_norm.weight"):
                param.copy_(torch.rand_like(param) * 2 + 0.5)
    model.save_pretrained(tmp_path)
    model = WhisperForConditionalGeneration.from_pretrained(
        tmp_path, dtype=torch.float32
    ).eval()

    batches = [
        {
            "input_features": torch.randn(2, 8, 32),
            "decoder_input_ids": torch.randint(3, 64, (2, 12)),
        }
        for _ in range(2)
    ]
    projs = ("q_proj", "k_proj", "v_proj")
    smoothed = {"self_attn_layer_norm", *(f"self_attn.{p}" for p in projs)}
    names = [*smoothed, *(f"encoder_attn.{p}" for p in projs)]
    layer = model.model.decoder.layers[1]
    weights = {n: layer.get_submodule(n).weight.detach().cpu().clone() for n in names}
    with torch.no_grad():
        before = model(**batches[0], use_cache=False).logits.cpu()

    oneshot(
        model=model,
        processor=WhisperFeatureExtractor(feature_size=8),
        dataset=DataLoader(batches, batch_size=None),
        recipe=SmoothQuantModifier(smoothing_strength=0.8),
        pipeline="basic",
    )

    changed = {
        n
        for n in names
        if not torch.equal(layer.get_submodule(n).weight.cpu(), weights[n])
    }
    assert changed == smoothed
    inputs = {k: v.to(model.device) for k, v in batches[0].items()}
    with torch.no_grad():
        after = model(**inputs, use_cache=False).logits.cpu()
    torch.testing.assert_close(after, before, atol=1e-4, rtol=1e-4)
