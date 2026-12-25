import copy
from contextlib import nullcontext
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.nn.functional as F
from auto_round.schemes import PRESET_SCHEMES as AR_PRESET_SCHEMES
from auto_round.schemes import QuantizationScheme as ARQuantizationScheme
from compressed_tensors.quantization import QuantizationArgs, QuantizationScheme
from torch import nn
from transformers import AutoModelForCausalLM

from llmcompressor.args.dataset_arguments import DatasetArguments
from llmcompressor.core import Event, EventType, State, create_session
from llmcompressor.modifiers.autoround import AutoRoundModifier
from llmcompressor.modifiers.autoround.base import _wrap_decoding_layer
from llmcompressor.utils.dev import skip_weights_download


class _FakeDecoderLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(64, 64)
        self.k_proj = nn.Linear(64, 64)


class _MixedFakeDecoderLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(128, 128)
        self.o_proj = nn.Linear(128, 128)
        self.up_proj = nn.Linear(128, 128)


class _FakeAttention(nn.Module):
    """Stand-in for an attention module (e.g. `Qwen3Attention`) that another
    modifier (e.g. `QuantizationModifier`) quantized with an activation-only
    scheme (`weights=None`) in the same `IndependentPipeline` run."""

    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(128, 128)


class _DecoderLayerWithAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = _FakeAttention()
        self.up_proj = nn.Linear(128, 128)


@pytest.fixture(scope="module")
def tiny_llama_model():
    """Load the repository's tiny Llama checkpoint without downloading weights."""
    with skip_weights_download():
        return AutoModelForCausalLM.from_pretrained("nm-testing/tinysmokellama-3.2")


@pytest.fixture
def tiny_llama_decoder_layer(tiny_llama_model):
    return copy.deepcopy(tiny_llama_model.model.layers[0])


def test_on_sequential_epoch_end_passes_all_modules():
    """Verify that on_sequential_epoch_end passes all modules to apply_autoround
    without filtering. Regression test for a bug where an is_module_quantized
    filter silently dropped decoder layers, causing autoround to be a no-op."""
    modifier = AutoRoundModifier(
        ignore=["lm_head"],
        iters=10,
        scheme="W4A16",
    )
    state = MagicMock(spec=State)
    event = Event(type_=EventType.SEQUENTIAL_EPOCH_END)
    modules = {"layer": _FakeDecoderLayer(), "linear": nn.Linear(64, 64)}

    with patch.object(AutoRoundModifier, "apply_autoround") as mock_apply, patch.object(
        AutoRoundModifier, "post_autoround_cleanup"
    ):
        modifier.on_sequential_epoch_end(state, event, modules=modules)
        mock_apply.assert_called_once_with(state, modules)


def _modifier_for_calibration_start():
    modifier = AutoRoundModifier(ignore=["lm_head"], iters=0, scheme="W4A16")
    # no decoding layers: skip input capture hooks, which require initialize()
    modifier._sequential_targets = []
    return modifier


def test_on_calibration_start_forces_propagate_error_false():
    """AutoRoundModifier must permanently disable propagate_error in the dataset
    arguments held by state, since it optimizes each layer independently using its
    own forward passes. This also lets SequentialPipeline reuse its cached
    unquantized activations as the FP16 reference outputs."""
    modifier = _modifier_for_calibration_start()
    state = State()
    state.model = nn.Module()
    state.dataset_args = DatasetArguments(propagate_error=True)
    event = Event(type_=EventType.CALIBRATION_START)

    with (
        patch.object(AutoRoundModifier, "start_calibration"),
        pytest.warns(UserWarning, match="propagate_error=False"),
    ):
        modifier.on_calibration_start(state, event)

    assert state.dataset_args.propagate_error is False


def test_on_calibration_start_leaves_propagate_error_false_untouched(recwarn):
    """No warning is emitted and nothing is modified when propagate_error was
    already False."""
    modifier = _modifier_for_calibration_start()
    state = State()
    state.model = nn.Module()
    state.dataset_args = DatasetArguments(propagate_error=False)
    event = Event(type_=EventType.CALIBRATION_START)

    with patch.object(AutoRoundModifier, "start_calibration"):
        modifier.on_calibration_start(state, event)

    assert state.dataset_args.propagate_error is False
    assert len(recwarn) == 0


def test_on_calibration_start_without_dataset_args(recwarn):
    """A state without dataset arguments (e.g. a pipeline invoked directly instead
    of through oneshot) must not crash or warn."""
    modifier = _modifier_for_calibration_start()
    state = State()
    state.model = nn.Module()
    event = Event(type_=EventType.CALIBRATION_START)

    with patch.object(AutoRoundModifier, "start_calibration"):
        modifier.on_calibration_start(state, event)

    assert len(recwarn) == 0


@pytest.mark.parametrize(
    ("scheme_name", "expected_bits"),
    [
        ("W2A16", 2),
        ("W3A16", 3),
        ("W5A16", 5),
        ("W6A16", 6),
        ("W7A16", 7),
        ("w2a16", 2),
        ("w7a16", 7),
    ],
)
def test_mapping_config_to_autoround_supports_weight_only_wna16_schemes(
    scheme_name, expected_bits
):
    modifier = AutoRoundModifier(
        ignore=["lm_head"],
        iters=0,
        scheme=scheme_name,
    )

    mapped = modifier._mapping_config_to_autoround()

    if scheme_name.upper() in AR_PRESET_SCHEMES:
        assert mapped == scheme_name.upper()
    else:
        assert isinstance(mapped, ARQuantizationScheme)
        assert mapped.bits == expected_bits
        assert mapped.sym is True
        assert mapped.group_size == 128
        assert mapped.data_type == "int"
        assert mapped.act_bits == 16
        assert mapped.act_group_size is None
        assert mapped.act_sym is None
        assert mapped.act_dynamic is None
        assert mapped.act_data_type is None


def test_build_layer_config_for_autoround_supports_mixed_weight_only_schemes():
    modifier = AutoRoundModifier(
        ignore=["lm_head"],
        iters=0,
        config_groups={
            "attention": QuantizationScheme(
                targets=["q_proj", "o_proj"],
                weights=QuantizationArgs(num_bits=2, strategy="group", group_size=128),
            ),
            "mlp": QuantizationScheme(
                targets=["up_proj"],
                weights=QuantizationArgs(num_bits=4, strategy="group", group_size=128),
            ),
        },
    )
    layer = _MixedFakeDecoderLayer()
    modifier.initialize_quantization(State(model=layer))

    wrapped = _wrap_decoding_layer(layer)
    layer_config = modifier._build_layer_config_for_autoround(wrapped)

    assert "model.layers.0.up_proj" in layer_config
    assert layer_config["model.layers.0.up_proj"]["bits"] == 4
    assert layer_config["model.layers.0.up_proj"]["group_size"] == 128
    assert "model.layers.0.q_proj" not in layer_config
    assert "model.layers.0.o_proj" not in layer_config


def test_build_layer_config_for_autoround_supports_mxfp4_activation_groups():
    modifier = AutoRoundModifier(
        ignore=["lm_head"],
        iters=0,
        scheme="MXFP4",
    )
    layer = _FakeDecoderLayer()
    modifier.initialize_quantization(State(model=layer))

    wrapped = _wrap_decoding_layer(layer)
    layer_config = modifier._build_layer_config_for_autoround(wrapped)

    assert layer_config == {}


def test_build_layer_config_for_autoround_skips_activation_only_schemes():
    """Regression test: an attention module quantized by a *different* modifier
    (e.g. `QuantizationModifier` targeting `Qwen3Attention` with an
    activation-only scheme, `weights=None`) earlier in the same
    `IndependentPipeline` run must be skipped, not passed to
    `_quant_scheme_to_autoround_config` (which unconditionally accesses
    `weight_args.group_size` and previously raised
    `AttributeError: 'NoneType' object has no attribute 'group_size'`)."""
    modifier = AutoRoundModifier(
        ignore=["lm_head"],
        iters=0,
        targets="Linear",
        scheme="W4A16",
    )
    layer = _DecoderLayerWithAttention()
    modifier.initialize_quantization(State(model=layer))

    # Simulate a prior modifier (e.g. QuantizationModifier) having already
    # attached an activation-only quantization_scheme to the attention module.
    layer.self_attn.quantization_scheme = QuantizationScheme(
        targets=["_FakeAttention"],
        weights=None,
        input_activations=QuantizationArgs(num_bits=8, type="float", strategy="tensor"),
    )

    wrapped = _wrap_decoding_layer(layer)
    # Previously raised AttributeError: 'NoneType' object has no attribute
    # 'group_size' when the self_attn module (weights=None) was reached.
    layer_config = modifier._build_layer_config_for_autoround(wrapped)

    assert "model.layers.0.self_attn" not in layer_config


def test_postprocess_qparams_only_applies_autoround_decision_to_autoround_targets():
    """Regression test: `check_to_quantized` inspects AutoRound-only `bits`/
    `act_bits` attributes, so it can only meaningfully judge modules AutoRound
    itself targeted (e.g. `Linear`). Previously it was applied to every module
    in the model, including an attention module quantized by a *different*
    modifier (e.g. `QuantizationModifier` targeting `Qwen3Attention`) earlier
    in the same `IndependentPipeline` run - since that module never gets
    AutoRound's `bits`/`act_bits` attrs, it was always judged "not quantized"
    and had its (unrelated) `quantization_scheme` wiped."""
    modifier = AutoRoundModifier(
        ignore=["lm_head"], iters=0, targets="Linear", scheme="W4A16"
    )
    layer = _DecoderLayerWithAttention()

    layer.up_proj.quantization_scheme = QuantizationScheme(
        targets=["Linear"],
        weights=QuantizationArgs(num_bits=4, strategy="group", group_size=32),
    )
    layer.self_attn.quantization_scheme = QuantizationScheme(
        targets=["_FakeAttention"],
        weights=None,
        input_activations=QuantizationArgs(num_bits=8, type="float", strategy="tensor"),
    )

    with patch(
        "llmcompressor.modifiers.autoround.base.check_to_quantized",
        return_value=False,
    ):
        modifier._postprocess_qparams(layer, llmc_registered_qparams={})

    # AutoRound decided `up_proj` should NOT stay quantized -> scheme cleared.
    assert not hasattr(layer.up_proj, "quantization_scheme")
    # `self_attn` was never an AutoRound target -> left untouched.
    assert hasattr(layer.self_attn, "quantization_scheme")


def test_get_unquantized_layer_names_matches_regex_targets(tiny_llama_decoder_layer):
    """Regression test: targets specified as regex patterns (e.g.
    `re:.*self_attn\\.(q|k|v|o)_proj$`) must be resolved via
    `match_named_modules`, not by comparing `module.__class__.__name__`
    (always `"Linear"`) against the target strings, which are never plain
    class names here."""
    modifier = AutoRoundModifier(
        config_groups={
            "attention": QuantizationScheme(
                targets=["re:.*self_attn\\.(q|k|v|o)_proj$"],
                weights=QuantizationArgs(num_bits=2, strategy="group", group_size=32),
            ),
            "mlp": QuantizationScheme(
                targets=["re:.*mlp\\.(gate|up|down)_proj$"],
                weights=QuantizationArgs(num_bits=4, strategy="group", group_size=128),
            ),
        },
        ignore=["lm_head"],
        iters=0,
    )
    layer = tiny_llama_decoder_layer

    # `mlp.gate_proj` matches the "mlp" target regex and was already quantized.
    layer.mlp.gate_proj.quantization_scheme = QuantizationScheme(
        targets=["re:.*mlp\\.(gate|up|down)_proj$"],
        weights=QuantizationArgs(num_bits=4, strategy="group", group_size=128),
    )
    # `self_attn.q_proj` matches the "attention" target regex but has no
    # quantization_scheme -> should be reported as unquantized.

    unquantized = modifier.get_unquantized_layer_names(layer)

    assert "self_attn.q_proj" in unquantized
    assert "mlp.gate_proj" not in unquantized
    # `input_layernorm` never matches either target regex, even though it
    # also lacks a quantization_scheme -> must not appear.
    assert "input_layernorm" not in unquantized


def test_postprocess_qparams_applies_autoround_decision_with_regex_targets(
    tiny_llama_decoder_layer,
):
    """Regression test: `is_autoround_target` must be computed via
    `match_named_modules` so that regex targets (e.g.
    `re:.*self_attn\\.(q|k|v|o)_proj$`) are recognized as AutoRound targets.
    Previously `module.__class__.__name__ in self.resolved_targets` was always
    `False` for regex targets, so AutoRound's decision to fall a layer back to
    full precision was silently ignored and stale qparams were never cleared."""
    modifier = AutoRoundModifier(
        config_groups={
            "attention": QuantizationScheme(
                targets=["re:.*self_attn\\.(q|k|v|o)_proj$"],
                weights=QuantizationArgs(num_bits=2, strategy="group", group_size=32),
            ),
        },
        ignore=["lm_head"],
        iters=0,
    )
    layer = tiny_llama_decoder_layer
    layer.self_attn.q_proj.quantization_scheme = QuantizationScheme(
        targets=["re:.*self_attn\\.(q|k|v|o)_proj$"],
        weights=QuantizationArgs(num_bits=2, strategy="group", group_size=32),
    )

    with patch(
        "llmcompressor.modifiers.autoround.base.check_to_quantized",
        return_value=False,
    ):
        modifier._postprocess_qparams(layer, llmc_registered_qparams={})

    # AutoRound decided this regex-matched target should NOT stay quantized.
    assert not hasattr(layer.self_attn.q_proj, "quantization_scheme")


def test_build_layer_config_for_autoround_ignores_kv_cache_only_scheme():
    # The fake layer is narrower than one W4A16 group; divisibility is not under test.
    modifier = AutoRoundModifier(
        ignore=["lm_head"], iters=0, scheme="W4A16", bypass_divisibility_checks=True
    )
    layer = _FakeDecoderLayer()
    modifier.initialize_quantization(State(model=layer))
    layer.k_proj.quantization_scheme = QuantizationScheme(
        targets=["k_proj"],
        output_activations=QuantizationArgs(
            num_bits=8, type="float", strategy="tensor"
        ),
    )

    wrapped = _wrap_decoding_layer(layer)
    layer_config = modifier._build_layer_config_for_autoround(wrapped)

    assert layer_config == {}


def test_quant_scheme_to_autoround_config_supports_fp8_block():
    modifier = AutoRoundModifier(ignore=["lm_head"], iters=0, scheme="FP8_BLOCK")

    config = modifier._quant_scheme_to_autoround_config(
        modifier._get_default_quant_scheme()
    )

    assert config == {
        "bits": 8,
        "sym": True,
        "group_size": (128, 128),
        "data_type": "fp",
        "act_bits": 16,
        "act_group_size": 128,
        "act_sym": True,
        "act_dynamic": True,
        "act_data_type": "fp",
    }


def test_update_device_map_for_dp_uses_current_rank_device():
    modifier = AutoRoundModifier(ignore=["lm_head"], iters=0, scheme="W4A16")
    ar_kwargs = {}

    with (
        patch("torch.distributed.is_initialized", return_value=True),
        patch(
            "llmcompressor.modifiers.autoround.base.get_local_gpu_group_size",
            return_value=1,
        ),
        patch("torch.accelerator.is_available", return_value=True),
        patch("torch.accelerator.current_device_index", return_value=1),
        patch("torch.accelerator.current_accelerator") as mock_accelerator,
    ):
        mock_accelerator.return_value.type = "cuda"
        modifier._update_device_map_for_dp(ar_kwargs)

    assert ar_kwargs["device_map"] == "cuda:1"


def test_apply_autoround_passes_moved_inputs_to_quantize_block():
    modifier = AutoRoundModifier(ignore=["lm_head"], iters=0, scheme="W4A16")
    layer = _FakeDecoderLayer()
    layer._tmp_name = "decoder"
    modifier._sequential_targets = [layer.__class__.__name__]
    modifier._all_module_input[layer._tmp_name] = [((torch.ones(1),), {})]

    state = MagicMock(spec=State)
    state.model.name_or_path = "stub-model"
    state.model.config = MagicMock()

    autoround = MagicMock()
    autoround.quantize_block.return_value = (None, None)

    with (
        patch.object(
            AutoRoundModifier, "_mapping_config_to_autoround", return_value="W4A16"
        ),
        patch.object(
            AutoRoundModifier, "_build_layer_config_for_autoround", return_value={}
        ),
        patch.object(AutoRoundModifier, "get_unquantized_layer_names", return_value=[]),
        patch.object(AutoRoundModifier, "_preprocess_qparams", return_value={}),
        patch.object(AutoRoundModifier, "_postprocess_qparams"),
        patch.object(
            AutoRoundModifier, "_unwrapper_quantized_layer", side_effect=lambda m: m
        ),
        patch.object(AutoRoundModifier, "_update_device_map_for_dp"),
        patch(
            "llmcompressor.modifiers.autoround.base.align_module_device",
            return_value=nullcontext(),
        ),
        patch(
            "llmcompressor.modifiers.autoround.base.suspend_offloading",
            return_value=nullcontext(),
        ),
        patch(
            "llmcompressor.modifiers.autoround.base.get_local_gpu_group_size",
            return_value=2,
        ),
        patch(
            "llmcompressor.modifiers.autoround.base.get_main_device",
            return_value=torch.device("meta"),
        ),
        patch(
            "llmcompressor.modifiers.autoround.base.AutoRound", return_value=autoround
        ),
    ):
        modifier.apply_autoround(state, {"layer": layer})

    quantize_inputs = autoround.quantize_block.call_args.kwargs["inputs"]
    assert quantize_inputs[0][0][0][0].device.type == "cpu"


class _FakeCacheEntry:
    """Stand-in for an IntermediatesCache entry exposing a `.value` tensor."""

    def __init__(self, value):
        self.value = value


class _FakeIntermediatesCache:
    """Stand-in for SequentialPipeline's IntermediatesCache."""

    def __init__(self, batch_intermediates):
        self.batch_intermediates = batch_intermediates


@pytest.mark.parametrize(
    ("propagate_error", "log_sequential_error", "expect_reference"),
    [
        # error propagation ran: the cache holds the subgraph's inputs, not its
        # outputs, at sequential_epoch_end time
        (True, False, False),
        # this modifier forces propagate_error=False: the cache holds the
        # subgraph's unquantized outputs and can be used as FP16 reference
        (False, False, True),
        # error logging defers the cache update to pass 2: the cache still
        # holds the subgraph's inputs at sequential_epoch_end time
        (False, True, False),
        (True, True, False),
    ],
)
def test_apply_autoround_reference_output_follows_state_dataset_args(
    propagate_error, log_sequential_error, expect_reference
):
    """apply_autoround decides whether the sequential pipeline's cached activations
    can be reused as FP16 reference outputs by reading propagate_error and
    log_sequential_error from state.dataset_args, replacing the removed
    State.sequential_propagate_error field."""
    modifier = AutoRoundModifier(ignore=["lm_head"], iters=0, scheme="W4A16")
    layer = _FakeDecoderLayer()
    layer._tmp_name = "decoder"
    modifier._sequential_targets = [layer.__class__.__name__]
    hidden = torch.ones(1, 4, 64)
    modifier._all_module_input[layer._tmp_name] = [((hidden,), {})]

    state = MagicMock(spec=State)
    state.model.name_or_path = "stub-model"
    state.model.config = MagicMock()

    autoround = MagicMock()
    autoround.quantize_block.return_value = (None, None)

    with create_session() as session:
        session.state.dataset_args = DatasetArguments(
            propagate_error=propagate_error, log_sequential_error=log_sequential_error
        )
        session.state.sequential_activations = _FakeIntermediatesCache(
            [{"hidden_states": _FakeCacheEntry(hidden)}]
        )

        with (
            patch.object(
                AutoRoundModifier, "_mapping_config_to_autoround", return_value="W4A16"
            ),
            patch.object(
                AutoRoundModifier, "_build_layer_config_for_autoround", return_value={}
            ),
            patch.object(
                AutoRoundModifier, "get_unquantized_layer_names", return_value=[]
            ),
            patch.object(AutoRoundModifier, "_preprocess_qparams", return_value={}),
            patch.object(AutoRoundModifier, "_postprocess_qparams"),
            patch.object(
                AutoRoundModifier, "_unwrapper_quantized_layer", side_effect=lambda m: m
            ),
            patch.object(AutoRoundModifier, "_update_device_map_for_dp"),
            patch(
                "llmcompressor.modifiers.autoround.base.align_module_device",
                return_value=nullcontext(),
            ),
            patch(
                "llmcompressor.modifiers.autoround.base.suspend_offloading",
                return_value=nullcontext(),
            ),
            patch(
                "llmcompressor.modifiers.autoround.base.get_local_gpu_group_size",
                return_value=2,
            ),
            patch(
                "llmcompressor.modifiers.autoround.base.get_main_device",
                return_value=torch.device("meta"),
            ),
            patch(
                "llmcompressor.modifiers.autoround.base.AutoRound",
                return_value=autoround,
            ),
        ):
            modifier.apply_autoround(state, {"decoder": layer})

    reference_output = autoround.quantize_block.call_args.kwargs["reference_output"]
    if expect_reference:
        assert reference_output == [hidden]
    else:
        assert reference_output is None


@pytest.mark.parametrize("dtype", [torch.bool, torch.float32], ids=["bool", "float"])
@pytest.mark.parametrize(
    ("batch", "heads", "seq_len"), [(1, 1, 3), (1, 1, 1), (2, 1, 2), (1, 2, 2)]
)
def test_pad_attention_mask_sdpa(batch, heads, seq_len, dtype):
    max_seq = seq_len + 2
    mask = torch.ones(batch, heads, seq_len, seq_len, dtype=torch.bool).tril()
    if dtype != torch.bool:
        mask = torch.zeros_like(mask, dtype=dtype).masked_fill_(~mask, -torch.inf)
    padded = AutoRoundModifier._pad_attention_mask(mask, seq_len, max_seq)

    # Nonzero pad values make accidental attention to new keys observable.
    generator = torch.Generator().manual_seed(0)
    q, k, v = [
        torch.randn(batch, heads, max_seq, 8, generator=generator, requires_grad=True)
        for _ in range(3)
    ]
    expected = F.scaled_dot_product_attention(
        q[:, :, :seq_len], k[:, :, :seq_len], v[:, :, :seq_len], attn_mask=mask
    )
    actual = F.scaled_dot_product_attention(q, k, v, attn_mask=padded)
    torch.testing.assert_close(actual[:, :, :seq_len], expected)
    assert torch.isfinite(actual).all()
    actual.sum().backward()
    assert all(torch.isfinite(t.grad).all() for t in (q, k, v))
    assert (k.grad[:, :, seq_len:] == 0).all()
    assert (v.grad[:, :, seq_len:] == 0).all()

    assert padded.dtype == dtype
    assert padded.shape == (batch, heads, max_seq, max_seq)
    assert torch.equal(padded[..., :seq_len, :seq_len], mask)
    blocked = False if dtype == torch.bool else torch.finfo(dtype).min
    allowed = True if dtype == torch.bool else 0.0
    assert (padded[..., seq_len:] == blocked).all()
    assert (padded[..., seq_len:, :seq_len] == allowed).all()


def test_pad_attention_mask_hybrid():
    masks = {
        "full_attention": torch.ones(2, 1, 2, 2, dtype=torch.bool).tril(),
        "sliding_attention": torch.zeros(2, 2, 2),
        "nested": ([torch.tensor([1, 0]), None],),
    }
    padded = AutoRoundModifier._pad_attention_mask(masks, seq_len=2, max_seq=4)

    full = padded["full_attention"]
    assert full.shape == (2, 1, 4, 4)
    assert torch.equal(full[..., :2, :2], masks["full_attention"])
    assert not full[..., 2:].any()
    assert full[..., 2:, :2].all()
    sliding = padded["sliding_attention"]
    assert sliding.shape == (2, 4, 4)
    assert (sliding[..., 2:] == torch.finfo(sliding.dtype).min).all()
    assert (sliding[..., :2] == 0).all()
    tokens, other = padded["nested"][0]
    assert tokens.tolist() == [1, 0, 0, 0]
    assert other is None


def test_pad_attention_mask_preserves_broadcast_and_non_sequence_dims():
    mask = torch.ones(2, 2, 1, 2, dtype=torch.bool)
    padded = AutoRoundModifier._pad_attention_mask(mask, seq_len=2, max_seq=4)
    assert padded.shape == (2, 2, 1, 4)
    assert torch.equal(padded[..., :2], mask)
    assert not padded[..., 2:].any()


@pytest.mark.parametrize("dtype", [torch.bool, torch.long, torch.float32])
def test_pad_captured_inputs_preserves_token_masks(dtype):
    modifier = AutoRoundModifier()
    short = torch.tensor([[0, 1], [1, 0]], dtype=dtype)
    long = torch.tensor([[1, 1, 0]], dtype=dtype)
    inputs = [
        ((torch.ones(2, 2, 8),), {"attention_mask": short}),
        ((torch.ones(1, 3, 8),), {"attention_mask": long}),
    ]
    padded, validity = modifier._pad_captured_inputs(inputs)

    expected = torch.tensor([[0, 1, 0], [1, 0, 0]])
    torch.testing.assert_close(padded[0][1]["attention_mask"], expected.to(dtype))
    torch.testing.assert_close(validity[0], expected)
    torch.testing.assert_close(validity[1], long.long())
    assert short.tolist() == [[0, 1], [1, 0]]


def test_pad_captured_inputs_batched_loss_masks():
    modifier = AutoRoundModifier()
    causal = torch.ones(2, 1, 2, 2, dtype=torch.bool).tril()
    inputs = [
        ((torch.ones(2, 2, 8),), {"attention_mask": causal}),
        ((torch.ones(2, 3, 8),), {}),
    ]
    padded, validity = modifier._pad_captured_inputs(inputs)
    assert padded[0][1]["attention_mask"].shape == (2, 1, 3, 3)
    assert validity[0].tolist() == [[1, 1, 0], [1, 1, 0]]
    assert validity[1].tolist() == [[1, 1, 1], [1, 1, 1]]

    # fix_attention_mask masks the last token of each fully dense row at handoff.
    autoround = MagicMock()
    modifier._set_attention_masks(autoround, nn.Identity(), padded, validity)
    assert torch.equal(autoround.attention_mask[0], validity[0])
    assert autoround.attention_mask[1].tolist() == [[1, 1, 0], [1, 1, 0]]
    assert validity[1].all()


def test_pad_captured_inputs_hybrid_token_mask():
    modifier = AutoRoundModifier()
    masks = {
        "full_attention": torch.ones(2, 1, 2, 2, dtype=torch.bool).tril(),
        "linear_attention": torch.tensor([[0, 1]]),
    }
    inputs = [
        ((torch.ones(2, 2, 8),), {"attention_mask": masks}),
        ((torch.ones(1, 3, 8),), {}),
    ]
    padded, validity = modifier._pad_captured_inputs(inputs)
    hybrid = padded[0][1]["attention_mask"]
    assert hybrid["full_attention"].shape == (2, 1, 3, 3)
    assert hybrid["linear_attention"].tolist() == [[0, 1, 0]]
    assert validity[0].tolist() == [[0, 1, 0], [0, 1, 0]]


def test_pad_captured_inputs_additive_float_token_mask():
    modifier = AutoRoundModifier()
    short = torch.tensor([[0.0, -torch.inf], [-10000.0, 0.0]], dtype=torch.float32)
    all_valid_short = torch.zeros((1, 2), dtype=torch.float32)
    all_valid_long = torch.zeros((1, 3), dtype=torch.float32)
    inputs = [
        ((torch.ones(2, 2, 8),), {"attention_mask": short}),
        ((torch.ones(1, 2, 8),), {"attention_mask": all_valid_short}),
        ((torch.ones(1, 3, 8),), {"attention_mask": all_valid_long}),
    ]
    padded, validity = modifier._pad_captured_inputs(inputs)

    assert validity[0].tolist() == [[1, 0, 0], [0, 1, 0]]
    assert validity[1].tolist() == [[1, 1, 0]]
    assert validity[2].tolist() == [[1, 1, 1]]
    assert (
        padded[0][1]["attention_mask"][:, 2] == torch.finfo(torch.float32).min
    ).all()
    assert (
        padded[1][1]["attention_mask"][:, 2] == torch.finfo(torch.float32).min
    ).all()

    # All-valid additive captures with no negative entries anywhere in the batch.
    unpadded_additive = [
        ((torch.ones(1, 2, 8),), {"attention_mask": all_valid_short}),
        ((torch.ones(1, 3, 8),), {"attention_mask": all_valid_long}),
    ]
    padded_unpadded, validity_unpadded = modifier._pad_captured_inputs(
        unpadded_additive
    )
    assert validity_unpadded[0].tolist() == [[1, 1, 0]]
    assert validity_unpadded[1].tolist() == [[1, 1, 1]]
    assert (
        padded_unpadded[0][1]["attention_mask"][:, 2] == torch.finfo(torch.float32).min
    ).all()


def test_pad_captured_inputs_nested_container_token_mask():
    modifier = AutoRoundModifier()
    nested = [
        torch.ones(2, 1, 2, 2, dtype=torch.bool).tril(),
        (torch.tensor([[False, True]]),),
    ]
    inputs = [
        ((torch.ones(2, 2, 8),), {"attention_mask": nested}),
        ((torch.ones(1, 3, 8),), {}),
    ]
    padded, validity = modifier._pad_captured_inputs(inputs)

    padded_token_mask = padded[0][1]["attention_mask"][1][0]
    assert padded_token_mask.dtype == torch.bool
    assert padded_token_mask.tolist() == [[False, True, False]]
    assert validity[0].tolist() == [[0, 1, 0], [0, 1, 0]]

    uniform_inputs = [((torch.ones(2, 2, 8),), {"attention_mask": nested})]
    autoround = MagicMock()
    modifier._set_attention_masks(autoround, nn.Identity(), uniform_inputs, None)
    assert autoround.attention_mask[0].tolist() == [[False, True]]


def test_set_attention_masks_uniform_hybrid():
    modifier = AutoRoundModifier()
    masks = {
        "full_attention": torch.tensor([[[[False, False], [True, True]]]]),
        "sliding_attention": torch.ones(1, 1, 2, 2, dtype=torch.bool),
    }
    inputs = [((torch.ones(1, 2, 8),), {"attention_mask": masks})]
    padded, validity = modifier._pad_captured_inputs(inputs)
    assert padded is inputs
    assert validity is None
    autoround = MagicMock()
    modifier._set_attention_masks(autoround, nn.Identity(), padded, validity)
    assert autoround.attention_mask[0].tolist() == [[False, True]]
