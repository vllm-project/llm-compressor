from contextlib import nullcontext

import pytest
import torch
from compressed_tensors.quantization import (
    QuantizationArgs,
    QuantizationScheme,
    preset_name_to_scheme,
)

from llmcompressor.core import State
from llmcompressor.modifiers import Modifier
from llmcompressor.modifiers.gptq import GPTQModifier
from llmcompressor.modifiers.quantization import QuantizationModifier


@pytest.fixture
def q_config_kwargs(config_0, config_1):
    config_0 = {} if config_0 == "N/A" else dict(actorder=config_0)
    config_1 = {} if config_1 == "N/A" else dict(actorder=config_1)
    return dict(
        config_groups=dict(
            group_0=dict(
                targets=["Linear"],
                input_activations=dict(num_bits=8, symmetric=False, strategy="tensor"),
                weights=dict(
                    num_bits=4,
                    symmetric=True,
                    strategy="group",
                    group_size=128,
                    **config_0,
                ),
            ),
            group_1=dict(
                targets=["Linear"],
                input_activations=dict(num_bits=8, symmetric=False, strategy="tensor"),
                weights=dict(
                    num_bits=4,
                    symmetric=True,
                    strategy="group",
                    group_size=128,
                    **config_1,
                ),
            ),
        )
    )


@pytest.fixture
def block_q_config_kwargs():
    return dict(
        config_groups=dict(
            group_block=dict(
                targets=["Linear"],
                input_activations=dict(
                    num_bits=8, symmetric=True, strategy="group", group_size=128
                ),
                weights=dict(
                    num_bits=8,
                    symmetric=True,
                    strategy="block",
                    block_structure=[128, 128],
                ),
            ),
        )
    )


def test_block_strategy_parsing(block_q_config_kwargs):
    modifier = GPTQModifier(**block_q_config_kwargs)
    resolved = modifier.resolve_quantization_config()
    w_scheme = resolved.config_groups["group_block"].weights
    assert w_scheme.strategy == "block"
    assert w_scheme.block_structure == [128, 128]


@pytest.mark.parametrize("observer", ["memoryless_mse", "nvfp4_expanded_mse"])
def test_nvfp4_gptq_mse_defaults_use_norm2_without_magnitude_normalization(observer):
    scheme = preset_name_to_scheme("NVFP4A16", targets=["Linear"])
    scheme.weights.observer = observer

    GPTQModifier.apply_weight_observer_defaults(scheme, has_calibration_data=True)

    assert scheme.weights.observer_kwargs["norm"] == 2
    assert scheme.weights.observer_kwargs["magnitude_normalization"] is False


@pytest.mark.parametrize("observer", ["memoryless_mse", "imatrix_mse"])
def test_mxfp4a8_gptq_mse_defaults_use_norm3_and_magnitude_normalization(observer):
    scheme = preset_name_to_scheme("MXFP4A16", targets=["Linear"])
    scheme.input_activations = QuantizationArgs(
        num_bits=8, type="float", symmetric=True, strategy="tensor"
    )
    scheme.weights.observer = observer

    GPTQModifier.apply_weight_observer_defaults(scheme, has_calibration_data=True)

    assert scheme.weights.observer_kwargs["norm"] == 3
    assert scheme.weights.observer_kwargs["magnitude_normalization"] is True


def test_nvfp4_gptq_preserves_explicit_observer_kwargs():
    scheme = preset_name_to_scheme("NVFP4A16", targets=["Linear"])
    scheme.weights.observer = "memoryless_mse"
    scheme.weights.observer_kwargs = {"norm": 2, "magnitude_normalization": False}

    GPTQModifier.apply_weight_observer_defaults(scheme, has_calibration_data=True)

    assert scheme.weights.observer_kwargs["norm"] == 2
    assert scheme.weights.observer_kwargs["magnitude_normalization"] is False


@pytest.mark.parametrize(
    "has_actorder,actorder,config_0,config_1,expected_0,expected_1",
    [
        # defaults to "static" if nothing provided
        (False, "N/A", "N/A", "N/A", "static", "static"),
        # modifier overrides config if no config provided
        (True, "static", "N/A", "N/A", "static", "static"),
        (True, None, "N/A", "N/A", None, None),
        # modifier errors if explicitly conflicts with config
        (True, None, "static", "N/A", "error", "error"),
        (True, "static", None, "N/A", "error", "error"),
        # modifier overrides to static if nothing is provided
        (False, "N/A", "N/A", "static", "static", "static"),
        (False, "N/A", "static", "N/A", "static", "static"),
        (False, "N/A", "static", "static", "static", "static"),
        # explicit None in config disables activation ordering
        (False, "N/A", None, "static", None, "static"),
    ],
)
def test_actorder_resolution(
    has_actorder, actorder, q_config_kwargs, expected_0, expected_1
):
    with pytest.raises(ValueError) if expected_0 == "error" else nullcontext():
        if has_actorder:
            modifier = GPTQModifier(**q_config_kwargs, actorder=actorder)
        else:
            modifier = GPTQModifier(**q_config_kwargs)
        resolved = modifier.resolve_quantization_config()

    if expected_0 != "error":
        assert resolved.config_groups["group_0"].input_activations.actorder is None
        assert resolved.config_groups["group_0"].weights.actorder == expected_0
        assert resolved.config_groups["group_1"].input_activations.actorder is None
        assert resolved.config_groups["group_1"].weights.actorder == expected_1


_GROUPED_STRATEGIES = ("group", "tensor_group")


def _make_weights(strategy):
    if strategy == "block":
        return QuantizationArgs(strategy=strategy, block_structure=[2, 4])
    if strategy in _GROUPED_STRATEGIES:
        return QuantizationArgs(strategy=strategy, group_size=128)
    return QuantizationArgs(strategy=strategy)


@pytest.mark.parametrize(
    "strategies,actorder",
    [
        (["group"], None),
        (["group"], "weight"),
        (["tensor_group"], None),
        (["tensor_group"], "weight"),
        (["channel"], None),
        (["channel"], "weight"),
        (["tensor"], None),
        (["tensor"], "weight"),
        (["block"], None),
        (["block"], "weight"),
        (["channel", "group"], None),
        (["channel", "group"], "weight"),
        (["group", "channel"], None),
        (["group", "channel"], "weight"),
    ],
)
def test_config_resolution(strategies, actorder):
    config_groups = {
        str(index): QuantizationScheme(targets=[], weights=_make_weights(strategy))
        for index, strategy in enumerate(strategies)
    }

    modifier = GPTQModifier(config_groups=config_groups, actorder=actorder)
    resolved = modifier.resolve_quantization_config()

    for config_group in resolved.config_groups.values():
        assert config_group.weights.actorder == actorder


@pytest.mark.parametrize(
    "has_actorder,actorder,exp_actorder",
    [
        (False, "N/A", "static"),
        (True, None, None),
        (True, "static", "static"),
    ],
)
def test_serialize_actorder(has_actorder, actorder, exp_actorder):
    if has_actorder:
        modifier = GPTQModifier(targets=["Linear"], scheme="W8A8", actorder=actorder)
    else:
        modifier = GPTQModifier(targets=["Linear"], scheme="W8A8")

    assert modifier.model_dump()["actorder"] == exp_actorder


@pytest.mark.parametrize(
    "scheme,targets,config_groups,resolved_targets,should_error",
    [
        ("W4A16", ["Linear"], None, {"Linear"}, False),
        (
            "W4A16",
            [r"re:.*q_proj$", r"re:.*k_proj$"],
            None,
            {r"re:.*q_proj$", r"re:.*k_proj$"},
            False,
        ),
        (
            None,
            ["Linear"],
            dict(
                group_0=dict(
                    targets=[r"re:.*q_proj$"],
                ),
                group_1=dict(
                    targets=[r"re:.*k_proj$"],
                ),
            ),
            {r"re:.*q_proj$", r"re:.*k_proj$"},
            False,
        ),
        (
            "W4AA16",
            ["Linear"],
            dict(
                group_0=dict(
                    targets=[r"re:.*q_proj$"],
                ),
            ),
            {},
            True,
        ),
    ],
)
def test_resolved_targets(
    scheme, targets, config_groups, should_error, resolved_targets
):
    if should_error:
        with pytest.raises(ValueError):
            GPTQModifier(targets=targets, scheme=scheme, config_groups=config_groups)
    else:
        modifier = GPTQModifier(
            targets=targets, scheme=scheme, config_groups=config_groups
        )

        assert modifier.resolved_targets == resolved_targets


@pytest.mark.parametrize("batched_quantization", ["auto", None, 4])
def test_estimate_sequential_memory(batched_quantization):
    model = torch.nn.Sequential(
        torch.nn.Linear(256, 128), torch.nn.Linear(128, 64), torch.nn.ReLU()
    )
    modifier = GPTQModifier(
        targets="Linear",
        scheme="W4A16",
        ignore=["1"],
        block_size=128,
        batched_quantization=batched_quantization,
    )
    modifier.initialize(State(model=model))

    # fp32 Hessian of the input width, and the activation ordering peak:
    # (3 * 256 * 256 + 2 * 128 * 256) * 4 bytes for one module
    batch_size = 4 if batched_quantization == 4 else 1
    held, scratch = modifier.estimate_sequential_memory(model[0], num_tokens=64)
    assert held == 256 * 256 * 4
    assert scratch == batch_size * (3 * 256 * 256 + 2 * 128 * 256) * 4

    assert modifier.estimate_sequential_memory(model[1], 64) == (0, 0)  # ignored
    assert modifier.estimate_sequential_memory(model[2], 64) == (0, 0)  # not targeted


def test_estimate_sequential_memory_non_2d_weights():
    model = torch.nn.Sequential(torch.nn.Linear(256, 128))
    modifier = GPTQModifier(targets="Linear", scheme="W4A16", block_size=128)
    modifier.initialize(State(model=model))

    # e.g. a convolution's weight is estimated rather than disabling "auto": the
    # Hessian GPTQ allocates from the second dimension (see `make_empty_hessian`),
    # and the quantization peak of the weight flattened to [128, 64 * 3 * 3]
    model[0].weight = torch.nn.Parameter(torch.zeros(128, 64, 3, 3))
    held, scratch = modifier.estimate_sequential_memory(model[0], num_tokens=64)
    assert held == 64 * 64 * 4
    assert scratch == (3 * 576 * 576 + 2 * 128 * 576) * 4


def test_estimate_sequential_memory_quantization_modifier():
    model = torch.nn.Sequential(torch.nn.Linear(256, 128), torch.nn.Linear(128, 64))
    modifier = QuantizationModifier(targets="Linear", scheme="W4A16", ignore=["1"])
    modifier.initialize(State(model=model))

    # observing the weight may need a full precision copy of it
    assert modifier.estimate_sequential_memory(model[0], 64) == (0, 128 * 256 * 4)
    assert modifier.estimate_sequential_memory(model[1], 64) == (0, 0)  # not quantized


def test_estimate_sequential_memory_requires_implementation():
    linear = torch.nn.Linear(256, 128)

    # modifiers which don't override the estimate must say so, whether or not
    # they require calibration data
    class CalibrationModifier(Modifier):
        requires_calibration_data: bool = True

        def on_initialize(self, state, **kwargs):
            return True

    class DataFreeModifier(Modifier):
        def on_initialize(self, state, **kwargs):
            return True

    with pytest.raises(NotImplementedError):
        CalibrationModifier().estimate_sequential_memory(linear, 64)

    with pytest.raises(NotImplementedError):
        DataFreeModifier().estimate_sequential_memory(linear, 64)
