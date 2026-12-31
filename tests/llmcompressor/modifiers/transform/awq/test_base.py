from itertools import product
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from compressed_tensors.quantization import (
    QuantizationArgs,
    QuantizationScheme,
    QuantizationStrategy,
    QuantizationType,
    apply_quantization_config,
    disable_quantization,
    forward_quantize,
)
from datasets import Dataset
from pydantic import ValidationError
from torch.nn import Linear
from torch.testing import assert_close
from transformers import AutoModelForCausalLM

from llmcompressor import oneshot
from llmcompressor.modifiers.factory import ModifierFactory
from llmcompressor.modifiers.quantization import QuantizationModifier
from llmcompressor.modifiers.transform.awq import AWQMapping, AWQModifier
from llmcompressor.modifiers.transform.awq.base import (
    get_lowest_common_ancestor_with_avoid,
)
from llmcompressor.utils import get_high_precision
from tests.testing_utils import requires_compute_capability, requires_gpu


@pytest.mark.unit
@pytest.mark.usefixtures("setup_modifier_factory")
def test_awq_is_registered():
    """Ensure AWQModifier is registered in ModifierFactory"""
    modifier = ModifierFactory.create(
        type_="AWQModifier",
        allow_experimental=False,
        allow_registered=True,
        duo_scaling="both",
    )

    assert isinstance(modifier, AWQModifier), "AWQModifier not registered"


@pytest.mark.unit
def test_set_resolved_mappings():
    awq = AWQModifier(
        mappings=[
            AWQMapping(
                "re:.*input_layernorm",
                ["re:.*q_proj", "re:.*k_proj", "re:.*v_proj"],
            ),
            AWQMapping("re:.*v_proj", ["re:.*o_proj"]),
            AWQMapping(
                "re:.*up_proj",
                ["re:.*down_proj"],
            ),
        ],
    )
    self_attn = torch.nn.ModuleDict(
        {
            "q_proj": Linear(4, 4),
            "k_proj": Linear(4, 4),
            "v_proj": Linear(4, 4),
            "o_proj": Linear(4, 4),
        }
    )
    mlp = torch.nn.ModuleDict(
        {
            "experts": torch.nn.ModuleList(
                [
                    torch.nn.ModuleDict(
                        {
                            "gate_proj": Linear(4, 2),
                            "up_proj": Linear(4, 2),
                            "down_proj": Linear(2, 4),
                        }
                    )
                    for _ in range(3)
                ]
            )
        }
    )
    model = torch.nn.ModuleDict(
        {
            "decoder": torch.nn.ModuleDict(
                {
                    "self_attn": self_attn,
                    "input_layernorm": torch.nn.LayerNorm(4),
                    "mlp": mlp,
                }
            )
        }
    )
    apply_quantization_config(
        model,
        config=QuantizationModifier(scheme="W4A16_ASYM").resolve_quantization_config(),
    )
    awq._set_resolved_mappings(model)
    for mapping in awq._resolved_mappings:
        if "input_layernorm" in mapping.smooth_name:
            assert set(mapping.balance_names) == {
                "decoder.self_attn.q_proj",
                "decoder.self_attn.k_proj",
                "decoder.self_attn.v_proj",
            }
            assert set(mapping.balance_layers) == {
                self_attn.q_proj,
                self_attn.k_proj,
                self_attn.v_proj,
            }
            assert mapping.parent_name == "decoder.self_attn"
            assert mapping.parent == self_attn
        if "self_attn.v_proj" in mapping.smooth_name:
            assert set(mapping.balance_names) == {"decoder.self_attn.o_proj"}
            assert mapping.parent_name == "decoder.self_attn.o_proj"
        if "mlp.experts" in mapping.smooth_name and "up_proj" in mapping.smooth_name:
            expert_idx = mapping.smooth_name.split(".")[-2]
            expected_down_proj = f"decoder.mlp.experts.{expert_idx}.down_proj"
            assert set(mapping.balance_names) == {expected_down_proj}
            assert mapping.parent_name == expected_down_proj
            assert mapping.parent == mlp["experts"][int(expert_idx)]["down_proj"]

    awq = AWQModifier(
        mappings=[
            # make sure we exclude case where o_proj/v_proj shapes are mismatched
            AWQMapping("re:.*v_proj", ["re:.*o_proj"]),
            # make sure we exclude mapping if any balance layers are skipped
            AWQMapping("re:.*v_proj", ["re:.*z_proj", "re:.*o_proj"]),
        ],
    )
    model = torch.nn.ModuleDict(
        {
            "decoder": torch.nn.ModuleDict(
                {
                    "self_attn": torch.nn.ModuleDict(
                        {
                            "q_proj": Linear(4, 2),
                            "k_proj": Linear(4, 2),
                            "v_proj": Linear(4, 2),
                            "z_proj": Linear(2, 4),
                            "o_proj": Linear(4, 4),
                        }
                    )
                }
            )
        }
    )
    apply_quantization_config(
        model,
        config=QuantizationModifier(scheme="W4A16_ASYM").resolve_quantization_config(),
    )
    awq._set_resolved_mappings(model)
    if len(awq._resolved_mappings) > 0:
        assert all(
            "o_proj" not in name for name in awq._resolved_mappings[0].balance_names
        ), "should have skipped v->o mapping because o is incompatible"
        assert all(
            "z_proj" not in name for name in awq._resolved_mappings[0].balance_names
        ), (
            "should have skipped v->[z,o] mapping because o is incompatible even though"
            "z is compatible"
        )
    assert len(awq._resolved_mappings) == 0


@pytest.mark.unit
def test_validate():
    AWQModifier(duo_scaling="both")
    with pytest.raises(ValidationError):
        AWQModifier(duo_scaling="Both")
    with pytest.raises(ValidationError):
        AWQModifier(duo_scaling="x")


@pytest.mark.unit
def test_moe_multiple_balance_layers():
    """Test AWQ mapping with multiple balance layers in MoE architecture"""
    awq = AWQModifier(
        mappings=[
            # Map input_layernorm to multiple experts' gate_proj and up_proj
            AWQMapping(
                "re:.*input_layernorm",
                ["re:.*gate_proj", "re:.*up_proj"],
            ),
        ],
    )

    # Create a simplified MoE model structure
    mlp = torch.nn.ModuleDict(
        {
            "experts": torch.nn.ModuleList(
                [
                    torch.nn.ModuleDict(
                        {
                            "gate_proj": Linear(4, 4),
                            "up_proj": Linear(4, 4),
                            "down_proj": Linear(4, 4),
                        }
                    )
                    for _ in range(2)
                ]
            )
        }
    )
    model = torch.nn.ModuleDict(
        {
            "layer": torch.nn.ModuleDict(
                {
                    "input_layernorm": torch.nn.LayerNorm(4),
                    "mlp": mlp,
                }
            )
        }
    )
    apply_quantization_config(
        model,
        config=QuantizationModifier(scheme="W4A16_ASYM").resolve_quantization_config(),
    )

    awq._set_resolved_mappings(model)

    # Should have one mapping for input_layernorm
    assert len(awq._resolved_mappings) == 1
    mapping = awq._resolved_mappings[0]

    # Should map to all gate_proj and up_proj across all experts
    expected_balance_names = {
        "layer.mlp.experts.0.gate_proj",
        "layer.mlp.experts.0.up_proj",
        "layer.mlp.experts.1.gate_proj",
        "layer.mlp.experts.1.up_proj",
    }
    assert set(mapping.balance_names) == expected_balance_names

    parent_name, parent = get_lowest_common_ancestor_with_avoid(
        ["embed_tokens", "decoder.self_attn.v_proj"], model
    )
    assert parent_name == "" and parent == model


@pytest.mark.unit
def test_qwen3_next_moe_with_shared_expert():
    """Test AWQ mapping for Qwen3Next architecture with shared_expert.

    Qwen3Next includes a shared_expert in addition to the MoE experts.
    This test verifies that the mapping correctly resolves both experts
    and shared_expert projections.
    """
    awq = AWQModifier(
        mappings=[
            AWQMapping(
                "re:.*post_attention_layernorm$",
                [
                    "re:.*mlp.experts.*.gate_proj$",
                    "re:.*mlp.experts.*.up_proj$",
                    "re:.*mlp.shared_expert.gate_proj$",
                    "re:.*mlp.shared_expert.up_proj$",
                ],
            ),
        ],
    )

    # Create a Qwen3Next-like MoE model structure with shared_expert
    mlp = torch.nn.ModuleDict(
        {
            "experts": torch.nn.ModuleList(
                [
                    torch.nn.ModuleDict(
                        {
                            "gate_proj": Linear(4, 4),
                            "up_proj": Linear(4, 4),
                            "down_proj": Linear(4, 4),
                        }
                    )
                    for _ in range(2)
                ]
            ),
            "shared_expert": torch.nn.ModuleDict(
                {
                    "gate_proj": Linear(4, 4),
                    "up_proj": Linear(4, 4),
                    "down_proj": Linear(4, 4),
                }
            ),
        }
    )
    model = torch.nn.ModuleDict(
        {
            "layer": torch.nn.ModuleDict(
                {
                    "post_attention_layernorm": torch.nn.LayerNorm(4),
                    "mlp": mlp,
                }
            )
        }
    )

    apply_quantization_config(
        model,
        config=QuantizationModifier(scheme="W4A16_ASYM").resolve_quantization_config(),
    )

    awq._set_resolved_mappings(model)

    # Should have one mapping for post_attention_layernorm
    assert len(awq._resolved_mappings) == 1
    mapping = awq._resolved_mappings[0]

    # Should map to all gate_proj and up_proj across experts AND shared_expert
    expected_balance_names = {
        "layer.mlp.experts.0.gate_proj",
        "layer.mlp.experts.0.up_proj",
        "layer.mlp.experts.1.gate_proj",
        "layer.mlp.experts.1.up_proj",
        "layer.mlp.shared_expert.gate_proj",
        "layer.mlp.shared_expert.up_proj",
    }
    assert set(mapping.balance_names) == expected_balance_names


@pytest.mark.unit
def test_qwen3_next_hybrid_attention():
    """Test AWQ mapping for Qwen3Next hybrid attention architecture.

    Qwen3Next has two attention types:
    - self_attn: standard attention with q_proj, k_proj, v_proj, o_proj
    - linear_attn: Gated DeltaNet with in_proj_qkvz, in_proj_ba, norm, out_proj

    This test verifies that the mapping correctly resolves both attention types.
    Each attention type needs separate mappings for proper layer grouping.
    """
    awq = AWQModifier(
        mappings=[
            # self_attn mappings (layer 1 has self_attn)
            # Use layer-specific pattern since each mapping must match exactly one
            # smooth_layer
            AWQMapping(
                "re:.*layers\\.1\\.input_layernorm$",
                [
                    "re:.*self_attn.q_proj$",
                    "re:.*self_attn.k_proj$",
                    "re:.*self_attn.v_proj$",
                ],
            ),
            AWQMapping("re:.*self_attn.v_proj$", ["re:.*self_attn.o_proj$"]),
            # linear_attn mappings (layer 0 has linear_attn)
            AWQMapping(
                "re:.*layers\\.0\\.input_layernorm$",
                ["re:.*linear_attn.in_proj_qkvz$", "re:.*linear_attn.in_proj_ba$"],
            ),
            AWQMapping("re:.*linear_attn.norm$", ["re:.*linear_attn.out_proj$"]),
        ],
    )

    # Create a Qwen3Next-like model with both self_attn and linear_attn layers
    # Layer 0: linear_attn
    linear_attn_layer = torch.nn.ModuleDict(
        {
            "input_layernorm": torch.nn.LayerNorm(4),
            "linear_attn": torch.nn.ModuleDict(
                {
                    "in_proj_qkvz": Linear(4, 16),
                    "in_proj_ba": Linear(4, 4),
                    "norm": torch.nn.LayerNorm(4),
                    "out_proj": Linear(4, 4),
                }
            ),
        }
    )

    # Layer 1: self_attn
    self_attn_layer = torch.nn.ModuleDict(
        {
            "input_layernorm": torch.nn.LayerNorm(4),
            "self_attn": torch.nn.ModuleDict(
                {
                    "q_proj": Linear(4, 4),
                    "k_proj": Linear(4, 4),
                    "v_proj": Linear(4, 4),
                    "o_proj": Linear(4, 4),
                }
            ),
        }
    )

    model = torch.nn.ModuleDict(
        {
            "layers": torch.nn.ModuleList([linear_attn_layer, self_attn_layer]),
        }
    )

    apply_quantization_config(
        model,
        config=QuantizationModifier(scheme="W4A16_ASYM").resolve_quantization_config(),
    )

    awq._set_resolved_mappings(model)

    # Should have 4 mappings:
    # 1. layer 0 input_layernorm -> linear_attn projections
    # 2. layer 0 linear_attn.norm -> linear_attn.out_proj
    # 3. layer 1 input_layernorm -> self_attn projections
    # 4. layer 1 self_attn.v_proj -> self_attn.o_proj
    assert len(awq._resolved_mappings) == 4

    # Check linear_attn input mapping
    linear_input_mapping = next(
        m for m in awq._resolved_mappings if m.smooth_name == "layers.0.input_layernorm"
    )
    assert set(linear_input_mapping.balance_names) == {
        "layers.0.linear_attn.in_proj_qkvz",
        "layers.0.linear_attn.in_proj_ba",
    }

    # Check linear_attn output mapping
    linear_output_mapping = next(
        m
        for m in awq._resolved_mappings
        if m.smooth_name == "layers.0.linear_attn.norm"
    )
    assert linear_output_mapping.balance_names == ["layers.0.linear_attn.out_proj"]

    # Check self_attn input mapping
    self_input_mapping = next(
        m for m in awq._resolved_mappings if m.smooth_name == "layers.1.input_layernorm"
    )
    assert set(self_input_mapping.balance_names) == {
        "layers.1.self_attn.q_proj",
        "layers.1.self_attn.k_proj",
        "layers.1.self_attn.v_proj",
    }

    # Check self_attn output mapping
    self_output_mapping = next(
        m
        for m in awq._resolved_mappings
        if m.smooth_name == "layers.1.self_attn.v_proj"
    )
    assert self_output_mapping.balance_names == ["layers.1.self_attn.o_proj"]


def _auto_awq_normalize(layers: list[torch.nn.Module], group_size) -> torch.Tensor:
    """
    Original AutoAwq implementation (need to call .mean(0) to get normalized layer
    means
    """
    # [STEP 1]: Compute per-channel mean of normalised weights
    # All layer weights are concatted together
    weight = torch.cat([bl.weight for bl in layers], dim=0)
    orig_shape = weight.shape
    # The weights are reshaped to be organised by quantization group
    if group_size is not None:
        weight = weight.view(-1, group_size)
    # Calculates the relative magnitude of the weights within
    # each of the quantization groups, and rescales each group
    # individually so that each group has weights on a 0-1 scale.
    weight.abs_()
    weight.div_(weight.amax(dim=1, keepdim=True) + 1e-6)
    return weight.view(orig_shape)


@torch.no_grad
@pytest.mark.unit
@pytest.mark.parametrize(
    "n_balance_layers, n_input_features, strategy, group_size",
    [
        (5, 32, QuantizationStrategy.CHANNEL, None),  # channel
        (4, 40, QuantizationStrategy.GROUP, 10),  # group
        (4, 40, QuantizationStrategy.TENSOR, None),  # tensor
        (3, 64, QuantizationStrategy.TENSOR_GROUP, 16),  # tensor_group
    ],
)
def test_compute_layer_means(n_balance_layers, n_input_features, strategy, group_size):
    """
    Confirm our logic to compute duo_scaling layer means via a running tally
    matches the original memory-intensive AutoAWQ implementation, which concats
    all balance layers into a single tensor before reducing to mean
    Large models were prone to fail at this step.
    """
    balance_layers = [
        torch.nn.Linear(n_input_features, 10) for _ in range(n_balance_layers)
    ]

    for balance_layer in balance_layers:
        setattr(
            balance_layer,
            "quantization_scheme",
            QuantizationScheme(
                targets=["Linear"],
                weights=QuantizationArgs(
                    strategy=strategy,
                    group_size=group_size,
                ),
            ),
        )

    match strategy:
        case QuantizationStrategy.GROUP | QuantizationStrategy.TENSOR_GROUP:
            group_size_arg = group_size
        case QuantizationStrategy.TENSOR:
            group_size_arg = n_input_features * 10
        case _:
            group_size_arg = None

    auto_awq_means = _auto_awq_normalize(balance_layers, group_size_arg).mean(0)

    llmc_awq_means = AWQModifier._compute_layer_means(balance_layers).to(
        auto_awq_means.dtype
    )

    assert_close(auto_awq_means, llmc_awq_means)


@pytest.mark.unit
@torch.no_grad
def test_compute_layer_means_does_not_modify_weights():
    """
    Test that _compute_layer_means does not modify the original layer weights.
    This is a regression test for a bug where in-place operations (abs_, div_)
    were modifying the original weights.
    """
    # Create test layers with known weight values
    n_layers = 3
    n_input_features = 16
    layers = [torch.nn.Linear(n_input_features, 8) for _ in range(n_layers)]

    # Set up quantization scheme for channel-wise quantization
    for layer in layers:
        setattr(
            layer,
            "quantization_scheme",
            QuantizationScheme(
                targets=["Linear"],
                weights=QuantizationArgs(
                    strategy=QuantizationStrategy.CHANNEL,
                ),
            ),
        )

    # Store copies of original weights before calling _compute_layer_means
    original_weights = [layer.weight.clone() for layer in layers]

    # Call _compute_layer_means which should NOT modify the original weights
    AWQModifier._compute_layer_means(layers)

    # Verify that the original weights remain unchanged
    for i, layer in enumerate(layers):
        assert_close(
            layer.weight,
            original_weights[i],
            msg=f"Layer {i} weight was modified by _compute_layer_means",
        )


@pytest.mark.unit
@pytest.mark.parametrize(
    "rows, cols, block_height, block_width",
    [
        (
            32,
            256,
            4,
            8,
        ),
        (
            4,
            3,
            2,
            1,
        ),
        (
            10,
            10,
            10,
            10,
        ),
        (
            512,
            256,
            128,
            128,
        ),
    ],
)
@torch.no_grad
def test_block_strategy_compute_layer_means(rows, cols, block_height, block_width):
    """
    Confirm our logic to compute layer means works for BLOCK quantization
    """
    lin = torch.nn.Linear(cols, rows)
    setattr(
        lin,
        "quantization_scheme",
        QuantizationScheme(
            targets=["Linear"],
            weights=QuantizationArgs(
                strategy=QuantizationStrategy.BLOCK,
                block_structure=[block_height, block_width],
            ),
        ),
    )
    # main
    llmc_awq_means = AWQModifier._compute_layer_means([lin])

    # ref
    num_heights = rows // block_height
    num_widths = cols // block_width

    ref_weight = torch.zeros_like(lin.weight)
    with torch.no_grad():
        for i, j in product(range(num_heights), range(num_widths)):
            block = lin.weight[
                i * block_height : (i + 1) * block_height,
                j * block_width : (j + 1) * block_width,
            ].abs()
            block = block / (block.max() + 1e-6)
            ref_weight[
                i * block_height : (i + 1) * block_height,
                j * block_width : (j + 1) * block_width,
            ] = block
    ref_means = ref_weight.sum(0, dtype=get_high_precision()) / ref_weight.size(0)

    # auto awq
    # we first reshape the weight such that it is effectively per-channel quantization
    # so that we can compare to the existing _auto_awq_normalize function
    orig_shape = lin.weight.shape
    q_args = lin.quantization_scheme.weights
    block_height, block_width = q_args.block_structure
    lin.weight.data = (  # (row, col)
        lin.weight.unflatten(0, (-1, block_height))  # = (num_H*block_H, num_W*block_W)
        .unflatten(-1, (-1, block_width))
        .transpose(1, 2)  # ↳ (num_H, num_W, block_H, block_W)
    )
    auto_awq_means = (
        _auto_awq_normalize([lin], block_height * block_width)
        .transpose(1, 2)
        .reshape(orig_shape)
        .mean(0)
        .to(llmc_awq_means.dtype)
    )

    # check
    assert_close(llmc_awq_means, ref_means, atol=1e-5, rtol=1e-5)
    assert_close(llmc_awq_means, auto_awq_means, atol=1e-5, rtol=1e-5)


@requires_gpu(1)
@pytest.mark.smoke
def test_awq_with_kv_cache_quantization():
    """Test AWQModifier with kv_cache_scheme runs without errors"""
    model_id = "nm-testing/tinysmokellama-3.2"
    model = AutoModelForCausalLM.from_pretrained(model_id, device_map="cuda")
    dataset = Dataset.from_dict({"text": ["Hello world " * 10]})

    recipe = [
        AWQModifier(),
        QuantizationModifier(
            config_groups={
                "group_0": QuantizationScheme(
                    targets=["Linear"],
                    weights=QuantizationArgs(
                        num_bits=8,
                        type=QuantizationType.INT,
                        strategy=QuantizationStrategy.GROUP,
                        group_size=32,
                        symmetric=True,
                        dynamic=False,
                    ),
                )
            },
            kv_cache_scheme=QuantizationArgs(
                num_bits=8,
                type=QuantizationType.FLOAT,
                strategy=QuantizationStrategy.TENSOR,
                symmetric=True,
                dynamic=False,
            ),
        ),
    ]

    oneshot(
        model=model,
        dataset=dataset,
        recipe=recipe,
        max_seq_length=16,
        num_calibration_samples=1,
    )

    # Verify quantization was applied
    assert hasattr(model.model.layers[0].self_attn, "kv_cache")


@requires_gpu(1)
@pytest.mark.smoke
def test_awq_raises_on_non_finite_identity_grid_loss():
    """Test AWQModifier raises when the identity grid loss is non-finite"""
    model_id = "nm-testing/tinysmokellama-3.2"
    model = AutoModelForCausalLM.from_pretrained(model_id, device_map="cuda")
    dataset = Dataset.from_dict({"text": ["Hello world " * 10]})

    self_attn = model.model.layers[0].self_attn
    forward_count = 0

    # hook will set weights to NaN after first forward pass,
    # so fp16 baseline has reasonable output but first scales
    # search does not, to test this specific edge case
    def corrupt_weights_after_baseline(module, _inputs, _output):
        nonlocal forward_count
        # Meta tracing also runs this hook; count only real forwards.
        if module.q_proj.weight.is_meta:
            return

        forward_count += 1
        if forward_count == 2:
            module.q_proj.weight.data.fill_(float("nan"))

    handle = self_attn.register_forward_hook(corrupt_weights_after_baseline)
    recipe = [
        AWQModifier(n_grid=3),
        QuantizationModifier(
            config_groups={
                "group_0": QuantizationScheme(
                    targets=["Linear"],
                    weights=QuantizationArgs(
                        num_bits=8,
                        type=QuantizationType.INT,
                        strategy=QuantizationStrategy.GROUP,
                        group_size=32,
                        symmetric=True,
                        dynamic=False,
                    ),
                )
            },
        ),
    ]

    try:
        with pytest.raises(Exception, match="No finite loss"):
            oneshot(
                model=model,
                dataset=dataset,
                recipe=recipe,
                max_seq_length=16,
                num_calibration_samples=1,
            )
    finally:
        handle.remove()


@pytest.mark.unit
@pytest.mark.parametrize(
    "n_grid, duo_scaling",
    [
        (20, True),
        (10, False),
        (30, "both"),
    ],
)
def test_get_grid_search_params(n_grid, duo_scaling):
    awq = AWQModifier(n_grid=n_grid, duo_scaling=duo_scaling)

    grid_search_params = awq._get_grid_search_params()

    assert (
        0.0,
        False,
    ) in grid_search_params, "Identity scale case (0.0, False) should be in grid search"

    assert all(ratio >= 0.0 for ratio, _ in grid_search_params), "ratio<0 found"
    assert all(ratio <= 1.0 for ratio, _ in grid_search_params), "ratio>1 found"

    assert (
        len(grid_search_params) == n_grid
    ), f"Expected {n_grid} grid points, found {len(grid_search_params)}"

    n_false = len(
        [ratio for (ratio, duo_scaling) in grid_search_params if duo_scaling is False]
    )
    n_true = len(
        [ratio for (ratio, duo_scaling) in grid_search_params if duo_scaling is True]
    )
    if duo_scaling is False:
        assert n_false == n_grid
        assert n_true == 0
    elif duo_scaling is True:
        # duo_scaling True is hard-coded to include (0.0, False) case
        assert n_false == 1
        assert n_true == n_grid - 1
    else:
        assert abs(n_false - n_true) <= 1


@requires_compute_capability(9, 0)  # Requires H100 or higher
@torch.no_grad()
def test_awq_nvfp4_saves_fused_global_scale(tmp_path):
    """
    Test that AWQ with NVFP4 (TENSOR_GROUP) properly saves and fuses global_scale.

    This is a regression test for bugs where:
    1. get_qparams() was iterated without .items()
    2. qparams were assigned to wrong attributes (scale instead of weight_scale)

    Requires H100+ GPU for NVFP4 support.
    """
    from transformers import AutoModelForCausalLM

    from llmcompressor import oneshot

    model_id = "nm-testing/tinysmokellama-3.2"
    output = tmp_path / "nvfp4_awq_output"
    device = 0 if torch.accelerator.is_available() else "cpu"

    # NVFP4 AWQ recipe targeting one layer
    recipe = [
        AWQModifier(duo_scaling=False),
        QuantizationModifier(
            scheme="NVFP4",
            targets=["Linear"],
            ignore=["lm_head", "re:model\\.layers\\.(?!0\\.).*"],  # Only layer 0
        ),
    ]

    # Quantize
    oneshot(
        model=model_id,
        dataset="open_platypus",
        output_dir=output,
        recipe=recipe,
        num_calibration_samples=8,
        splits={"calibration": "train[:8]"},
    )

    # Load quantized model
    model = AutoModelForCausalLM.from_pretrained(output, device_map=device)

    # Check layer 0 has global_scale attributes
    layer_0 = model.model.layers[0]

    # Check QKV
    for proj_name in ["q_proj", "k_proj", "v_proj"]:
        proj = getattr(layer_0.self_attn, proj_name)
        assert hasattr(
            proj, "weight_global_scale"
        ), f"{proj_name} missing weight_global_scale"

        gs = proj.weight_global_scale.item()
        assert gs > 0, f"{proj_name} global_scale should be positive, got {gs}"
        assert gs > 1e-10, f"{proj_name} global_scale too small: {gs}"
        assert gs < 1e10, f"{proj_name} global_scale too large: {gs}"

    # Verify QKV global_scales are fused (identical)
    q_gs = layer_0.self_attn.q_proj.weight_global_scale.item()
    k_gs = layer_0.self_attn.k_proj.weight_global_scale.item()
    v_gs = layer_0.self_attn.v_proj.weight_global_scale.item()

    assert abs(q_gs - k_gs) < 1e-6, f"QKV not fused: Q={q_gs}, K={k_gs}"
    assert abs(k_gs - v_gs) < 1e-6, f"QKV not fused: K={k_gs}, V={v_gs}"

    # Check gate/up
    for proj_name in ["gate_proj", "up_proj"]:
        proj = getattr(layer_0.mlp, proj_name)
        assert hasattr(
            proj, "weight_global_scale"
        ), f"{proj_name} missing weight_global_scale"

        gs = proj.weight_global_scale.item()
        assert gs > 0, f"{proj_name} global_scale should be positive, got {gs}"
        assert gs > 1e-10, f"{proj_name} global_scale too small: {gs}"
        assert gs < 1e10, f"{proj_name} global_scale too large: {gs}"

    # Verify gate/up global_scales are fused (identical)
    gate_gs = layer_0.mlp.gate_proj.weight_global_scale.item()
    up_gs = layer_0.mlp.up_proj.weight_global_scale.item()

    assert abs(gate_gs - up_gs) < 1e-6, f"gate/up not fused: gate={gate_gs}, up={up_gs}"

    # Verify QKV and gate/up are NOT fused together
    assert abs(q_gs - gate_gs) > 1e-6, f"QKV and gate/up incorrectly fused: {q_gs}"


@pytest.mark.unit
@pytest.mark.parametrize(
    "offload_device,held",
    [(None, True), (torch.device("cpu"), False), (torch.device("cuda"), True)],
    ids=["no-offload", "cpu", "gpu"],
)
def test_estimate_sequential_memory(offload_device, held):
    awq = AWQModifier(
        mappings=[
            AWQMapping(
                "re:.*input_layernorm",
                ["re:.*q_proj", "re:.*k_proj", "re:.*v_proj"],
            ),
            AWQMapping("re:.*up_proj", ["re:.*down_proj"]),
        ],
        offload_device=offload_device,
    )
    self_attn = torch.nn.ModuleDict(
        {name: Linear(8, 8) for name in ("q_proj", "k_proj", "v_proj", "o_proj")}
    )
    mlp = torch.nn.ModuleDict({"up_proj": Linear(8, 16), "down_proj": Linear(16, 8)})
    model = torch.nn.ModuleDict(
        {
            "decoder": torch.nn.ModuleDict(
                {
                    "input_layernorm": torch.nn.LayerNorm(8),
                    "self_attn": self_attn,
                    "mlp": mlp,
                }
            )
        }
    )
    apply_quantization_config(
        model,
        config=QuantizationModifier(scheme="W4A16_ASYM").resolve_quantization_config(),
    )
    awq._set_resolved_mappings(model)

    tokens, value_bytes = 10, 4  # float32
    # inputs cached on a gpu count against its memory, even when offloaded there
    held_per_feature = tokens * value_bytes if held else 0

    # parent module: input and output widths are those of the balance layers
    qkv_weights = 3 * 8 * 8 * value_bytes
    assert awq.estimate_sequential_memory(self_attn, tokens) == (
        held_per_feature * 8,
        2 * tokens * 8 * value_bytes + qkv_weights,
    )

    # parent Linear: its own output width
    down_weight = 16 * 8 * value_bytes
    assert awq.estimate_sequential_memory(mlp.down_proj, tokens) == (
        held_per_feature * 16,
        2 * tokens * 8 * value_bytes + down_weight,
    )

    # modules which are not mapping parents cache nothing
    assert awq.estimate_sequential_memory(self_attn.q_proj, tokens) == (0, 0)
    assert awq.estimate_sequential_memory(model, tokens) == (0, 0)


class _TinyGQAAttention(torch.nn.Module):
    """Four query heads consume two KV heads of dimension two."""

    def __init__(self):
        super().__init__()
        self.v_proj = Linear(8, 4, bias=False)
        self.o_proj = Linear(8, 8, bias=False)

    def forward(self, hidden_states):
        values = self.v_proj(hidden_states)
        # repeat_kv layout: each KV head is repeated contiguously.
        repeated = values.unflatten(-1, (2, 2)).repeat_interleave(2, dim=-2)
        return self.o_proj(repeated.flatten(-2))


# Group quantization makes the search sensitive to nonuniform channel scales.
_GQA_QUANT_SCHEME = QuantizationScheme(
    targets=["Linear"],
    weights=QuantizationArgs(
        num_bits=4,
        type=QuantizationType.INT,
        strategy=QuantizationStrategy.GROUP,
        group_size=4,
        symmetric=False,
        dynamic=False,
    ),
)


@pytest.mark.unit
@pytest.mark.parametrize("grouped_query_smoothing", [False, True])
@torch.no_grad()
def test_grouped_query_smoothing(grouped_query_smoothing):
    """Opted-in smoothing changes O weights but preserves the FP function."""
    torch.manual_seed(0)
    attention = _TinyGQAAttention()
    model = torch.nn.ModuleDict({"self_attn": attention})
    model.config = SimpleNamespace(
        num_attention_heads=4, num_key_value_heads=2, head_dim=2
    )
    apply_quantization_config(
        model,
        config=QuantizationModifier(
            config_groups={"group_0": _GQA_QUANT_SCHEME}
        ).resolve_quantization_config(),
    )
    # Disable fake-quantized forwards, not the explicit quantization in the search.
    for module in model.modules():
        module.quantization_enabled = False
    awq = AWQModifier(
        mappings=[AWQMapping("self_attn.v_proj", ["self_attn.o_proj"])],
        grouped_query_smoothing=grouped_query_smoothing,
        offload_device=None,
    )
    awq._set_resolved_mappings(model)
    assert len(awq._resolved_mappings) == int(grouped_query_smoothing)

    hidden_states = torch.randn(4, 32, 8)
    original_o_weight = attention.o_proj.weight.clone()
    awq._setup_activation_cache_hooks()
    try:
        expected_output = attention(hidden_states)
    finally:
        awq.remove_hooks()

    # Runs the real _compute_best_scale grid search for the enabled mapping.
    awq._apply_smoothing(model)

    if grouped_query_smoothing:
        assert not torch.allclose(attention.o_proj.weight, original_o_weight)
    else:
        assert torch.equal(attention.o_proj.weight, original_o_weight)
    assert_close(attention(hidden_states), expected_output, atol=1e-6, rtol=1e-5)
    assert not awq._parent_args_cache
    assert not awq._smooth_activation_stats


class _TinyMixedPrecisionAttention(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = Linear(8, 8, bias=False)
        self.v_proj = Linear(8, 8, bias=False)

    def forward(self, hidden_states):
        return self.q_proj(hidden_states) + self.v_proj(hidden_states)


@pytest.mark.unit
@pytest.mark.parametrize(
    "q_weights,v_weights",
    [
        (
            QuantizationArgs(
                num_bits=4,
                type=QuantizationType.INT,
                strategy=QuantizationStrategy.GROUP,
                group_size=4,
                symmetric=False,
                dynamic=False,
            ),
            QuantizationArgs(
                num_bits=8,
                type=QuantizationType.INT,
                strategy=QuantizationStrategy.CHANNEL,
                symmetric=True,
                dynamic=False,
            ),
        ),
        (
            QuantizationArgs(
                num_bits=8,
                type=QuantizationType.INT,
                strategy=QuantizationStrategy.GROUP,
                group_size=4,
                symmetric=True,
                dynamic=False,
            ),
            QuantizationArgs(
                num_bits=4,
                type=QuantizationType.INT,
                strategy=QuantizationStrategy.GROUP,
                group_size=4,
                symmetric=False,
                dynamic=False,
            ),
        ),
    ],
    ids=["group-w4-and-channel-w8", "group-w8-and-group-w4"],
)
@torch.no_grad()
def test_compute_best_scale_uses_per_layer_w_qscheme(q_weights, v_weights):
    """Each balance layer must be quantized with its own weight scheme during search."""
    torch.manual_seed(0)
    attention = _TinyMixedPrecisionAttention()
    model = torch.nn.ModuleDict(
        {
            "input_layernorm": torch.nn.LayerNorm(8),
            "self_attn": attention,
        }
    )
    apply_quantization_config(
        model,
        config=QuantizationModifier(
            config_groups={
                "q_group": QuantizationScheme(
                    targets=["re:.*q_proj$"], weights=q_weights
                ),
                "v_group": QuantizationScheme(
                    targets=["re:.*v_proj$"], weights=v_weights
                ),
            }
        ).resolve_quantization_config(),
    )
    for module in model.modules():
        module.quantization_enabled = False

    awq = AWQModifier(
        mappings=[
            AWQMapping("input_layernorm", ["self_attn.q_proj", "self_attn.v_proj"])
        ],
        n_grid=3,
        offload_device=None,
    )
    awq._set_resolved_mappings(model)

    hidden_states = torch.randn(4, 16, 8)
    awq._setup_activation_cache_hooks()
    try:
        expected_output = attention(model["input_layernorm"](hidden_states))
    finally:
        awq.remove_hooks()

    recorded_calls = []

    def spy_forward_quantize(module, value, base_name, args):
        recorded_calls.append((module, args))
        return forward_quantize(module, value, base_name, args)

    with patch(
        "llmcompressor.modifiers.transform.awq.base.forward_quantize",
        side_effect=spy_forward_quantize,
    ):
        awq._apply_smoothing(model)

    q_calls = [args for mod, args in recorded_calls if mod is attention.q_proj]
    v_calls = [args for mod, args in recorded_calls if mod is attention.v_proj]
    assert len(q_calls) == 3
    assert len(v_calls) == 3
    assert all(args is attention.q_proj.quantization_scheme.weights for args in q_calls)
    assert all(args is attention.v_proj.quantization_scheme.weights for args in v_calls)
    assert_close(
        attention(model["input_layernorm"](hidden_states)),
        expected_output,
        atol=1e-5,
        rtol=1e-5,
    )


class _TinyFusedQKVAttention(torch.nn.Module):
    def __init__(self, bias: bool):
        super().__init__()
        self.qkv_proj = Linear(8, 24, bias=bias)
        self.o_proj = Linear(8, 8, bias=bias)

    def forward(self, hidden_states):
        q, k, v = self.qkv_proj(hidden_states).chunk(3, dim=-1)
        scores = torch.matmul(q, k.transpose(-2, -1)) / (q.size(-1) ** 0.5)
        attn_out = torch.matmul(torch.softmax(scores, dim=-1), v)
        return self.o_proj(attn_out)


@pytest.mark.unit
@pytest.mark.parametrize("bias", [True, False], ids=["with-bias", "without-bias"])
@torch.no_grad()
def test_apply_smoothing_fused_qkv_bias(bias):
    """Fused qkv_proj smoothing scales only the trailing V slice of weight and bias."""
    torch.manual_seed(0)
    attention = _TinyFusedQKVAttention(bias=bias)
    model = torch.nn.ModuleDict({"self_attn": attention})
    apply_quantization_config(
        model,
        config=QuantizationModifier(
            config_groups={"group_0": _GQA_QUANT_SCHEME}
        ).resolve_quantization_config(),
    )
    for module in model.modules():
        module.quantization_enabled = False

    awq = AWQModifier(
        mappings=[AWQMapping("self_attn.qkv_proj", ["self_attn.o_proj"])],
        n_grid=5,
        offload_device=None,
    )
    awq._set_resolved_mappings(model)
    assert len(awq._resolved_mappings) == 1

    hidden_states = torch.randn(4, 16, 8)
    orig_qkv_weight = attention.qkv_proj.weight.clone()
    orig_qkv_bias = attention.qkv_proj.bias.clone() if bias else None
    orig_o_weight = attention.o_proj.weight.clone()

    awq._setup_activation_cache_hooks()
    try:
        expected_output = attention(hidden_states)
    finally:
        awq.remove_hooks()

    awq._apply_smoothing(model)

    # Q and K slices (first 16 rows) must remain completely untouched
    assert torch.equal(attention.qkv_proj.weight[:16], orig_qkv_weight[:16])
    # V slice (last 8 rows) must be scaled
    assert not torch.allclose(attention.qkv_proj.weight[16:], orig_qkv_weight[16:])

    if bias:
        assert torch.equal(attention.qkv_proj.bias[:16], orig_qkv_bias[:16])
        applied_scales = attention.o_proj.weight[0] / orig_o_weight[0]
        assert not torch.allclose(applied_scales, torch.ones_like(applied_scales))
        assert_close(
            attention.qkv_proj.bias[16:],
            orig_qkv_bias[16:] / applied_scales,
            atol=1e-6,
            rtol=1e-5,
        )
    else:
        assert attention.qkv_proj.bias is None

    assert_close(attention(hidden_states), expected_output, atol=1e-5, rtol=1e-5)
    assert not awq._parent_args_cache
    assert not awq._smooth_activation_stats


@pytest.mark.unit
@torch.no_grad()
def test_apply_smoothing_standard_bias():
    """Standard smooth_layer with bias.size(0) == scales.size(0) scales full bias."""
    torch.manual_seed(0)

    class _TinyVOAttention(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.v_proj = Linear(8, 8, bias=True)
            self.o_proj = Linear(8, 8, bias=True)

        def forward(self, hidden_states):
            return self.o_proj(self.v_proj(hidden_states))

    attention = _TinyVOAttention()
    model = torch.nn.ModuleDict({"self_attn": attention})
    apply_quantization_config(
        model,
        config=QuantizationModifier(
            config_groups={"group_0": _GQA_QUANT_SCHEME}
        ).resolve_quantization_config(),
    )
    for module in model.modules():
        module.quantization_enabled = False

    awq = AWQModifier(
        mappings=[AWQMapping("self_attn.v_proj", ["self_attn.o_proj"])],
        n_grid=5,
        offload_device=None,
    )
    awq._set_resolved_mappings(model)

    hidden_states = torch.randn(4, 16, 8)
    orig_v_bias = attention.v_proj.bias.clone()
    orig_o_weight = attention.o_proj.weight.clone()

    awq._setup_activation_cache_hooks()
    try:
        expected_output = attention(hidden_states)
    finally:
        awq.remove_hooks()

    awq._apply_smoothing(model)

    applied_scales = attention.o_proj.weight[0] / orig_o_weight[0]
    assert not torch.allclose(applied_scales, torch.ones_like(applied_scales))
    assert_close(
        attention.v_proj.bias,
        orig_v_bias / applied_scales,
        atol=1e-6,
        rtol=1e-5,
    )
    assert_close(attention(hidden_states), expected_output, atol=1e-5, rtol=1e-5)


@pytest.mark.unit
@pytest.mark.parametrize(
    "rows,cols,block_h,block_w",
    [(64, 128, 128, 128), (192, 320, 128, 128), (17, 19, 8, 8)],
)
def test_awq_compute_layer_means_block_non_divisible(rows, cols, block_h, block_w):
    from compressed_tensors.quantization import (
        QuantizationArgs,
        QuantizationScheme,
        QuantizationStrategy,
    )

    torch.manual_seed(0)
    lin = torch.nn.Linear(cols, rows, bias=False)
    scheme = QuantizationScheme(
        targets=["Linear"],
        weights=QuantizationArgs(
            num_bits=8,
            type="float",
            strategy=QuantizationStrategy.BLOCK,
            block_structure=[block_h, block_w],
        ),
    )
    lin.quantization_scheme = scheme

    got = AWQModifier._compute_layer_means([lin])

    # Manual per-block reference normalization without padding contamination
    w = lin.weight.detach().abs().clone()
    ref_norm = torch.empty_like(w)
    for r0 in range(0, rows, block_h):
        r1 = min(r0 + block_h, rows)
        for c0 in range(0, cols, block_w):
            c1 = min(c0 + block_w, cols)
            blk = w[r0:r1, c0:c1]
            ref_norm[r0:r1, c0:c1] = blk / (blk.max() + 1e-6)
    expected = ref_norm.mean(dim=0).to(got.dtype)

    torch.testing.assert_close(got, expected, atol=1e-6, rtol=1e-6)


class _TinyNVFP4FusedSiblingModel(torch.nn.Module):
    def __init__(self, d=32):
        super().__init__()
        self.input_layernorm = torch.nn.RMSNorm(d)
        self.self_attn = torch.nn.Module()
        self.self_attn.q_a_proj = torch.nn.Linear(d, d, bias=False)
        self.self_attn.kv_a_proj_with_mqa = torch.nn.Linear(d, d, bias=False)
        self.self_attn.g_proj = torch.nn.Linear(d, d, bias=False)

    def forward(self, hidden_states):
        x = self.input_layernorm(hidden_states)
        return (
            self.self_attn.q_a_proj(x)
            + self.self_attn.kv_a_proj_with_mqa(x)
            + self.self_attn.g_proj(x)
        )


def _make_nvfp4_fused_sibling_awq(model):
    awq = AWQModifier(
        mappings=[
            AWQMapping(
                "re:.*input_layernorm$",
                ["re:.*q_a_proj$", "re:.*kv_a_proj_with_mqa$"],
            )
        ],
        duo_scaling=False,
        n_grid=2,
        offload_device=None,
    )
    awq._set_resolved_mappings(model)
    return awq


def _run_awq_smoothing(model, awq):
    hidden_states = torch.randn(2, 4, 32)
    awq._setup_activation_cache_hooks()
    try:
        with torch.no_grad():
            model(hidden_states)
    finally:
        awq.remove_hooks()
    awq._apply_smoothing(model)


@pytest.mark.unit
@torch.no_grad()
def test_awq_nvfp4_fused_sibling_not_patched_independent_pipeline():
    torch.manual_seed(0)
    b = _TinyNVFP4FusedSiblingModel()
    b.self_attn.q_a_proj.weight.mul_(0.05)
    b.self_attn.kv_a_proj_with_mqa.weight.mul_(20.0)
    apply_quantization_config(
        b,
        config=QuantizationModifier(scheme="NVFP4A16").resolve_quantization_config(),
    )
    b.apply(disable_quantization)

    awq = _make_nvfp4_fused_sibling_awq(b)
    _run_awq_smoothing(b, awq)

    assert torch.equal(
        b.self_attn.q_a_proj.weight_global_scale,
        b.self_attn.kv_a_proj_with_mqa.weight_global_scale,
    )


@pytest.mark.unit
@torch.no_grad()
def test_awq_nvfp4_fused_sibling_sequential_pipeline_global_scale():
    from llmcompressor.modifiers.quantization.calibration import (
        observe,
        update_qparams,
    )

    torch.manual_seed(0)
    b = _TinyNVFP4FusedSiblingModel()
    b.self_attn.q_a_proj.weight.mul_(0.05)
    b.self_attn.kv_a_proj_with_mqa.weight.mul_(20.0)
    b.self_attn.g_proj.weight.mul_(100.0)
    qmod = QuantizationModifier(targets="Linear", scheme="NVFP4A16")
    apply_quantization_config(
        b, qmod.resolve_quantization_config(has_calibration_data=True)
    )
    b.apply(disable_quantization)
    qmod.start_calibration(b)
    b.apply(disable_quantization)

    awq = _make_nvfp4_fused_sibling_awq(b)
    _run_awq_smoothing(b, awq)

    assert torch.equal(
        b.self_attn.q_a_proj.weight_global_scale,
        b.self_attn.kv_a_proj_with_mqa.weight_global_scale,
    )

    layers = [
        b.self_attn.q_a_proj,
        b.self_attn.kv_a_proj_with_mqa,
        b.self_attn.g_proj,
    ]
    observe(layers, "weight")
    update_qparams(layers, "weight")

    q_a_proj, kv_a_proj, g_proj = layers
    assert torch.equal(q_a_proj.weight_global_scale, kv_a_proj.weight_global_scale)
    assert torch.equal(q_a_proj.weight_global_scale, g_proj.weight_global_scale)
    assert all(not layer.weight_observer.has_statistics for layer in layers)
