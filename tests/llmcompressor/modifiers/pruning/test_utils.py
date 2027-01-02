"""
Unit tests for the expert pruning utilities shared by the pruning modifiers
(``llmcompressor.modifiers.pruning.expert_sparsity.utils``): structural MoE
layer pruning, which slices the expert module list and reorders the router.
"""

import pytest
import torch
import torch.nn as nn

from llmcompressor.modeling.restructures.moe.linear_experts import ExpertMLP
from llmcompressor.modifiers.pruning.expert_sparsity import utils
from llmcompressor.modifiers.pruning.mone.utils import mone_collapse_moe_layer
from tests.llmcompressor.modifiers.pruning.fake_moe import FakeMoEConfig, FakeMoEModel


@pytest.mark.unit
def test_score_correction_bias_lookup_order():
    moe = nn.Module()
    router = nn.Linear(3, 4)
    assert utils.get_score_correction_bias(router) is None

    moe.e_score_correction_bias = torch.ones(4)
    router.moe_statics = nn.Module()
    router.e_score_correction_bias = None
    assert utils.get_score_correction_bias(router, moe)[0] is moe

    router.moe_statics.e_score_correction_bias = torch.ones(1, 4)
    assert utils.get_score_correction_bias(router, moe)[0] is router.moe_statics

    router.e_score_correction_bias = torch.ones(4)
    assert utils.get_score_correction_bias(router, moe)[0] is router


@pytest.mark.unit
@pytest.mark.parametrize(
    "owner_path", ["gate", "gate.moe_statics", pytest.param("", id="moe_block")]
)
@pytest.mark.parametrize("shape", [(4,), (1, 4)], ids=["vector", "row"])
@pytest.mark.parametrize(
    "storage", ["trainable", "frozen", "persistent", "nonpersistent"]
)
def test_reorder_router_preserves_score_correction_bias(owner_path, shape, storage):
    moe = nn.Module()
    moe.gate = nn.Linear(3, 4)
    moe.gate.moe_statics = nn.Module()
    owner = moe.get_submodule(owner_path)
    name = "e_score_correction_bias"
    bias = torch.arange(1, 5, dtype=torch.float64).reshape(shape)
    is_parameter = storage in ("trainable", "frozen")
    if is_parameter:
        owner.register_parameter(
            name, nn.Parameter(bias, requires_grad=storage == "trainable")
        )
    else:
        owner.register_buffer(name, bias, persistent=storage == "persistent")

    holder, original = utils.get_score_correction_bias(moe.gate, moe)
    assert holder is owner
    assert original is owner.e_score_correction_bias
    weight, router_bias = moe.gate.weight, moe.gate.bias
    order = [3, 1]
    utils.reorder_router(moe.gate, order, moe_module=moe)

    assert torch.equal(moe.gate.weight, weight[order])
    assert torch.equal(moe.gate.bias, router_bias[order])
    actual = owner.e_score_correction_bias
    torch.testing.assert_close(actual, bias[..., order], rtol=0, atol=0)
    assert actual.is_contiguous()
    assert actual.requires_grad == (storage == "trainable")
    assert isinstance(actual, nn.Parameter) == is_parameter
    assert (name in dict(owner.named_parameters())) == is_parameter
    assert (name in dict(owner.named_buffers())) == (not is_parameter)
    assert (name in owner.state_dict()) == (storage != "nonpersistent")


@pytest.mark.unit
def test_reorder_router_uses_correction_bias_device():
    """The bias can be materialized separately from an offloaded router."""
    router = nn.Linear(3, 4, device="meta")
    router.moe_statics = nn.Module()
    bias = torch.arange(4, device="cpu").float().unsqueeze(0)
    router.moe_statics.register_buffer("e_score_correction_bias", bias)

    utils.reorder_router(router, [2])

    assert router.weight.is_meta
    actual = router.moe_statics.e_score_correction_bias
    torch.testing.assert_close(actual, bias[:, [2]], rtol=0, atol=0)


@pytest.mark.unit
@pytest.mark.parametrize("shape", [(2,), (1, 2), (4, 1), (2, 4), (1, 1, 4)])
def test_reorder_router_rejects_invalid_correction_bias_before_mutation(shape):
    router = nn.Linear(3, 4)
    router.moe_statics = nn.Module()
    router.moe_statics.register_buffer("e_score_correction_bias", torch.ones(shape))
    weight, bias = router.weight, router.bias
    with pytest.raises(ValueError, match="e_score_correction_bias"):
        utils.reorder_router(router, [0, 1])
    assert router.weight is weight
    assert router.bias is bias
    assert router.out_features == 4


@pytest.mark.unit
@pytest.mark.parametrize("mone", [False, True], ids=["prune", "mone"])
def test_invalid_correction_bias_leaves_experts_unchanged(mone):
    config = FakeMoEConfig(num_experts=4, num_hidden_layers=1)
    layer = FakeMoEModel(config).layers[0]
    layer.gate.moe_statics = nn.Module()
    layer.gate.moe_statics.register_buffer("e_score_correction_bias", torch.ones(4, 1))
    modules = layer.experts._modules.copy()

    with pytest.raises(ValueError, match="e_score_correction_bias"):
        if mone:
            novices = torch.zeros(2, config.hidden_size)
            mone_collapse_moe_layer("layers.0", layer, [1, 3], [0, 2], novices)
        else:
            utils.prune_moe_layer("layers.0", layer, [1, 3])

    assert layer.experts._modules == modules
    assert layer.experts.num_experts == layer.num_experts == 4
    assert layer.experts.novices is None


@pytest.mark.unit
def test_prune_moe_layer_slices_experts_and_router():
    config = FakeMoEConfig(num_experts=8)
    model = FakeMoEModel(config)
    layer = model.layers[0]
    original_experts = [
        expert for expert in layer.experts.children() if isinstance(expert, ExpertMLP)
    ]
    original_router_weight = layer.gate.weight.detach().clone()

    retained = [1, 2, 4, 6, 7]
    assert utils.prune_moe_layer("layers.0", layer, retained) == retained

    # retained experts are kept, in order, as the same module objects
    pruned_experts = [
        expert for expert in layer.experts.children() if isinstance(expert, ExpertMLP)
    ]
    assert len(pruned_experts) == 5
    for new_idx, original_idx in enumerate(retained):
        assert pruned_experts[new_idx] is original_experts[original_idx]

    # the router is sliced to the retained experts, and every expert-count
    # attribute in the layer is updated
    torch.testing.assert_close(layer.gate.weight, original_router_weight[retained])
    assert layer.gate.out_features == 5
    assert layer.gate.num_experts == 5
    assert layer.experts.num_experts == 5
    assert layer.num_experts == 5


@pytest.mark.unit
@pytest.mark.parametrize("bias_owner", ["router", "moe_block"])
def test_prune_moe_layer_resizes_correction_bias(bias_owner):
    """Group-limited routers carry a per-expert score-correction bias, either
    on the router itself or on the MoE block (e.g. Hy3); it is sliced along
    with the router's experts."""
    config = FakeMoEConfig(num_experts=8)
    model = FakeMoEModel(config)
    layer = model.layers[0]
    bias_holder = layer.gate if bias_owner == "router" else layer
    bias_holder.register_buffer(
        "e_score_correction_bias", torch.arange(8, dtype=torch.float32)
    )

    retained = [1, 2, 3, 5, 6, 7]
    utils.prune_moe_layer("layers.0", layer, retained)

    torch.testing.assert_close(
        bias_holder.e_score_correction_bias,
        torch.tensor(retained, dtype=torch.float32),
    )
