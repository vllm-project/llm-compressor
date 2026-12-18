import pytest
import torch

ergo = pytest.importorskip("transformers.models.ergo.modeling_ergo")

from llmcompressor.modeling.restructures.moe.context import (  # noqa: E402
    moe_calibration_context,
)
from llmcompressor.modeling.restructures.moe.linear_experts import (  # noqa: E402
    LinearExperts2D,
)


def _make_ergo_experts():
    # ErgoExperts hard-code ACT2FN["relu2"], which ErgoConfig does not declare
    # as hidden_act, and run at full hidden width (no latent size).
    config = ergo.ErgoConfig(
        hidden_size=32,
        moe_intermediate_size=16,
        num_experts=8,
        num_experts_per_tok=2,
        hidden_act="relu2",
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
    )
    torch.manual_seed(0)
    source = ergo.ErgoExperts(config)
    with torch.no_grad():
        source.up_proj.normal_(std=0.1)
        source.down_proj.normal_(std=0.1)
        source.post_expert_norm.weight.uniform_(0.5, 1.5)
    return config, source


def _routing(num_tokens, num_experts, top_k):
    scores = torch.rand(num_tokens, num_experts)
    top_k_weights, top_k_index = scores.topk(top_k, dim=-1)
    return top_k_index, top_k_weights


@pytest.mark.parametrize("calibrate_all", [False, True])
@torch.no_grad()
def test_post_expert_norm_parity(calibrate_all):
    config, source = _make_ergo_experts()
    linear = LinearExperts2D.get_linear_experts_cls(type(source)).from_experts_module(
        source, config
    )
    assert linear.has_post_expert_norm
    torch.testing.assert_close(
        linear.post_expert_norm.weight, source.post_expert_norm.weight
    )

    hidden_states = torch.randn(12, config.hidden_size)
    top_k_index, top_k_weights = _routing(12, config.num_experts, 2)

    expected = source(hidden_states, top_k_index, top_k_weights)
    if calibrate_all:
        with moe_calibration_context():
            actual = linear(hidden_states, top_k_index, top_k_weights)
    else:
        actual = linear(hidden_states, top_k_index, top_k_weights)

    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


@torch.no_grad()
def test_post_expert_norm_repack():
    config, source = _make_ergo_experts()
    linear = LinearExperts2D.get_linear_experts_cls(type(source)).from_experts_module(
        source, config
    )
    fused = linear.to_experts_module()
    assert isinstance(fused, ergo.ErgoExperts)
    torch.testing.assert_close(
        fused.post_expert_norm.weight, source.post_expert_norm.weight
    )
    torch.testing.assert_close(fused.up_proj, source.up_proj)
    torch.testing.assert_close(fused.down_proj, source.down_proj)
