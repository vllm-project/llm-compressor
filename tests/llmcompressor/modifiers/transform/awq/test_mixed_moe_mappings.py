import pytest
import torch
from compressed_tensors.utils import match_modules_set
from transformers import (
    AfmoeConfig,
    AutoModelForCausalLM,
    DeepseekV3Config,
    Glm4MoeConfig,
)

from llmcompressor.modeling.restructures.moe.linearize import linearize_moe
from llmcompressor.modifiers.transform.awq.dynamic_mappings import (
    get_layer_mappings_from_model,
)

_COMMON = {
    "vocab_size": 64,
    "hidden_size": 64,
    "intermediate_size": 96,
    "moe_intermediate_size": 32,
    "num_hidden_layers": 4,
    "num_attention_heads": 4,
    "num_key_value_heads": 4,
    "num_experts_per_tok": 2,
}


def _glm4_moe(num_dense):
    return Glm4MoeConfig(
        **_COMMON,
        n_routed_experts=4,
        n_shared_experts=1,
        first_k_dense_replace=num_dense,
    )


def _deepseek_v3(num_dense):
    return DeepseekV3Config(
        **_COMMON,
        n_routed_experts=4,
        n_shared_experts=1,
        n_group=1,
        topk_group=1,
        first_k_dense_replace=num_dense,
    )


def _afmoe(num_dense):
    return AfmoeConfig(
        **_COMMON,
        num_experts=4,
        num_shared_experts=1,
        num_dense_layers=num_dense,
    )


@pytest.mark.unit
@pytest.mark.parametrize("num_dense", [0, 2, 4])
@pytest.mark.parametrize("make_config", [_glm4_moe, _deepseek_v3, _afmoe])
def test_mixed_moe_mappings_preserve_outputs(make_config, num_dense):
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(make_config(num_dense)).eval()
    linearize_moe(model)
    input_ids = torch.randint(0, _COMMON["vocab_size"], (2, 16))

    with torch.no_grad():
        # some routers initialize to zero, which would hide an unbalanced router
        for param in model.parameters():
            if param.ndim > 1:
                param.normal_(std=0.1)
        expected = model(input_ids).logits

        smoothed = set()
        for mapping in get_layer_mappings_from_model(model):
            groups = list(
                match_modules_set(
                    model, (mapping.smooth_layer, *mapping.balance_layers)
                )
            )
            assert groups
            for smooth_layers, *balance_layers in groups:
                assert len(smooth_layers) == 1
                smoothed.add(smooth_layers[0])
                balance = [module for modules in balance_layers for module in modules]
                scales = torch.rand(balance[0].weight.shape[1]) + 0.5
                weight = smooth_layers[0].weight
                weight.div_(scales if weight.ndim == 1 else scales[:, None])
                for module in balance:
                    module.weight.mul_(scales)

        # tolerance covers float32 noise, an unbalanced consumer shifts logits by >0.1
        torch.testing.assert_close(model(input_ids).logits, expected, rtol=0, atol=1e-3)

    # outputs are also preserved when nothing is smoothed, so check every FFN norm was
    norm = "pre_mlp_layernorm" if make_config is _afmoe else "post_attention_layernorm"
    assert all(getattr(layer, norm) in smoothed for layer in model.model.layers)
