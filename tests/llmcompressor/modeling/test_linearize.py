import gc
import os
from pathlib import Path

import pytest
import torch
from compressed_tensors.utils import patch_attr
from huggingface_hub.errors import StrictDataclassError
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForCausalLM
from transformers import initialization as init
from transformers.models.deepseek_v4.modeling_deepseek_v4 import (
    DeepseekV4PreTrainedModel,
)

from llmcompressor.modeling.restructures.moe.context import moe_calibration_context
from llmcompressor.modeling.restructures.moe.conversion_mappings import (
    ARCH_TO_IMPORT_PATHS,
)
from llmcompressor.modeling.restructures.moe.helpers import (
    FusedExpertsProtocol,
    MoEConfig,
    _getattr_fallbacks,
    import_or_none,
)
from llmcompressor.modeling.restructures.moe.linearize import (
    linearize_moe,
    load_quantizable_moe,
)
from tests.testing_utils import requires_gpu

NUM_TEST_TOKENS = 64
MODEL_MSE = 1e-2
MODULE_MSE = 1e-8


@pytest.fixture(autouse=True)
def _collect_cyclic_garbage():
    """Collect reference cycles left by completed tests.

    Offloaded modules wrap ``forward`` with a bound method, so their module graph
    contains reference cycles. Reference counting alone cannot free those tensors,
    and several GB can stay alive between tests on small GPUs. Collecting only
    generations 0 and 1 reclaims the cycles created by the test without scanning
    the whole heap.
    """
    yield
    if torch.accelerator.is_available():
        gc.collect(1)


CONFIG_OVERRIDES = {
    # Default configs for several MoE families allocate multi-gigabyte expert
    # tensors, which cannot fit on consumer GPUs. Reduce width and expert count
    # for every family so each case stays small on its own.
    "minimax_m2": {
        "hidden_size": 512,
        "intermediate_size": 256,
        "num_local_experts": 8,
        "num_experts_per_tok": 2,
    },
    "glm4_moe": {
        "hidden_size": 256,
        "moe_intermediate_size": 256,
        "n_routed_experts": 8,
        "num_experts_per_tok": 2,
    },
    "minimax": {
        "hidden_size": 256,
        "intermediate_size": 256,
        "num_local_experts": 8,
        "num_experts_per_tok": 2,
    },
    "mixtral": {
        "hidden_size": 256,
        "intermediate_size": 256,
        "num_local_experts": 8,
        "num_experts_per_tok": 2,
    },
    "phimoe": {
        "hidden_size": 256,
        "intermediate_size": 256,
        "num_local_experts": 8,
        "num_experts_per_tok": 2,
    },
    "qwen3_next": {
        "hidden_size": 256,
        "moe_intermediate_size": 256,
        "num_experts": 8,
        "num_experts_per_tok": 2,
        "shared_expert_intermediate_size": 256,
    },
    "deepseek_ocr2": {
        "hidden_size": 256,
        "moe_intermediate_size": 256,
        "n_routed_experts": 8,
        "num_experts_per_tok": 2,
    },
    "granitemoe": {
        "hidden_size": 256,
        "intermediate_size": 256,
        "num_local_experts": 8,
        "num_experts_per_tok": 2,
    },
    "flex_olmo": {
        "hidden_size": 256,
        "intermediate_size": 256,
        "num_experts": 8,
        "num_experts_per_tok": 2,
    },
    "laguna": {
        "hidden_size": 256,
        "moe_intermediate_size": 256,
        "num_experts": 8,
        "num_experts_per_tok": 2,
        "shared_expert_intermediate_size": 256,
    },
    "olmoe": {
        "hidden_size": 256,
        "intermediate_size": 256,
        "num_experts": 8,
        "num_experts_per_tok": 2,
    },
    "exaone_moe": {
        "hidden_size": 256,
        "moe_intermediate_size": 256,
        "num_experts": 8,
        "num_experts_per_tok": 2,
    },
    "qwen3_5_moe": {
        "hidden_size": 256,
        "moe_intermediate_size": 256,
        "num_experts": 8,
        "num_experts_per_tok": 2,
        "shared_expert_intermediate_size": 256,
    },
    "afmoe": {
        "hidden_size": 256,
        "moe_intermediate_size": 256,
        "num_experts": 8,
        "num_experts_per_tok": 2,
    },
    "glm4_moe_lite": {
        "hidden_size": 256,
        "moe_intermediate_size": 256,
        "n_routed_experts": 8,
        "num_experts_per_tok": 2,
    },
    "qwen2_moe": {
        "hidden_size": 256,
        "moe_intermediate_size": 256,
        "num_experts": 8,
        "num_experts_per_tok": 2,
    },
    "qwen3_moe": {
        "hidden_size": 256,
        "moe_intermediate_size": 256,
        "num_local_experts": 8,
        "num_experts_per_tok": 2,
    },
    "qwen3_vl_moe": {
        "hidden_size": 256,
        "moe_intermediate_size": 256,
        "num_local_experts": 8,
        "num_experts_per_tok": 2,
    },
    "deepseek_v3": {
        "hidden_size": 256,
        "moe_intermediate_size": 256,
        "n_routed_experts": 8,
        "num_experts_per_tok": 2,
    },
    "cohere2_moe": {"hidden_size": 256, "intermediate_size": 256},
    "gemma4": {
        "hidden_size": 256,
        "num_experts": 16,
        "top_k_experts": 4,
        "moe_intermediate_size": 256,
    },
    "glm5_next": {
        "hidden_size": 256,
        "moe_intermediate_size": 256,
        "n_routed_experts": 16,
    },
    "glm_moe_dsa": {
        "hidden_size": 256,
        "moe_intermediate_size": 256,
        "n_routed_experts": 8,
        "num_experts_per_tok": 2,
    },
    "hy_v3": {"hidden_size": 256, "moe_intermediate_size": 256, "num_experts": 16},
    "jamba": {"hidden_size": 256, "intermediate_size": 256, "num_experts": 16},
    "lfm2_moe": {
        "hidden_size": 256,
        "moe_intermediate_size": 256,
        "num_experts": 8,
        "num_experts_per_tok": 2,
    },
    "mellum": {
        "hidden_size": 256,
        "moe_intermediate_size": 256,
        "num_local_experts": 8,
        "num_experts_per_tok": 2,
    },
    "openai_privacy_filter": {
        "hidden_size": 256,
        "intermediate_size": 256,
        "num_local_experts": 8,
        "num_experts_per_tok": 2,
    },
    "nemotron_h": {"hidden_size": 32, "moe_intermediate_size": 64},
    "deepseek_v4": {
        "hidden_size": 512,
        "moe_intermediate_size": 64,
        "n_routed_experts": 16,
    },
    "kimi_k3": {
        "hidden_size": 256,
        # latent MoE: experts run at a narrower width than the model hidden
        # size, like the real checkpoint (7168 -> 3584)
        "routed_expert_hidden_size": 192,
        "moe_intermediate_size": 128,
        "num_experts": 8,
        "num_experts_per_token": 2,
        # real Kimi-K3 activation, which is registered in ACT2FN as a class
        "hidden_act": "situ",
        "activation_situ_beta": 4.0,
        "activation_situ_linear_beta": 25.0,
    },
}


@pytest.fixture
def patch_deepseek_fp32_modules():
    """
    Monkey patch to force DeepseekV4 models to load in bfloat16.

    BUG: norms should be loaded in float32, but usually aren't due to the base
    model having a quant_config which overrides this. Loading in float32 actually
    breaks the model definition (it expects bfloat16). Let's force load in bfloat16.
    # Fixed upstream by: https://github.com/huggingface/transformers/pull/47486
    """
    with patch_attr(DeepseekV4PreTrainedModel, "_keep_in_fp32_modules_strict", set()):
        yield


@torch.no_grad()
@requires_gpu
@pytest.mark.parametrize(
    "model_stub,exp_keys",
    [
        (
            "inference-optimization/DSV4-tiny-empty",
            [
                "model.layers.0.ffn.experts.2.w3.weight",
                "model.layers.1.ffn.experts.0.w1.weight",
                "model.layers.2.ffn.experts.1.w2.weight",
            ],
        ),
        (
            "inference-optimization/Qwen3-1.6B-A0.9B",
            [
                "model.layers.0.mlp.experts.2.up_proj.weight",
                "model.layers.1.mlp.experts.0.gate_proj.weight",
                "model.layers.2.mlp.experts.1.down_proj.weight",
            ],
        ),
        (
            "inference-optimization/GLM-5.2-0.8B-A0.8B",
            [
                "model.layers.2.mlp.experts.2.up_proj.weight",
                "model.layers.3.mlp.experts.0.gate_proj.weight",
                "model.layers.4.mlp.experts.1.down_proj.weight",
            ],
        ),
        (
            "inference-optimization/NemotronH-0.3B-A0.3B",
            [
                "backbone.layers.1.mixer.experts.2.up_proj.weight",
                "backbone.layers.1.mixer.experts.2.down_proj.weight",
                "backbone.layers.4.mixer.experts.2.up_proj.weight",
                "backbone.layers.4.mixer.experts.2.down_proj.weight",
            ],
        ),
    ],
)
def test_load_quantizable_moe(
    model_stub, exp_keys, tmp_path, patch_deepseek_fp32_modules
):
    try:
        AutoConfig.from_pretrained(model_stub)
    except StrictDataclassError:
        pytest.skip("Could not import model, please upgrade your transformers version")

    input_ids = torch.randint(1024, size=(1, NUM_TEST_TOKENS), device="cuda")
    model = AutoModelForCausalLM.from_pretrained(model_stub, device_map="cuda")
    true_outputs = model(input_ids=input_ids).logits
    del model

    with load_quantizable_moe():
        model2 = AutoModelForCausalLM.from_pretrained(model_stub, device_map="cuda")

    select_exp_outputs = model2(input_ids=input_ids).logits

    with moe_calibration_context():
        all_exp_outputs = model2(input_ids=input_ids).logits

    assert torch.any(true_outputs != 0), "Bad test setup, output is all zeros"
    assert torch.nn.functional.mse_loss(true_outputs, select_exp_outputs) < MODEL_MSE
    assert torch.nn.functional.mse_loss(true_outputs, all_exp_outputs) < MODEL_MSE

    save_dir = tmp_path / "save_path"
    os.mkdir(save_dir)
    model2.save_pretrained(save_dir)
    assert_keys_exist(save_dir, exp_keys)


def assert_keys_exist(model_path: Path, keys: list[str]):
    """
    Utility to check that expected expert keys exist in a saved model.

    Args:
        model_path: Path to the saved model directory
        keys: List of key patterns to check for
    """
    safetensor_files = list(model_path.glob("*.safetensors"))
    all_keys = set()
    keys = set(keys)

    for st_file in safetensor_files:
        with safe_open(st_file, framework="pt", device="cpu") as f:
            all_keys.update(f.keys())

    assert keys <= all_keys, all_keys


class DummyModel(torch.nn.Module):
    def __init__(self, module, config):
        super().__init__()
        self.config = config
        self.module = module

    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)


@torch.no_grad()
@requires_gpu
@pytest.mark.parametrize(
    "model_type", list(ARCH_TO_IMPORT_PATHS.keys() - {"llama4", "gpt_oss"})
)
def test_linearize_moe(model_type):
    config_path, experts_path = ARCH_TO_IMPORT_PATHS[model_type]
    config_cls = import_or_none(config_path)
    experts_cls = import_or_none(experts_path)

    if config_cls is None or experts_cls is None:
        pytest.skip(
            f"Could not import {model_type}, please upgrade your transformers version"
        )

    with torch.device("cuda"):
        config = config_cls(**CONFIG_OVERRIDES.get(model_type, {}))
        experts = experts_cls(config)
        assert isinstance(experts, FusedExpertsProtocol)

        up_proj = _getattr_fallbacks(experts, ["gate_up_proj", "up_proj"])
        up_proj_bias = _getattr_fallbacks(
            experts, ["gate_up_proj_bias", "up_proj_bias"], None
        )
        down_proj = experts.down_proj
        down_proj_bias = getattr(experts, "down_proj_bias", None)
        init.normal_(up_proj, mean=0.0, std=config.initializer_range)
        init.normal_(down_proj, mean=0.0, std=config.initializer_range)
        if up_proj_bias is not None:
            init.normal_(up_proj_bias, mean=0.0, std=config.initializer_range)
        if down_proj_bias is not None:
            init.normal_(down_proj_bias, mean=0.0, std=config.initializer_range)

        mock_model = DummyModel(experts, config)
        linearize_moe(mock_model)
        assert mock_model.module is not experts

        moe_config = MoEConfig.from_config(config)
        hidden_states = torch.randn(
            NUM_TEST_TOKENS, moe_config.hidden_dim, dtype=moe_config.dtype
        )
        top_k_index = torch.randint(
            0,
            moe_config.num_experts,
            size=(NUM_TEST_TOKENS, moe_config.num_experts_per_tok),
        )
        top_k_weights = torch.randn(
            NUM_TEST_TOKENS, moe_config.num_experts_per_tok, dtype=moe_config.dtype
        )
        true_outputs = experts(hidden_states, top_k_index, top_k_weights)
        outputs = mock_model(hidden_states, top_k_index, top_k_weights)
        with moe_calibration_context():
            calib_outputs = mock_model(hidden_states, top_k_index, top_k_weights)

        assert torch.any(true_outputs != 0), "Bad test setup, output is all zeros"
        assert torch.nn.functional.mse_loss(outputs, true_outputs) < MODULE_MSE
        assert torch.nn.functional.mse_loss(calib_outputs, true_outputs) < MODULE_MSE


def test_linearize_moe_gpt_oss():
    from transformers.models.gpt_oss.configuration_gpt_oss import GptOssConfig
    from transformers.models.gpt_oss.modeling_gpt_oss import GptOssExperts

    config = GptOssConfig(
        hidden_size=64,
        intermediate_size=32,
        num_local_experts=4,
        num_experts_per_tok=2,
    )
    experts = GptOssExperts(config)
    init.normal_(experts.gate_up_proj, mean=0.0, std=config.initializer_range)
    init.normal_(experts.gate_up_proj_bias, mean=0.0, std=config.initializer_range)
    init.normal_(experts.down_proj, mean=0.0, std=config.initializer_range)
    init.normal_(experts.down_proj_bias, mean=0.0, std=config.initializer_range)
    gate_up_proj = experts.gate_up_proj.clone()
    gate_up_proj_bias = experts.gate_up_proj_bias.clone()

    mock_model = DummyModel(experts, config)
    linearize_moe(mock_model)
    assert mock_model.module is not experts

    # gate and up are interleaved along the last dim, not concatenated
    for index in range(config.num_local_experts):
        expert = mock_model.module[index]
        assert torch.equal(expert.gate_proj.weight, gate_up_proj[index][:, 0::2].T)
        assert torch.equal(expert.up_proj.weight, gate_up_proj[index][:, 1::2].T)
        assert torch.equal(expert.gate_proj.bias, gate_up_proj_bias[index][0::2])
        assert torch.equal(expert.up_proj.bias, gate_up_proj_bias[index][1::2])

    moe_config = MoEConfig.from_config(config)
    hidden_states = torch.randn(
        NUM_TEST_TOKENS, moe_config.hidden_dim, dtype=moe_config.dtype
    )
    top_k_index = torch.randint(
        0,
        moe_config.num_experts,
        size=(NUM_TEST_TOKENS, moe_config.num_experts_per_tok),
    )
    top_k_weights = torch.randn(
        NUM_TEST_TOKENS, moe_config.num_experts_per_tok, dtype=moe_config.dtype
    )
    true_outputs = experts(hidden_states, top_k_index, top_k_weights)
    outputs = mock_model(hidden_states, top_k_index, top_k_weights)

    assert torch.any(true_outputs != 0), "Bad test setup, output is all zeros"
    assert torch.nn.functional.mse_loss(outputs, true_outputs) < MODULE_MSE


def test_linearize_moe_llama4():
    from transformers.models.llama4.configuration_llama4 import (
        Llama4Config,
        Llama4TextConfig,
    )
    from transformers.models.llama4.modeling_llama4 import Llama4TextExperts

    text_config = Llama4TextConfig(hidden_size=512, intermediate_size=1024)
    config = Llama4Config(text_config=text_config)
    experts = Llama4TextExperts(config.text_config)
    init.normal_(experts.gate_up_proj, mean=0.0, std=text_config.initializer_range)
    init.normal_(experts.down_proj, mean=0.0, std=text_config.initializer_range)

    mock_model = DummyModel(experts, config)
    linearize_moe(mock_model)
    assert mock_model.module is not experts

    moe_config = MoEConfig.from_config(text_config)
    hidden_states = torch.randn(
        NUM_TEST_TOKENS, moe_config.hidden_dim, dtype=moe_config.dtype
    )
    true_outputs = experts(hidden_states)
    outputs = mock_model(hidden_states)
    with moe_calibration_context():
        calib_outputs = mock_model(hidden_states)

    assert torch.any(true_outputs != 0), "Bad test setup, output is all zeros"
    assert torch.nn.functional.mse_loss(outputs, true_outputs) < MODULE_MSE
    assert torch.nn.functional.mse_loss(calib_outputs, true_outputs) < MODULE_MSE
