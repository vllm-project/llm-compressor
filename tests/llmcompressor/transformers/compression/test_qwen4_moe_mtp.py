"""Test the released Qwen4 MoE checkpoint layout through oneshot."""

import json
import re

import pytest
import torch
import transformers
from safetensors.torch import load_file, save_file

from llmcompressor import oneshot, reset_session
from llmcompressor.modifiers.quantization import QuantizationModifier
from llmcompressor.utils import load_context
from tests.testing_utils import match_target_names


@pytest.fixture
def model_cls():
    """Skip at setup so per-file CI collects a test instead of exiting with code 5."""
    module = pytest.importorskip("transformers.models.qwen4_moe.modeling_qwen4_moe")
    return module.Qwen4MoeForConditionalGeneration


@pytest.fixture
def checkpoint(tmp_path, model_cls):
    text_config = {
        "model_type": "qwen4_moe_text",
        "vocab_size": 64,
        "eos_token_id": 2,
        "hidden_size": 32,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_key_head_dim": 8,
        "linear_value_head_dim": 8,
        "num_experts": 2,
        "num_experts_per_tok": 1,
        "moe_intermediate_size": 8,
        "shared_expert_intermediate_size": 8,
        "hc_count": 4,
        "hc_lowrank": 8,
        "indexer_n_heads": 2,
        "indexer_kv_heads": 1,
        "indexer_head_dim": 8,
        "indexer_budget": 8,
        "indexer_compress_ratio": 2,
        "layer_types": ["linear_attention", "full_attention"],
        "mtp_num_hidden_layers": 1,
        "mtp_use_dedicated_embeddings": False,
        "mtp": {"num_hidden_layers": 1, "layer_types": ["full_attention"]},
    }
    config = {
        "model_type": "qwen4_moe",
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "text_config": text_config,
        "vision_config": {
            "depth": 1,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_heads": 4,
            "out_hidden_size": 32,
            "num_position_embeddings": 64,
        },
    }
    source = tmp_path / "source"
    source.mkdir()
    (source / "config.json").write_text(json.dumps(config))
    model = model_cls(transformers.Qwen4MoeConfig.from_pretrained(source)).to(
        torch.bfloat16
    )
    decoder = model.get_decoder()
    weights = model.state_dict()
    # The published MTP subtree reuses a QSA decoder and stores two separate
    # fusion projections, two pre-fusion norms and a terminal HC mixer.
    mtp = {
        f"mtp.layers.0.{name}": tensor.clone()
        for name, tensor in decoder.layers[-1].state_dict().items()
    }
    mtp.update(
        {
            f"mtp.hyper_connection_mixer.{name}": tensor.clone()
            for name, tensor in decoder.hyper_connection_mixer.state_dict().items()
        }
    )
    for name, shape in {
        "fc_hidden": (32, 32),
        "fc_embedding": (32, 32),
        "pre_fc_norm_embedding": (32,),
        "pre_fc_norm_hidden": (128,),
    }.items():
        mtp[f"mtp.{name}.weight"] = torch.randn(shape, dtype=torch.bfloat16)
    assert len(mtp) == 31
    save_file(weights | mtp, source / "model.safetensors", metadata={"format": "pt"})
    yield source, mtp
    reset_session()


def test_oneshot_exports_qwen4_moe_mtp(checkpoint, tmp_path, model_cls):
    source, expected = checkpoint
    destination = tmp_path / "quantized"
    prefix = (
        r"re:^(?:(?:model\.language_model|language_model\.model)\.layers\.\d+"
        r"|mtp\.layers\.\d+(?:\.mtp_block)?)\."
    )
    targets = [
        prefix + r"self_attn\.(?:q|k|v|o)_proj$",
        prefix + r"mlp\.(?:experts\.\d+|shared_expert)\.(?:gate|up|down)_proj$",
    ]
    with load_context(model_cls, load_mtp=True):
        model = model_cls.from_pretrained(
            source, dtype=torch.bfloat16, use_kernels=False
        )
    oneshot(
        model=model,
        recipe=QuantizationModifier(scheme="FP8_DYNAMIC", targets=targets),
        output_dir=str(destination),
    )

    saved = load_file(destination / "model.safetensors")
    experts = "mtp.layers.0.mlp.experts"
    gate_up = expected.pop(f"{experts}.gate_up_proj")
    down = expected.pop(f"{experts}.down_proj")
    for index in range(len(down)):
        gate, up = gate_up[index].chunk(2)
        expected[f"{experts}.{index}.gate_proj.weight"] = gate
        expected[f"{experts}.{index}.up_proj.weight"] = up
        expected[f"{experts}.{index}.down_proj.weight"] = down[index]
    quantized_names = {
        name
        for name in expected
        if any(re.fullmatch(t[3:], name.removesuffix(".weight")) for t in targets)
    }
    assert len(quantized_names) == 4 + 3 + 3 * len(down)
    scales = {
        name.removesuffix(".weight") + ".weight_scale" for name in quantized_names
    }
    assert {name for name in saved if "mtp" in name} == expected.keys() | scales
    for name, original in expected.items():
        if name in quantized_names:
            assert saved[name].dtype == torch.float8_e4m3fn
            scale = saved[name.removesuffix(".weight") + ".weight_scale"]
            assert scale.shape == (original.shape[0], 1)
            assert torch.isfinite(scale).all() and (scale > 0).all()
            reconstructed = saved[name].float() * scale.float()
            torch.testing.assert_close(
                reconstructed, original.float(), atol=1e-5, rtol=0.065
            )
        else:
            torch.testing.assert_close(saved[name], original, atol=0, rtol=0)
    assert (
        saved["model.language_model.layers.1.self_attn.q_proj.weight"].dtype
        == torch.float8_e4m3fn
    )
    assert saved["model.visual.patch_embed.proj.weight"].dtype == torch.bfloat16

    config = json.loads((destination / "config.json").read_text())
    (group,) = config["quantization_config"]["config_groups"].values()
    # Depending on the compressed-tensors version, config group targets are
    # saved either as the recipe wrote them or as the consolidated checkpoint
    # names of the quantized modules. Either way, the group must cover exactly
    # the modules quantized in this checkpoint, backbone and MTP decoder alike.
    quantized = {
        name.removesuffix(".weight_scale")
        for name in saved
        if name.endswith(".weight_scale")
    }
    modules = {
        name.removesuffix(".weight") for name in saved if name.endswith(".weight")
    } | quantized
    assert match_target_names(group["targets"], modules) == quantized
