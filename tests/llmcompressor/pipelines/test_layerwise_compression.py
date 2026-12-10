"""Exercise layerwise packing through calibration and checkpoint saving."""

import json
from unittest.mock import Mock, patch

import pytest
import torch
from compressed_tensors import ModelCompressor
from compressed_tensors.quantization import QuantizationStatus
from safetensors.torch import load_file
from torch.utils.data import DataLoader
from transformers import LlamaConfig, LlamaForCausalLM

from llmcompressor import oneshot
from llmcompressor.modifiers.gptq import GPTQModifier
from llmcompressor.modifiers.quantization import QuantizationModifier
from llmcompressor.modifiers.transform.smoothquant import SmoothQuantModifier


@pytest.fixture
def calibration_model(tmp_path):
    torch.manual_seed(42)
    config = LlamaConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
        attn_implementation="eager",
    )
    source = tmp_path / "source"
    config.save_pretrained(source)
    config.name_or_path = str(source)
    model = LlamaForCausalLM(config).eval()
    data = DataLoader(
        [{"input_ids": torch.randint(0, 32, (1, 8))} for _ in range(2)],
        batch_size=None,
    )
    return model, data


def test_oneshot_compresses_by_default(calibration_model):
    model, data = calibration_model
    oneshot(
        model=model,
        processor=Mock(),
        dataset=data,
        recipe=GPTQModifier(scheme="W8A8", ignore=["lm_head"]),
        sequential_targets=["LlamaDecoderLayer"],
        stage_weights_in_pinned_memory=False,
    )

    projection = model.model.layers[0].self_attn.q_proj
    assert projection.quantization_status == QuantizationStatus.COMPRESSED
    assert projection.weight.dtype == torch.int8
    assert model.ct_decompress_hook.id in model._forward_pre_hooks


@pytest.mark.parametrize("independent", [False, True])
@pytest.mark.parametrize("save_compressed", [False, True])
@pytest.mark.parametrize("layerwise_compression", [False, True])
def test_layerwise_compression_saves_calibrated_weights(
    tmp_path, calibration_model, independent, save_compressed, layerwise_compression
):
    model, data = calibration_model
    recipe = [SmoothQuantModifier()] if independent else []
    recipe.append(GPTQModifier(scheme="W8A8", ignore=["lm_head"]))
    output = tmp_path / "checkpoint"
    decompress = ModelCompressor.decompress_model
    with patch.object(
        ModelCompressor, "decompress_model", autospec=True, side_effect=decompress
    ) as decompression:
        oneshot(
            model=model,
            processor=Mock(),
            dataset=data,
            recipe=recipe,
            output_dir=str(output),
            save_compressed=save_compressed,
            layerwise_compression=layerwise_compression,
            sequential_targets=["LlamaDecoderLayer"],
            stage_weights_in_pinned_memory=False,
        )
    assert decompression.call_count == int(
        layerwise_compression and not save_compressed
    )

    saved = load_file(output / "model.safetensors")
    quantization = json.loads((output / "config.json").read_text())[
        "quantization_config"
    ]
    expected_dtype = torch.int8 if save_compressed else torch.float32
    assert saved["model.layers.0.self_attn.q_proj.weight"].dtype == expected_dtype
    assert not any(name.endswith("weight_shape") for name in saved)
    assert quantization["format"] == ("int-quantized" if save_compressed else "dense")
    assert all(not hasattr(module, "weight_observer") for module in model.modules())
    if not save_compressed:
        assert all(
            getattr(module, "quantization_status", None)
            != QuantizationStatus.COMPRESSED
            for module in model.modules()
        )


@pytest.mark.parametrize("pipeline", ["sequential", "basic", "datafree", "independent"])
@pytest.mark.parametrize("layerwise_compression", [False, True])
def test_returned_model_decompresses_and_can_be_saved_again(
    tmp_path, calibration_model, pipeline, layerwise_compression
):
    model, data = calibration_model
    quantizer = QuantizationModifier if pipeline == "datafree" else GPTQModifier
    recipe = [SmoothQuantModifier()] if pipeline == "independent" else []
    recipe.append(quantizer(scheme="W8A8", ignore=["lm_head"]))
    oneshot(
        model=model,
        processor=Mock(),
        dataset=data,
        recipe=recipe,
        pipeline=pipeline,
        layerwise_compression=layerwise_compression,
        sequential_targets=["LlamaDecoderLayer"],
        stage_weights_in_pinned_memory=False,
    )
    projection = model.model.layers[0].self_attn.q_proj
    if layerwise_compression:
        assert projection.quantization_status == QuantizationStatus.COMPRESSED
        assert model.ct_decompress_hook.id in model._forward_pre_hooks
        assert len(model._forward_pre_hooks) == 1
    else:
        assert projection.quantization_status == QuantizationStatus.FROZEN
        assert not hasattr(model, "ct_decompress_hook")
        # An unpacked model must remain usable before its first save.
        with torch.no_grad():
            assert torch.isfinite(model(**next(iter(data))).logits).all()

    first = tmp_path / "first"
    compress = ModelCompressor.compress_model
    with patch.object(
        ModelCompressor, "compress_model", autospec=True, side_effect=compress
    ) as compression:
        model.save_pretrained(first)
    assert compression.call_count == int(not layerwise_compression)
    before = load_file(first / "model.safetensors")
    with torch.no_grad():
        output = model(**next(iter(data))).logits
        torch.testing.assert_close(model(**next(iter(data))).logits, output)
    assert projection.quantization_status == QuantizationStatus.DECOMPRESSED
    assert not hasattr(model, "ct_decompress_hook")

    second = tmp_path / "second"
    model.save_pretrained(second)
    torch.testing.assert_close(
        load_file(second / "model.safetensors"), before, rtol=0, atol=0
    )


def test_kv_cache_only_calibration_does_not_pack_weights(tmp_path, calibration_model):
    model, data = calibration_model
    expected = model.model.layers[0].self_attn.q_proj.weight.detach().clone()
    oneshot(
        model=model,
        processor=Mock(),
        dataset=data,
        recipe=QuantizationModifier(kv_cache_scheme={"num_bits": 8, "type": "float"}),
        pipeline="sequential",
        layerwise_compression=True,
        sequential_targets=["LlamaDecoderLayer"],
        stage_weights_in_pinned_memory=False,
    )
    torch.testing.assert_close(
        model.model.layers[0].self_attn.q_proj.weight.cpu(), expected
    )
    assert hasattr(model, "ct_decompress_hook")
    with torch.no_grad():
        assert torch.isfinite(model(**next(iter(data))).logits).all()
    assert not hasattr(model, "ct_decompress_hook")
    model.save_pretrained(tmp_path / "checkpoint")
    config = json.loads((tmp_path / "checkpoint/config.json").read_text())
    assert config["quantization_config"]["kv_cache_scheme"] is not None
    assert config["quantization_config"]["config_groups"] == {}
