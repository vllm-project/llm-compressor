"""Exercise layerwise packing through calibration and checkpoint saving."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import ANY, Mock, patch

import pytest
import torch
import torch.distributed as dist
from compressed_tensors import ModelCompressor, compress_module, decompress_module
from compressed_tensors.offload import as_single_threaded
from compressed_tensors.quantization import QuantizationStatus
from safetensors.torch import load_file
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, LlamaConfig, LlamaForCausalLM

from llmcompressor import oneshot
from llmcompressor.modifiers.gptq import GPTQModifier
from llmcompressor.modifiers.quantization import QuantizationModifier
from llmcompressor.modifiers.transform.awq import AWQModifier
from llmcompressor.modifiers.transform.smoothquant import SmoothQuantModifier
from llmcompressor.pipelines.sequential.helpers import compress_subgraph_modules
from tests.testing_utils import requires_gpu, torchrun


@pytest.fixture
def calibration_model(tmp_path, request):
    torch.manual_seed(42)
    hidden_size = getattr(request, "param", 16)
    config = LlamaConfig(
        vocab_size=32,
        hidden_size=hidden_size,
        intermediate_size=2 * hidden_size,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=hidden_size // 2,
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


def test_oneshot_compresses_by_default(tmp_path, calibration_model):
    model, data = calibration_model
    oneshot(
        model=model,
        processor=Mock(),
        dataset=data,
        recipe=GPTQModifier(scheme="W8A8", ignore=["lm_head"]),
        sequential_targets=["LlamaDecoderLayer"],
        stage_weights_in_pinned_memory=False,
        output_dir=str(tmp_path / "oneshot"),
    )

    projection = model.model.layers[0].self_attn.q_proj
    assert projection.quantization_status == QuantizationStatus.COMPRESSED
    assert projection.weight.dtype == torch.int8
    assert model.ct_decompress_hook.id in model._forward_pre_hooks


def test_oneshot_passes_save_options_to_transformers(tmp_path, calibration_model):
    model, _ = calibration_model
    output = tmp_path / "checkpoint"
    oneshot(
        model=model,
        processor=Mock(),
        recipe=[],
        output_dir=str(output),
        save_pretrained_kwargs={"max_shard_size": "1KB"},
    )

    index = json.loads((output / "model.safetensors.index.json").read_text())
    assert len(set(index["weight_map"].values())) > 1


@pytest.mark.parametrize("transform_cls", [None, SmoothQuantModifier, AWQModifier])
@pytest.mark.parametrize("save_compressed", [False, True])
@pytest.mark.parametrize("layerwise_compression", [False, True])
def test_layerwise_compression_saves_calibrated_weights(
    tmp_path, calibration_model, transform_cls, save_compressed, layerwise_compression
):
    model, data = calibration_model
    recipe = [transform_cls()] if transform_cls else []
    recipe.append(GPTQModifier(scheme="W8A8", ignore=["lm_head"]))
    output = tmp_path / "checkpoint"
    with patch(
        "compressed_tensors.compressors.model_compressors.model_compressor."
        "decompress_module",
        wraps=decompress_module,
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
    assert bool(decompression.call_count) == (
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
        output_dir=str(tmp_path / "oneshot"),
    )
    projection = model.model.layers[0].self_attn.q_proj
    # Saving at the end of oneshot packs weights even when calibration did not.
    assert projection.quantization_status == QuantizationStatus.COMPRESSED
    assert model.ct_decompress_hook.id in model._forward_pre_hooks
    assert len(model._forward_pre_hooks) == 1

    first = tmp_path / "first"
    compress = ModelCompressor.compress_model
    with patch.object(
        ModelCompressor, "compress_model", autospec=True, side_effect=compress
    ) as compression:
        model.save_pretrained(first)
    compression.assert_called_once_with(ANY, model, skip_compressed=True)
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

    dense = tmp_path / "dense"
    model.save_pretrained(dense, save_compressed=False)
    dense_weights = load_file(dense / "model.safetensors")
    assert (
        dense_weights["model.layers.0.self_attn.q_proj.weight"].dtype == torch.float32
    )

    repacked = tmp_path / "repacked"
    model.save_pretrained(repacked)
    torch.testing.assert_close(
        load_file(repacked / "model.safetensors"), before, rtol=0, atol=0
    )


@pytest.mark.parametrize("kind", ["kv_cache", "activation", "none"])
@pytest.mark.parametrize("layerwise_compression", [False, True])
def test_calibration_without_weight_quantization(
    tmp_path, calibration_model, kind, layerwise_compression
):
    model, data = calibration_model
    expected = model.model.layers[0].self_attn.q_proj.weight.detach().clone()
    if kind == "kv_cache":
        recipe = QuantizationModifier(kv_cache_scheme={"num_bits": 8, "type": "float"})
    elif kind == "activation":
        recipe = QuantizationModifier(
            config_groups={
                "group_0": {
                    "targets": ["Linear"],
                    "input_activations": {
                        "num_bits": 8,
                        "type": "int",
                        "dynamic": True,
                    },
                }
            }
        )
    else:
        recipe = []
    oneshot(
        model=model,
        processor=Mock(),
        dataset=data,
        recipe=recipe,
        pipeline="sequential",
        layerwise_compression=layerwise_compression,
        sequential_targets=["LlamaDecoderLayer"],
        stage_weights_in_pinned_memory=False,
        output_dir=str(tmp_path / "oneshot"),
    )
    torch.testing.assert_close(
        model.model.layers[0].self_attn.q_proj.weight.cpu(), expected
    )
    # Saving installs the decompression hook even without layerwise compression.
    assert hasattr(model, "ct_decompress_hook")
    with torch.no_grad():
        assert torch.isfinite(model(**next(iter(data))).logits).all()
    assert not hasattr(model, "ct_decompress_hook")
    model.save_pretrained(tmp_path / "checkpoint")
    config = json.loads((tmp_path / "checkpoint/config.json").read_text())
    if kind == "kv_cache":
        assert config["quantization_config"]["kv_cache_scheme"] is not None
        assert config["quantization_config"]["config_groups"] == {}
    elif kind == "activation":
        assert all(
            group["weights"] is None
            for group in config["quantization_config"]["config_groups"].values()
        )
    else:
        assert not config.get("quantization_config")


@pytest.mark.parametrize("calibration_model", [128], indirect=True)
@pytest.mark.parametrize(
    "scheme,format,packed_dtype",
    [
        ("W4A16", "pack-quantized", torch.int32),
        ("FP8_DYNAMIC", "float-quantized", torch.float8_e4m3fn),
        ("NVFP4A16", "nvfp4-pack-quantized", torch.uint8),
        ("MXFP4A16", "mxfp4-pack-quantized", torch.uint8),
    ],
)
@pytest.mark.parametrize("save_compressed", [False, True])
@pytest.mark.parametrize("layerwise_compression", [False, True])
def test_checkpoint_roundtrip(
    tmp_path,
    calibration_model,
    scheme,
    format,
    packed_dtype,
    save_compressed,
    layerwise_compression,
):
    model, data = calibration_model
    model = model.to(torch.bfloat16)
    oneshot(
        model=model,
        processor=Mock(),
        recipe=QuantizationModifier(
            scheme=scheme, ignore=["lm_head"], weight_observer="memoryless_minmax"
        ),
        layerwise_compression=layerwise_compression,
        output_dir=str(tmp_path / "oneshot"),
    )

    checkpoint = tmp_path / "checkpoint"
    model.save_pretrained(checkpoint, save_compressed=save_compressed)
    config = json.loads((checkpoint / "config.json").read_text())
    assert config["quantization_config"]["format"] == (
        format if save_compressed else "dense"
    )
    weights = load_file(checkpoint / "model.safetensors")
    prefix = "model.layers.0.self_attn.q_proj."
    if not save_compressed:
        assert weights[prefix + "weight"].dtype == torch.bfloat16
        assert prefix + "weight_packed" not in weights
        assert prefix + "weight_shape" not in weights
    elif scheme == "FP8_DYNAMIC":
        assert weights[prefix + "weight"].dtype == packed_dtype
    else:
        assert weights[prefix + "weight_packed"].dtype == packed_dtype

    reloaded = AutoModelForCausalLM.from_pretrained(checkpoint, dtype="auto")
    with torch.no_grad():
        inputs = next(iter(data))
        assert torch.isfinite(model(**inputs).logits).all()
        assert torch.isfinite(reloaded(**inputs).logits).all()
    torch.testing.assert_close(
        reloaded.model.layers[0].self_attn.q_proj.weight.cpu(),
        model.model.layers[0].self_attn.q_proj.weight.cpu(),
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize("calibration_model", [128], indirect=True)
def test_compression_skips_packed_and_duplicate_modules(tmp_path, calibration_model):
    model, _ = calibration_model
    oneshot(
        model=model,
        processor=Mock(),
        recipe=QuantizationModifier(
            scheme="W4A16", ignore=["lm_head"], weight_observer="memoryless_minmax"
        ),
        layerwise_compression=False,
        save_compressed=False,
        output_dir=str(tmp_path / "oneshot"),
    )
    packed = model.model.layers[0].self_attn.q_proj
    unpacked = model.model.layers[0].self_attn.k_proj
    compress_module(packed)
    expected = packed.weight_packed.detach().cpu().clone()

    compress_subgraph_modules(
        {"packed": packed, "unpacked": unpacked, "alias": unpacked}
    )

    torch.testing.assert_close(packed.weight_packed.cpu(), expected, rtol=0, atol=0)
    assert unpacked.quantization_status == QuantizationStatus.COMPRESSED
    assert unpacked.weight_packed.dtype == torch.int32


@pytest.mark.parametrize("layerwise_compression", [False, True])
@pytest.mark.parametrize("calibration_model", [128], indirect=True)
@pytest.mark.parametrize(
    "scheme,format,dtype",
    [
        ("W8A8", "dense", torch.float32),
        ("W4A16", "dense", torch.float32),
        ("W4A16", "naive-quantized", torch.int8),
    ],
)
def test_save_format_override(
    tmp_path, calibration_model, layerwise_compression, scheme, format, dtype
):
    model, data = calibration_model
    oneshot(
        model=model,
        processor=Mock(),
        recipe=QuantizationModifier(
            scheme=scheme, ignore=["lm_head"], weight_observer="memoryless_minmax"
        ),
        layerwise_compression=layerwise_compression,
        output_dir=str(tmp_path / "oneshot"),
    )

    checkpoint = tmp_path / "checkpoint"
    model.save_pretrained(checkpoint, quantization_format=format)

    weights = load_file(checkpoint / "model.safetensors")
    assert weights["model.layers.0.self_attn.q_proj.weight"].dtype == dtype
    assert "model.layers.0.self_attn.q_proj.weight_packed" not in weights
    assert "model.layers.0.self_attn.q_proj.weight_shape" not in weights
    config = json.loads((checkpoint / "config.json").read_text())
    assert config["quantization_config"]["format"] == format
    reloaded = AutoModelForCausalLM.from_pretrained(checkpoint)
    with torch.no_grad():
        inputs = next(iter(data))
        assert torch.isfinite(model(**inputs).logits).all()
        assert torch.isfinite(reloaded(**inputs).logits).all()
    torch.testing.assert_close(
        reloaded.model.layers[0].self_attn.q_proj.weight.cpu(),
        model.model.layers[0].self_attn.q_proj.weight.cpu(),
    )


@pytest.mark.multi_gpu
@pytest.mark.parametrize("calibration_model", [128], indirect=True)
@requires_gpu(2)
@torchrun(world_size=2, init_dist=True)
def test_distributed_checkpoint_roundtrip(tmp_path, calibration_model):
    try:
        model, data = calibration_model
        oneshot(
            model=model,
            processor=Mock(),
            recipe=QuantizationModifier(
                scheme="W4A16", ignore=["lm_head"], weight_observer="memoryless_minmax"
            ),
            layerwise_compression=True,
            output_dir=str(tmp_path / "oneshot"),
        )
        # Remove shared checkpoints before either rank's file-leak check runs.
        with TemporaryDirectory(dir=tmp_path) as local_directory:
            paths = [local_directory]
            dist.broadcast_object_list(paths, src=0)
            directory = Path(paths[0])
            packed, dense, repacked = [
                directory / name for name in ("packed", "dense", "repacked")
            ]
            model.save_pretrained(packed)
            model.save_pretrained(dense, save_compressed=False)
            model.save_pretrained(repacked)
            if dist.get_rank() == 0:
                torch.testing.assert_close(
                    load_file(packed / "model.safetensors"),
                    load_file(repacked / "model.safetensors"),
                    rtol=0,
                    atol=0,
                )
                # Check that loading and inference don't require the other rank.
                with as_single_threaded():
                    reloaded = AutoModelForCausalLM.from_pretrained(dense)
                    with torch.no_grad():
                        assert torch.isfinite(reloaded(**next(iter(data))).logits).all()
        dist.barrier()
    finally:
        dist.destroy_process_group()
