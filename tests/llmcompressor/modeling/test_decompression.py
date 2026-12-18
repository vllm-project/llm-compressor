import copy
from unittest.mock import Mock

import pytest
import torch
from compressed_tensors.compressors import compress_module, decompress_module
from compressed_tensors.offload import offload_module, set_onload_device
from compressed_tensors.quantization import (
    QuantizationArgs,
    QuantizationScheme,
    QuantizationStatus,
    initialize_module_for_quantization,
    preset_name_to_scheme,
)
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, LlamaConfig, Qwen3MoeConfig
from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeExperts

from llmcompressor import oneshot
from llmcompressor.core import State
from llmcompressor.modeling.restructures import RestructureHandler
from llmcompressor.modeling.restructures.decompression import DecompressionRestructure
from llmcompressor.modeling.restructures.moe.linear_experts import LinearExperts2D
from llmcompressor.modeling.restructures.moe.linearize import linearize_moe
from llmcompressor.modeling.restructures.offload import (
    onload_and_restructure_modules,
)
from llmcompressor.modifiers.gptq import GPTQModifier
from llmcompressor.modifiers.quantization import QuantizationModifier
from llmcompressor.utils.helpers import DisableQuantization


def _compress(layer, compression_format="pack-quantized"):
    scheme = QuantizationScheme(
        targets=["Linear"],
        format=compression_format,
        weights=QuantizationArgs(
            num_bits=4 if compression_format == "pack-quantized" else 8,
            strategy="channel",
        ),
    )
    initialize_module_for_quantization(layer, scheme)
    with torch.no_grad():
        layer.weight_scale.fill_(0.0625)
        layer.weight_zero_point.zero_()
    layer.quantization_status = QuantizationStatus.FROZEN
    compress_module(layer)


@pytest.mark.parametrize("already_decompressed", [False, True])
def test_disabled_decompression_preserves_checkpoint_state(already_decompressed):
    model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 4))
    _compress(model[1])
    if already_decompressed:
        decompress_module(model[1], leave_decompressed=True)
    handler = RestructureHandler(model)
    handler.convert_model_to_meta()
    source = handler.mapping[model[1]]["source"]
    scheme = model[1].quantization_scheme
    parameters = dict(model[1].named_parameters())

    handler.apply_restructuring()

    assert all(parameter.is_meta for parameter in model.parameters())
    assert all(not parameter.is_meta for parameter in source.parameters())
    assert model[1].quantization_status == source.quantization_status
    assert model[1].quantization_scheme is scheme
    assert all(
        model[1].get_parameter(name) is tensor for name, tensor in parameters.items()
    )


@pytest.mark.parametrize("offload_device", ["cpu", "disk"])
@pytest.mark.parametrize("already_decompressed", [False, True])
def test_mxfp4_decompression_discards_checkpoint_qparams(
    tmp_path, offload_device, already_decompressed
):
    model = torch.nn.Sequential(
        torch.nn.Linear(64, 8, bias=False), torch.nn.Linear(64, 8, bias=False)
    )
    weights = []
    for layer in model:
        initialize_module_for_quantization(
            layer, preset_name_to_scheme("MXFP4A16", targets=["Linear"])
        )
        with torch.no_grad():
            layer.weight_scale.fill_(0.0625)
        layer.quantization_status = QuantizationStatus.FROZEN
        compress_module(layer)
        reference = copy.deepcopy(layer)
        decompress_module(reference, leave_decompressed=False)
        weights.append(reference.weight.detach().clone())
        if already_decompressed:
            decompress_module(layer)
    for layer in model:
        offload_module(
            layer,
            onload_device="cpu",
            offload_device=offload_device,
            **({"offload_dir": tmp_path} if offload_device == "disk" else {}),
        )
    handler = RestructureHandler(model, layerwise_decompression=True)
    handler.convert_model_to_meta()
    handler.apply_restructuring()
    scheme = preset_name_to_scheme("NVFP4", targets=["0"])
    initialize_module_for_quantization(model[0], scheme)
    qparams = {
        name: tensor for name, tensor in model[0].named_parameters() if name != "weight"
    }

    onload_and_restructure_modules(
        dict(model.named_modules()), handler, torch.device("cpu")
    )

    for layer, expected in zip(model, weights):
        torch.testing.assert_close(layer.weight, expected, rtol=0, atol=0)
    assert model[0].quantization_scheme is scheme
    assert model[0].quantization_status == QuantizationStatus.INITIALIZED
    assert model[0].weight_scale.shape == (8, 4)
    for name, placeholder in qparams.items():
        assert model[0].get_parameter(name) is placeholder
        torch.testing.assert_close(
            placeholder.float(),
            torch.full_like(placeholder.float(), 1 if name.endswith("_scale") else 0),
        )
    assert not hasattr(model[1], "quantization_scheme")
    assert not hasattr(model[1], "quantization_status")
    assert not hasattr(model[1], "weight_scale")


@pytest.mark.parametrize("remaining_compressed_module", [False, True])
def test_upfront_linearization_decompression_is_independent_of_flag(
    remaining_compressed_module,
):
    model = torch.nn.Module()
    model.config = Qwen3MoeConfig(
        hidden_size=16,
        moe_intermediate_size=8,
        num_experts=2,
        num_experts_per_tok=1,
    )
    model.experts = Qwen3MoeExperts(model.config)
    model.experts.quantization_status = QuantizationStatus.DECOMPRESSED
    if remaining_compressed_module:
        model.other = torch.nn.Linear(16, 16)
        _compress(model.other)

    linearize_moe(model)
    assert not hasattr(model.experts, "quantization_status")
    handler = RestructureHandler(model)
    handler.convert_model_to_meta()
    handler.apply_restructuring()
    assert all(parameter.is_meta for parameter in model.parameters())
    if remaining_compressed_module:
        assert model.other.quantization_status == QuantizationStatus.COMPRESSED
        assert hasattr(model.other, "weight_packed")


@pytest.mark.parametrize("compression_format", ["pack-quantized", "int-quantized"])
@pytest.mark.parametrize("already_decompressed", [False, True])
@pytest.mark.parametrize("offload_device", ["cpu", "disk"])
def test_decompression_preserves_new_recipe_state(
    tmp_path, compression_format, already_decompressed, offload_device
):
    # Packing pads thirteen columns; meta restructuring must retain the exact shape.
    layer = torch.nn.Linear(13, 5)
    _compress(layer, compression_format)
    reference = copy.deepcopy(layer)
    decompress_module(reference, leave_decompressed=False)
    if already_decompressed:
        decompress_module(layer, leave_decompressed=True)
    offload_module(
        layer,
        onload_device="cpu",
        offload_device=offload_device,
        **({"offload_dir": tmp_path} if offload_device == "disk" else {}),
    )
    model = torch.nn.Sequential(layer)
    set_onload_device(model, torch.device("cpu"))
    handler = RestructureHandler(model, layerwise_decompression=True)
    handler.convert_model_to_meta()
    handler.apply_restructuring()
    assert model[0] is layer
    assert layer.weight.is_meta
    assert layer.weight.shape == (5, 13)
    assert not hasattr(layer, "quantization_scheme")
    modifier = QuantizationModifier(
        config_groups={
            "new": QuantizationScheme(
                targets=["Linear"],
                weights=QuantizationArgs(num_bits=8, strategy="channel"),
            )
        },
        weight_observer="memoryless_minmax",
    )
    state = State(model=model)
    modifier.on_initialize(state)
    modifier.on_calibration_start(state, None)
    scheme = layer.quantization_scheme
    assert (
        DecompressionRestructure().restructure_targets(model, handler.mapping) is model
    )
    assert layer.quantization_scheme is scheme
    observer = layer.weight_observer
    calls = []
    layer.register_forward_pre_hook(lambda *_: calls.append("target"))

    onload_and_restructure_modules({"0": layer}, handler, torch.device("cpu"))
    assert layer.quantization_scheme is scheme
    assert layer.weight_observer is observer
    torch.testing.assert_close(layer.weight, reference.weight, rtol=0, atol=0)
    torch.testing.assert_close(layer.bias, reference.bias, rtol=0, atol=0)
    inputs = torch.randn(2, 13)
    with DisableQuantization(model):
        torch.testing.assert_close(model(inputs), reference(inputs), rtol=0, atol=0)
    assert calls == ["target"]
    modifier.on_calibration_end(state, None)


@pytest.mark.parametrize(
    "modifier_class,pipeline",
    [
        (QuantizationModifier, "basic"),
        (QuantizationModifier, "datafree"),
        (QuantizationModifier, "sequential"),
        (GPTQModifier, "sequential"),
    ],
)
def test_oneshot_recalibrates_packed_inputs_with_decompression_enabled(
    tmp_path, modifier_class, pipeline
):
    config = LlamaConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
    )
    config.save_pretrained(tmp_path)
    model = AutoModelForCausalLM.from_config(config, attn_implementation="eager")
    model.config.name_or_path = str(tmp_path)
    for layer in model.modules():
        if isinstance(layer, torch.nn.Linear):
            _compress(layer)
    reference = copy.deepcopy(model)
    reference.apply(DecompressionRestructure._decompress)
    batches = [
        {"input_ids": torch.tensor([[1, 2, 3, 4]])},
        {"input_ids": torch.tensor([[5, 6, 7, 8]])},
    ]
    for index, candidate in enumerate((reference, model)):
        recipe = modifier_class(
            config_groups={
                "new": QuantizationScheme(
                    targets=["Linear"],
                    weights=QuantizationArgs(num_bits=8, strategy="channel"),
                )
            },
            ignore=["lm_head"],
            weight_observer="memoryless_minmax",
        )
        oneshot(
            model=candidate,
            processor=Mock(),
            recipe=recipe,
            dataset=None
            if pipeline == "datafree"
            else DataLoader(batches, batch_size=None),
            pipeline=pipeline,
            sequential_targets=["LlamaDecoderLayer"],
            layerwise_decompression=True,
            layerwise_compression=True,
            output_dir=str(tmp_path / f"oneshot-{index}"),
        )
        assert all(not tensor.is_meta for tensor in candidate.state_dict().values())
    torch.testing.assert_close(
        model.state_dict(), reference.state_dict(), rtol=0, atol=0
    )


@pytest.mark.parametrize("layerwise_decompression", [False, True])
def test_decompression_flag_does_not_skip_model_validation(
    tmp_path, layerwise_decompression
):
    config = LlamaConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
    )
    config.quantization_config = {"quant_method": "gptq"}
    config.save_pretrained(tmp_path)
    model = AutoModelForCausalLM.from_config(config)
    model.config.name_or_path = str(tmp_path)
    with pytest.raises(ValueError, match="different format"):
        oneshot(
            model=model,
            processor=Mock(),
            recipe=[],
            layerwise_decompression=layerwise_decompression,
            output_dir=str(tmp_path / "oneshot"),
        )


@pytest.mark.parametrize("offload_device", ["cpu", "disk"])
def test_linearization_clears_decompressed_source_state(tmp_path, offload_device):
    config = Qwen3MoeConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        moe_intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
        num_experts=2,
        num_experts_per_tok=1,
        dtype="float32",
    )
    model = AutoModelForCausalLM.from_config(config, attn_implementation="eager")
    original = model.model.layers[0].mlp.experts
    original.quantization_status = QuantizationStatus.DECOMPRESSED
    reference = copy.deepcopy(model)
    linearize_moe(reference)
    expected = reference.model.layers[0].mlp.experts
    offload_module(
        original,
        onload_device="cpu",
        offload_device=offload_device,
        **({"offload_dir": tmp_path} if offload_device == "disk" else {}),
    )

    set_onload_device(model, torch.device("cpu"))
    handler = RestructureHandler(model)
    handler.convert_model_to_meta()
    handler.apply_restructuring()
    target = model.model.layers[0].mlp.experts
    assert isinstance(target, LinearExperts2D)
    assert original not in handler.mapping
    entry = handler.mapping[target]
    source = entry["source"]
    assert entry["restructures"] == [handler.restructures[0]]
    assert "source" in entry
    assert "gate_up_proj" in source._parameters
    assert source.quantization_status == QuantizationStatus.DECOMPRESSED

    modifier = QuantizationModifier(
        config_groups={
            "new": QuantizationScheme(
                targets=["Linear"],
                weights=QuantizationArgs(num_bits=8, strategy="channel"),
            )
        },
        weight_observer="memoryless_minmax",
    )
    state = State(model=model)
    modifier.on_initialize(state)
    modifier.on_calibration_start(state, None)
    projection = target[0].gate_proj
    observer = projection.weight_observer
    calls = []
    projection.register_forward_hook(lambda *_: calls.append("target"))
    modules = dict(target.named_modules(prefix="experts"))
    onload_and_restructure_modules(modules, handler, torch.device("cpu"))
    assert target[0].gate_proj is projection
    assert projection.weight_observer is observer
    assert all(not tensor.is_meta for tensor in target.parameters())
    for name, weight in expected.named_parameters():
        torch.testing.assert_close(target.get_parameter(name), weight, rtol=0, atol=0)
    inputs = torch.randn(4, 16)
    routing = torch.tensor([[0], [1], [0], [1]])
    routing_weights = torch.ones(4, 1)
    torch.testing.assert_close(
        target(inputs, routing, routing_weights),
        expected(inputs, routing, routing_weights),
        rtol=0,
        atol=0,
    )
    assert calls
    assert not source._parameters
    assert not hasattr(source, "quantization_status")
    assert target not in handler.mapping
