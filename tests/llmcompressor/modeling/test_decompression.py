import copy

import pytest
import torch
from compressed_tensors.compressors import compress_module, decompress_module
from compressed_tensors.offload import offload_module, set_onload_device
from compressed_tensors.quantization import (
    QuantizationArgs,
    QuantizationScheme,
    QuantizationStatus,
    initialize_module_for_quantization,
)
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, LlamaConfig, Qwen3MoeConfig
from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeExperts

from llmcompressor import oneshot
from llmcompressor.core import State
from llmcompressor.modeling.restructures import RestructureHandler
from llmcompressor.modeling.restructures.decompression import (
    DecompressionRestructure,
    resolve_decompression_targets,
)
from llmcompressor.modeling.restructures.moe.linear_experts import LinearExperts2D
from llmcompressor.modeling.restructures.moe.linearize import linearize_moe
from llmcompressor.modeling.restructures.offload import (
    onload_and_restructure_modules,
)
from llmcompressor.modifiers.gptq import GPTQModifier
from llmcompressor.modifiers.pruning.reap import REAPPruningModifier
from llmcompressor.modifiers.qad.base import _modules_to_quantize
from llmcompressor.modifiers.quantization import QuantizationModifier
from llmcompressor.modifiers.transform.awq import AWQModifier
from llmcompressor.modifiers.transform.awq.mappings import AWQMapping
from llmcompressor.modifiers.transform.quip import QuIPModifier
from llmcompressor.modifiers.transform.smoothquant import SmoothQuantModifier
from llmcompressor.modifiers.transform.spinquant import SpinQuantModifier
from llmcompressor.transformers.compression.compressed_tensors_utils import (
    modify_save_pretrained,
)
from llmcompressor.utils.helpers import DisableQuantization
from tests.llmcompressor.modifiers.pruning.fake_moe import FakeMoEConfig, FakeMoEModel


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


@pytest.fixture
def tiny_llama(tmp_path):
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
    return model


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


def test_untargeted_activation_only_scheme_keeps_its_forward():
    model = torch.nn.Sequential(torch.nn.Linear(4, 4))
    initialize_module_for_quantization(
        model[0],
        QuantizationScheme(
            targets=["Linear"], input_activations=QuantizationArgs(num_bits=8)
        ),
    )
    model[0].quantization_status = QuantizationStatus.COMPRESSED
    reference = copy.deepcopy(model)
    handler = RestructureHandler(model)
    handler.convert_model_to_meta()
    handler.apply_restructuring()
    assert not getattr(model[0].forward, "_llmcompressor_packed_forward", False)
    onload_and_restructure_modules(
        dict(model.named_modules()), handler, torch.device("cpu")
    )
    inputs = torch.randn(2, 4)
    with DisableQuantization(model), DisableQuantization(reference):
        torch.testing.assert_close(model(inputs), reference(inputs))


def test_untargeted_forward_preserves_checkpoint_scheme():
    model = torch.nn.Sequential(torch.nn.Linear(13, 5))
    _compress(model[0])
    reference = copy.deepcopy(model)
    reference.apply(DecompressionRestructure._decompress)
    model[0].quantization_scheme.format = None
    handler = RestructureHandler(model)
    handler.convert_model_to_meta()
    handler.apply_restructuring()
    onload_and_restructure_modules(
        dict(model.named_modules()), handler, torch.device("cpu")
    )
    inputs = torch.randn(2, 13)
    with DisableQuantization(model), DisableQuantization(reference):
        torch.testing.assert_close(model(inputs), reference(inputs), rtol=0, atol=0)
    assert model[0].quantization_scheme.format is None
    assert model[0].quantization_status == QuantizationStatus.COMPRESSED


def test_kv_cache_target_preserves_untargeted_packed_children(tiny_llama):
    model = tiny_llama
    untouched = model.model.layers[0].self_attn.k_proj
    _compress(untouched)
    modifier = QuantizationModifier(
        targets=["re:.*q_proj$"],
        scheme="W8A8",
        kv_cache_scheme=QuantizationArgs(num_bits=8, strategy="tensor"),
    )
    handler = RestructureHandler(model, modifiers=[modifier])
    handler.convert_model_to_meta()
    handler.apply_restructuring()
    modifier.on_initialize(State(model=model))
    assert untouched.quantization_status == QuantizationStatus.COMPRESSED


@pytest.mark.parametrize("decompress_untargeted", [False, True])
@pytest.mark.parametrize("already_decompressed", [False, True])
def test_recipe_targets_are_always_decompressed(
    decompress_untargeted, already_decompressed
):
    model = torch.nn.Sequential(*(torch.nn.Linear(13, 5) for _ in range(3)))
    for layer in model:
        _compress(layer)
        if already_decompressed:
            decompress_module(layer, leave_decompressed=True)

    # Targets in config_groups, not the modifier's default `targets`, are decisive.
    modifier = QuantizationModifier(
        config_groups={
            "new": QuantizationScheme(
                targets=["Linear"],
                weights=QuantizationArgs(num_bits=8, strategy="channel"),
            )
        },
        ignore=["1", "2"],
    )
    handler = RestructureHandler(
        model, modifiers=[modifier], layerwise_decompression=decompress_untargeted
    )
    handler.convert_model_to_meta()
    handler.apply_restructuring()

    assert model[0].weight.is_meta
    assert model[0].weight.shape == (5, 13)
    assert not hasattr(model[0], "quantization_scheme")
    for layer in model[1:]:
        if decompress_untargeted:
            assert not hasattr(layer, "quantization_scheme")
        else:
            assert layer.quantization_status == (
                QuantizationStatus.DECOMPRESSED
                if already_decompressed
                else QuantizationStatus.COMPRESSED
            )
    if not decompress_untargeted:
        assert not _modules_to_quantize(model[1:].modules())


@pytest.mark.parametrize("transform", ["awq", "smoothquant"])
def test_transform_dependencies_are_decompressed(transform):
    model = torch.nn.Module()
    model.norm = torch.nn.LayerNorm(4)
    model.q = torch.nn.Linear(4, 4)
    model.k = torch.nn.Linear(4, 4)
    model.other = torch.nn.Linear(4, 4)
    for layer in (model.q, model.k, model.other):
        _compress(layer)
    quantizer = QuantizationModifier(targets=["q"], scheme="W8A8")
    if transform == "awq":
        # The second mapping does not have a direct quantization target.
        modifier = AWQModifier(
            mappings=[
                AWQMapping("norm", ["q", "k"]),
                AWQMapping("k", ["other"]),
            ]
        )
    else:
        modifier = SmoothQuantModifier(mappings=[(["q", "k"], "norm")])
    handler = RestructureHandler(model, modifiers=[modifier, quantizer])
    handler.convert_model_to_meta()
    handler.apply_restructuring()
    assert not hasattr(model.q, "quantization_scheme")
    assert not hasattr(model.k, "quantization_scheme")
    assert model.other.quantization_status == QuantizationStatus.COMPRESSED


def test_awq_skips_mappings_with_only_untargeted_checkpoint_layers():
    model = torch.nn.Module()
    model.norm = torch.nn.LayerNorm(4)
    model.other_norm = torch.nn.LayerNorm(4)
    model.target = torch.nn.Linear(4, 4)
    model.other = torch.nn.Linear(4, 4)
    _compress(model.other)
    quantizer = QuantizationModifier(targets=["target"], scheme="W8A8")
    quantizer.on_initialize(State(model=model))
    modifier = AWQModifier(
        mappings=[
            AWQMapping("norm", ["target"]),
            AWQMapping("other_norm", ["other"]),
        ]
    )

    modifier._set_resolved_mappings(model)

    assert len(modifier._resolved_mappings) == 1
    assert modifier._resolved_mappings[0].smooth_layer is model.norm


def test_spinquant_resolves_inferred_targets_without_initializing_modifier(tiny_llama):
    modifier = SpinQuantModifier(rotations=["R2"], norm_mappings=[])
    targets = resolve_decompression_targets(tiny_llama, [modifier])
    attention = tiny_llama.model.layers[0].self_attn

    assert attention.v_proj in targets
    assert attention.o_proj in targets
    assert tiny_llama.model.embed_tokens in targets
    assert attention.q_proj not in targets
    assert attention.k_proj not in targets
    assert modifier.mappings is None
    assert modifier.transform_config is None


def test_quip_resolves_targets_from_transform_config(tiny_llama):
    config = QuIPModifier(targets=["re:.*k_proj$"], ignore=[])._create_config()
    modifier = QuIPModifier(
        targets=["re:.*q_proj$"], ignore=[], transform_config=config
    )
    targets = resolve_decompression_targets(tiny_llama, [modifier])
    attention = tiny_llama.model.layers[0].self_attn

    assert attention.k_proj in targets
    assert attention.q_proj not in targets


def test_expert_pruning_resolves_targets_and_respects_ignore():
    model = FakeMoEModel(FakeMoEConfig(num_experts=2, num_hidden_layers=2))
    modifier = REAPPruningModifier(sparsity=0.5, ignore=["layers.1"])
    targets = resolve_decompression_targets(model, [modifier])

    assert model.layers[0].gate in targets
    assert model.layers[0].experts[0].gate_proj in targets
    assert model.layers[1].gate not in targets
    assert model.layers[1].experts[0].gate_proj not in targets


@pytest.mark.parametrize("decompress_untargeted", [False, True])
def test_moe_linearization_remains_independent_of_recipe_targets(decompress_untargeted):
    model = torch.nn.Module()
    model.config = Qwen3MoeConfig(
        hidden_size=16,
        moe_intermediate_size=8,
        num_experts=2,
        num_experts_per_tok=1,
    )
    model.experts = Qwen3MoeExperts(model.config)
    original = model.experts
    original.quantization_status = QuantizationStatus.DECOMPRESSED
    model.other = torch.nn.Linear(16, 16)
    _compress(model.other)
    modifier = QuantizationModifier(targets=["other"], scheme="W8A8")
    handler = RestructureHandler(
        model, modifiers=[modifier], layerwise_decompression=decompress_untargeted
    )
    handler.convert_model_to_meta()
    handler.apply_restructuring()
    assert isinstance(model.experts, LinearExperts2D)
    assert handler.mapping[model.experts]["source"].quantization_status == (
        QuantizationStatus.DECOMPRESSED
    )


@pytest.mark.parametrize(
    "modifier_class,pipeline,recompress",
    [
        (QuantizationModifier, "basic", False),
        (QuantizationModifier, "datafree", False),
        (QuantizationModifier, "sequential", True),
        (GPTQModifier, "sequential", True),
    ],
)
@pytest.mark.parametrize("decompress_untargeted", [False, True])
@pytest.mark.parametrize("offload_device", ["cpu", "disk"])
def test_oneshot_preserves_untargeted_checkpoint_weights(
    tmp_path,
    tiny_llama,
    modifier_class,
    pipeline,
    recompress,
    decompress_untargeted,
    offload_device,
):
    model = tiny_llama
    attention = model.model.layers[0].self_attn
    for layer in (attention.q_proj, attention.k_proj):
        _compress(layer)
    original_k = {
        name: value.clone() for name, value in attention.k_proj.state_dict().items()
    }
    reference = copy.deepcopy(model)
    reference.apply(DecompressionRestructure._decompress)
    if offload_device == "disk":
        (tmp_path / "offload").mkdir()
        offload_module(
            attention.k_proj,
            onload_device="cpu",
            offload_device="disk",
            offload_dir=tmp_path / "offload",
        )
    batches = [
        {"input_ids": torch.tensor([[1, 2, 3, 4]])},
        {"input_ids": torch.tensor([[5, 6, 7, 8]])},
    ]
    hook_calls = []
    model.ct_decompress_hook = model.register_forward_pre_hook(
        lambda *_: hook_calls.append(True)
    )
    for candidate in (reference, model):
        modifier = modifier_class(
            config_groups={
                "new": QuantizationScheme(
                    targets=["re:.*[qk]_proj$"],
                    weights=QuantizationArgs(num_bits=8, strategy="channel"),
                )
            },
            ignore=["re:.*k_proj$"],
            weight_observer="memoryless_minmax",
        )
        oneshot(
            model=candidate,
            processor=object(),
            recipe=modifier,
            dataset=None
            if pipeline == "datafree"
            else DataLoader(batches, batch_size=None),
            pipeline=pipeline,
            sequential_targets=["LlamaDecoderLayer"],
            layerwise_decompression=decompress_untargeted,
            layerwise_compression=recompress,
        )

    assert not hook_calls
    assert not hasattr(model, "ct_decompress_hook")
    torch.testing.assert_close(
        attention.q_proj.state_dict(),
        reference.model.layers[0].self_attn.q_proj.state_dict(),
        rtol=0,
        atol=0,
    )
    if decompress_untargeted:
        assert not hasattr(attention.k_proj, "quantization_scheme")
        torch.testing.assert_close(
            attention.k_proj.weight,
            reference.model.layers[0].self_attn.k_proj.weight,
            rtol=0,
            atol=0,
        )
    else:
        assert attention.k_proj.quantization_status == QuantizationStatus.COMPRESSED
        torch.testing.assert_close(
            attention.k_proj.state_dict(), original_k, rtol=0, atol=0
        )
    with torch.no_grad(), DisableQuantization(model), DisableQuantization(reference):
        torch.testing.assert_close(
            model(**batches[0]).logits,
            reference(**batches[0]).logits,
            rtol=0,
            atol=0,
        )


@pytest.mark.parametrize("decompress_untargeted", [False, True])
def test_oneshot_model_path_keeps_checkpoint_packed_until_restructure(
    tmp_path, tiny_llama, decompress_untargeted
):
    model = tiny_llama
    attention = model.model.layers[0].self_attn
    for layer in (attention.q_proj, attention.k_proj):
        _compress(layer)
    original_k = {
        name: value.clone() for name, value in attention.k_proj.state_dict().items()
    }
    checkpoint = tmp_path / "checkpoint"
    modify_save_pretrained(model)
    model.save_pretrained(checkpoint, save_compressed=True)

    modifier = QuantizationModifier(
        config_groups={
            "new": QuantizationScheme(
                targets=["re:.*q_proj$"],
                weights=QuantizationArgs(num_bits=8, strategy="channel"),
            )
        },
        weight_observer="memoryless_minmax",
    )
    model = oneshot(
        model=str(checkpoint),
        processor=object(),
        recipe=modifier,
        pipeline="datafree",
        layerwise_decompression=decompress_untargeted,
    )
    attention = model.model.layers[0].self_attn
    assert attention.q_proj.quantization_scheme.weights.num_bits == 8
    if decompress_untargeted:
        assert not hasattr(attention.k_proj, "quantization_scheme")
    else:
        assert attention.k_proj.quantization_status == QuantizationStatus.COMPRESSED
        torch.testing.assert_close(
            attention.k_proj.state_dict(), original_k, rtol=0, atol=0
        )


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
    "modifier_class,pipeline,recompress",
    [
        (QuantizationModifier, "basic", False),
        (QuantizationModifier, "datafree", False),
        (QuantizationModifier, "sequential", True),
        (GPTQModifier, "sequential", True),
    ],
)
def test_oneshot_recalibrates_packed_inputs_with_decompression_enabled(
    tmp_path, modifier_class, pipeline, recompress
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
    for candidate in (reference, model):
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
            processor=object(),
            recipe=recipe,
            dataset=None
            if pipeline == "datafree"
            else DataLoader(batches, batch_size=None),
            pipeline=pipeline,
            sequential_targets=["LlamaDecoderLayer"],
            layerwise_decompression=True,
            layerwise_compression=recompress,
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
            processor=object(),
            recipe=[],
            layerwise_decompression=layerwise_decompression,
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
