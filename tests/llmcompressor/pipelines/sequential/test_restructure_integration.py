"""Exercise delayed restructuring across complete calibration subgraph lifecycles."""

import copy
import threading
import warnings
from collections.abc import Callable

import pytest
import torch
import torch.distributed as dist
from compressed_tensors.compressors import compress_module
from compressed_tensors.offload import disable_offloading, offload_module
from compressed_tensors.offload.cache import OffloadCache
from compressed_tensors.quantization import (
    QuantizationArgs,
    QuantizationScheme,
    QuantizationStatus,
    initialize_module_for_quantization,
)
from compressed_tensors.transform import TransformArgs, TransformScheme
from compressed_tensors.transform.factory.hadamard import HadamardFactory
from compressed_tensors.utils.match import match_named_modules
from pydantic import PrivateAttr
from torch.utils.data import DataLoader
from transformers import LlamaConfig, LlamaForCausalLM, Qwen3MoeConfig
from transformers.models.gemma2.modeling_gemma2 import Gemma2RMSNorm
from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeForCausalLM

import llmcompressor.modeling.restructures.offload as offload
import llmcompressor.pipelines.sequential.pipeline as sequential
from llmcompressor.args.dataset_arguments import DatasetArguments
from llmcompressor.core import create_session
from llmcompressor.modeling.restructures import RestructureHandler
from llmcompressor.modeling.restructures.decompression import DecompressionRestructure
from llmcompressor.modeling.restructures.moe.linear_experts import LinearExperts2D
from llmcompressor.modeling.restructures.moe.linearize import linearize_moe
from llmcompressor.modeling.restructures.offset_norm import (
    CalibrationOffsetNorm,
    NormCalibrationModule,
    OffsetNormRestructure,
)
from llmcompressor.modifiers import Modifier
from llmcompressor.modifiers.gptq import GPTQModifier
from llmcompressor.modifiers.quantization import QuantizationModifier
from llmcompressor.pipelines import IndependentPipeline
from llmcompressor.pipelines.sequential.helpers import get_sequential_ancestors
from llmcompressor.utils.dev import get_main_device
from tests.testing_utils import requires_gpu, torchrun


class _RecordCalibration(Modifier):
    requires_calibration_data: bool = True
    _epochs: list[set[torch.nn.Module]] = PrivateAttr(default_factory=list)
    _update_shared: Callable[[], None] | None = PrivateAttr(default=None)

    def on_initialize(self, state, **kwargs):
        assert all(tensor.is_meta for tensor in state.model.parameters())
        return True

    def on_sequential_epoch_end(self, state, event, modules, **kwargs):
        self._epochs.append(set(modules.values()))
        if state.model.model.layers[0] in modules.values() and self._update_shared:
            with torch.no_grad():
                self._update_shared()

    def estimate_sequential_memory(self, module, num_tokens):
        return 0, 0


def _tiny_model(moe=False):
    torch.manual_seed(42)
    kwargs = dict(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=32,
        tie_word_embeddings=False,
        attn_implementation="eager",
    )
    if moe:
        config = Qwen3MoeConfig(
            **kwargs, moe_intermediate_size=16, num_experts=2, num_experts_per_tok=1
        )
        return Qwen3MoeForCausalLM(config).eval()
    return LlamaForCausalLM(LlamaConfig(**kwargs)).eval()


def _samples():
    return [
        {"input_ids": torch.tensor([[1, 2, 3, 4]])},
        {"input_ids": torch.tensor([[4, 3, 2, 1]])},
    ]


def _prepare(model, offload_device, offload_dir, *, decompress=False):
    device = get_main_device()
    offloaded_aliases = {}
    for module in model.modules():
        states = {
            name: dict(getattr(module, name)) for name in ("_parameters", "_buffers")
        }
        offload_module(
            module,
            onload_device=device,
            offload_device=offload_device,
            **({"offload_dir": offload_dir} if offload_device == "disk" else {}),
        )
        # Model a checkpoint with tied tensors. Independent offload_module calls
        # otherwise create separate disk placeholders before the handler sees them.
        for state_name, state in states.items():
            stored = getattr(module, state_name).offloaded_values
            for name, tensor in state.items():
                if tensor is not None:
                    stored[name] = offloaded_aliases.setdefault(
                        id(tensor), stored[name]
                    )
    handler = RestructureHandler(model, layerwise_decompression=decompress)
    handler.convert_model_to_meta()
    handler.apply_restructuring()
    return handler


def _calibrate(model, handler, recipe, *, recompress=False):
    args = DatasetArguments(
        sequential_targets=[type(model.model.layers[0]).__name__],
        sequential_targets_per_subgraph=1,
        propagate_error=True,
        layerwise_compression=recompress,
        stage_weights_in_pinned_memory=torch.accelerator.is_available(),
    )
    with create_session() as session:
        session.initialize(model=model, recipe=recipe, start=-1)
        sequential.SequentialPipeline()(
            model,
            DataLoader(_samples(), batch_size=None),
            args,
            handler,
        )
        session.finalize()

    # every module a subgraph owns is materialized and offloaded. The root and other
    # ancestors of the sequential targets are never owned by a subgraph, so they are
    # the only entries the pipeline may leave unresolved
    targets = {
        module for _, module in match_named_modules(model, args.sequential_targets)
    }
    assert set(handler.mapping) <= get_sequential_ancestors(model, targets)


@pytest.mark.parametrize("offload_device", ["cpu", "disk"])
@pytest.mark.parametrize("shared_kind", ["parameter", "buffer", "transform"])
def test_shared_state_survives_sequential_offload(
    tmp_path, offload_device, shared_kind
):
    """Keep shared checkpoint values and updates through shared module objects."""
    model = _tiny_model()
    first, second = [layer.self_attn.q_proj for layer in model.model.layers]
    if shared_kind == "parameter":
        second.weight = first.weight
    elif shared_kind == "buffer":
        offset = torch.linspace(-0.25, 0.25, 16)
        for projection in (first, second):
            projection.register_buffer("shared_offset", offset)
            projection.register_forward_pre_hook(
                lambda module, inputs: (inputs[0] + module.shared_offset,)
            )
    else:
        factory = HadamardFactory("shared", TransformScheme(type="hadamard"))
        transform = factory.create_transform(
            first, TransformArgs(targets=["Linear"], location="input")
        )
        for projection in (first, second):
            projection.shared_transform = transform
            projection.register_forward_pre_hook(
                lambda module, inputs: (module.shared_transform(inputs[0]),)
            )
    reference = copy.deepcopy(model)
    handler = _prepare(model, offload_device, tmp_path)
    if shared_kind == "parameter":
        assert first.weight is not second.weight
        assert first.weight.is_meta
    elif shared_kind == "buffer":
        assert first.shared_offset is not second.shared_offset
        assert first.shared_offset.is_meta
    modifier = _RecordCalibration()
    updated = []

    def update_shared():
        tensor = transform.weight
        tensor.add_(0.125)
        updated.append(tensor.detach().cpu().clone())

    # Propagating tensor updates between distinct modules in different subgraphs
    # is an existing offload limitation, tracked in the follow-ups. A reused
    # transform is one module object and must retain updates across subgraphs.
    if shared_kind == "transform":
        modifier._update_shared = update_shared
    with warnings.catch_warnings(record=True) as captured:
        _calibrate(model, handler, modifier)
    skipped_prefetch = any(
        "Subgraph prefetching failed" in str(warning.message) for warning in captured
    )
    assert skipped_prefetch == (shared_kind == "transform")
    assert len(updated) == (1 if shared_kind == "transform" else 0)
    for layer in model.model.layers:
        assert sum(layer in modules for modules in modifier._epochs) == 1
    with torch.no_grad():
        if shared_kind == "parameter":
            expected = reference.model.layers[0].self_attn.q_proj.weight
            torch.testing.assert_close(first.weight.cpu(), expected)
            torch.testing.assert_close(second.weight.cpu(), expected)
        elif shared_kind == "buffer":
            torch.testing.assert_close(first.shared_offset.cpu(), offset)
            torch.testing.assert_close(second.shared_offset.cpu(), offset)
        else:
            assert first.shared_transform is second.shared_transform is transform
            reference.model.layers[0].self_attn.q_proj.shared_transform.weight.add_(
                0.125
            )
            torch.testing.assert_close(transform.weight.cpu(), updated[0])
    inputs = _samples()[0]
    with torch.no_grad(), disable_offloading():
        torch.testing.assert_close(
            model(**inputs).logits.cpu(),
            reference(**inputs).logits,
            rtol=1e-5,
            atol=1e-6,
        )
    # modules owned by a subgraph are materialized and offloaded; ancestors of the
    # sequential targets (the root, containers) are owned by no subgraph, so their
    # state is never onloaded or offloaded
    targets = {
        module
        for _, module in match_named_modules(
            model, [type(model.model.layers[0]).__name__]
        )
    }
    ancestors = get_sequential_ancestors(model, targets)
    assert all(
        isinstance(module._parameters, OffloadCache)
        for module in model.modules()
        if module not in ancestors
    )
    assert all(not isinstance(module._parameters, OffloadCache) for module in ancestors)


def _compressed_moe():
    model = _tiny_model(moe=True)
    # This registered norm stays outside the traced calibration subgraphs.
    model.persistent_norm = Gemma2RMSNorm(16, eps=1e-6)
    with torch.no_grad():
        model.persistent_norm.weight.fill_(0.375)
    for layer in model.model.layers:
        layer.input_layernorm = Gemma2RMSNorm(16, eps=1e-6)
        layer.post_attention_layernorm = Gemma2RMSNorm(16, eps=1e-6)
        projection = layer.self_attn.q_proj
        initialize_module_for_quantization(
            projection,
            QuantizationScheme(
                targets=["Linear"],
                format="pack-quantized",
                weights=QuantizationArgs(num_bits=4, strategy="channel"),
            ),
        )
        with torch.no_grad():
            projection.weight_scale.fill_(0.0625)
            projection.weight_zero_point.zero_()
            layer.input_layernorm.weight.fill_(0.125)
            layer.post_attention_layernorm.weight.fill_(0.25)
        projection.quantization_status = QuantizationStatus.FROZEN
        compress_module(projection)
    return model


def _recipe(modifier_cls=QuantizationModifier):
    return modifier_cls(
        config_groups={
            "test": QuantizationScheme(
                targets=["Linear"],
                weights=QuantizationArgs(num_bits=8, strategy="channel"),
            )
        },
        ignore=["lm_head"],
        weight_observer="memoryless_minmax",
    )


def _eager_reference(model, modifier_cls=QuantizationModifier, *, recompress=False):
    """Restructure real weights first and use identical calibration boundaries."""
    reference = copy.deepcopy(model)
    reference.apply(DecompressionRestructure._decompress)
    reference.to(get_main_device())
    linearize_moe(reference)
    norms = {
        name: (module, CalibrationOffsetNorm(module))
        for name, module in reference.named_modules()
        if isinstance(module, Gemma2RMSNorm)
    }
    for name, (_, converted) in norms.items():
        reference.set_submodule(name, converted)
    _calibrate(
        reference,
        RestructureHandler(reference),
        _recipe(modifier_cls),
        recompress=recompress,
    )
    for name, (original, converted) in norms.items():
        reference.set_submodule(name, converted.restore(original))
    return reference


def _assert_models_equal(model, reference):
    assert not any(
        isinstance(module, NormCalibrationModule) for module in model.modules()
    )
    actual, expected = model.state_dict(), reference.state_dict()
    assert actual.keys() == expected.keys()
    for name, tensor in actual.items():
        torch.testing.assert_close(
            tensor.cpu(), expected[name].cpu(), rtol=0, atol=0, msg=name
        )
    with torch.no_grad(), disable_offloading():
        # Packed Linear state must be decompressed before a regular forward.
        model.apply(DecompressionRestructure._decompress)
        reference.apply(DecompressionRestructure._decompress)
        inputs = _samples()[0]
        torch.testing.assert_close(
            model(**inputs).logits.cpu(),
            reference(**inputs).logits.cpu(),
            rtol=1e-5,
            atol=1e-6,
        )


@pytest.mark.parametrize("offload_device", ["cpu", "disk"])
@pytest.mark.parametrize("modifier_cls", [QuantizationModifier, GPTQModifier])
@pytest.mark.parametrize("recompress", [False, True])
def test_all_restructures_with_real_sequential_prefetch(
    tmp_path, monkeypatch, offload_device, modifier_cls, recompress
):
    model = _compressed_moe()
    reference = _eager_reference(model, modifier_cls, recompress=recompress)

    handler = _prepare(model, offload_device, tmp_path, decompress=True)
    persistent_norm = model.persistent_norm
    assert all(tensor.is_meta for tensor in model.parameters())
    for restructure in handler.restructures:
        assert any(
            restructure in entry["restructures"] for entry in handler.mapping.values()
        )
    assert all(
        isinstance(layer.mlp.experts, LinearExperts2D) for layer in model.model.layers
    )
    next_experts = model.model.layers[1].mlp.experts
    next_source = handler.mapping[next_experts]["source"]
    entered, release = threading.Event(), threading.Event()
    stage_threads = []
    overlapped = []
    restored_layers = []
    calibration = _RecordCalibration()
    stage = offload.stage_module_offload
    onload = sequential.onload_and_restructure_modules
    offload_modules = sequential.subgraph_offload_modules

    def stage_source(module, **kwargs):
        if module is next_source:
            stage_threads.append(threading.current_thread())
            entered.set()
            assert release.wait(
                15
            ), "Current subgraph never released the prefetch worker"
        return stage(module, **kwargs)

    def onload_current(modules, restructure_handler, device):
        if model.model.layers[0] in modules.values():
            ready = entered.wait(15)
            still_meta = next_experts[0].gate_proj.weight.is_meta
            release.set()
            assert ready, "Next experts source was not prefetched"
            assert still_meta
            overlapped.append(True)
        return onload(modules, restructure_handler, device)

    def offload_current(modules, kwargs):
        for layer in model.model.layers:
            if layer in modules.values():
                assert any(layer in epoch for epoch in calibration._epochs)
                assert not any(
                    isinstance(module, NormCalibrationModule)
                    for module in modules.values()
                )
                if recompress:
                    assert (
                        layer.self_attn.q_proj.quantization_status
                        == QuantizationStatus.COMPRESSED
                    )
                restored_layers.append(layer)
        return offload_modules(modules, kwargs)

    monkeypatch.setattr(offload, "stage_module_offload", stage_source)
    monkeypatch.setattr(sequential, "onload_and_restructure_modules", onload_current)
    monkeypatch.setattr(sequential, "subgraph_offload_modules", offload_current)
    try:
        _calibrate(
            model,
            handler,
            [_recipe(modifier_cls), calibration],
            recompress=recompress,
        )
    finally:
        release.set()
    assert overlapped == [True]
    assert len(stage_threads) == 1
    assert stage_threads[0] is not threading.main_thread()
    assert restored_layers == list(model.model.layers)
    # the norm outside the traced subgraphs is appended to subgraph 0 so its state is
    # materialized, but it never executes and belongs to no other subgraph
    assert persistent_norm in calibration._epochs[0]
    assert all(persistent_norm not in epoch for epoch in calibration._epochs[1:])
    _assert_models_equal(model, reference)


@pytest.mark.parametrize("offload_device", ["cpu", "disk"])
def test_independent_reuses_handler_without_replaying_restructures(
    tmp_path, monkeypatch, offload_device
):
    model = _compressed_moe()
    reference_input = copy.deepcopy(model)
    for module in reference_input.model.layers[0].modules():
        if isinstance(module, Gemma2RMSNorm):
            with torch.no_grad():
                module.weight.mul_(2).add_(1)
    reference = _eager_reference(reference_input, GPTQModifier)
    handler = _prepare(model, offload_device, tmp_path, decompress=True)

    def update_norms():
        # Exercise a calibration-time edit that must survive native norm restoration
        # before the second pipeline quantizes the resulting model.
        for module in model.model.layers[0].modules():
            if isinstance(module, NormCalibrationModule):
                module.weight.mul_(2)

    calibration = _RecordCalibration()
    calibration._update_shared = update_norms
    expected = {
        type(restructure): sum(
            restructure in entry["restructures"] for entry in handler.mapping.values()
        )
        for restructure in handler.restructures
    }
    converted = dict.fromkeys(expected, 0)
    for restructure in handler.restructures:
        original = restructure.restructure_and_transfer_sources

        def count_transfers(
            targets,
            device,
            offload_kwargs,
            *,
            original=original,
            kind=type(restructure),
        ):
            converted[kind] += len(targets)
            return original(targets, device, offload_kwargs)

        monkeypatch.setattr(
            restructure, "restructure_and_transfer_sources", count_transfers
        )

    data = DataLoader(_samples(), batch_size=None)
    args = DatasetArguments(
        sequential_targets=[type(model.model.layers[0]).__name__],
        sequential_targets_per_subgraph=1,
        propagate_error=True,
        layerwise_compression=False,
    )
    with create_session() as session:
        session.initialize(
            model=model, recipe=[calibration, _recipe(GPTQModifier)], start=-1
        )
        IndependentPipeline()(model, data, args, handler)
        session.finalize()

    assert converted == expected
    # every module a subgraph owns is materialized and offloaded; the root and other
    # ancestors of the sequential targets are never owned by a subgraph, so they are
    # the only entries the pipelines may leave unresolved
    targets = {
        module for _, module in match_named_modules(model, args.sequential_targets)
    }
    assert set(handler.mapping) <= get_sequential_ancestors(model, targets)
    assert all(
        not restructure.original_modules
        for restructure in handler.restructures
        if isinstance(restructure, OffsetNormRestructure)
    )
    _assert_models_equal(model, reference)


@pytest.mark.multi_gpu
@pytest.mark.parametrize("recompress", [False, True])
@requires_gpu(2)
@torchrun(world_size=2, init_dist=True)
def test_all_restructures_distributed(tmp_path, recompress):
    try:
        model = _compressed_moe()
        reference = _eager_reference(model, GPTQModifier, recompress=recompress)
        handler = _prepare(model, "cpu", tmp_path, decompress=True)
        _calibrate(model, handler, _recipe(GPTQModifier), recompress=recompress)
        _assert_models_equal(model, reference)
        values = torch.cat(
            [tensor.flatten().float() for tensor in model.state_dict().values()]
        )
        gathered = [torch.empty_like(values) for _ in range(dist.get_world_size())]
        dist.all_gather(gathered, values)
        for other_rank in gathered:
            torch.testing.assert_close(values, other_rank, rtol=0, atol=0)
    finally:
        dist.destroy_process_group()
