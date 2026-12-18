import copy

import pytest
import torch
from compressed_tensors.offload import offload_module, set_onload_device
from compressed_tensors.offload.cache import OffloadCache
from compressed_tensors.quantization import QuantizationArgs, QuantizationScheme
from transformers import LlamaConfig, LlamaForCausalLM, Qwen3MoeConfig
from transformers.models.gemma2.modeling_gemma2 import Gemma2RMSNorm
from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeExperts

from llmcompressor.args.dataset_arguments import DatasetArguments
from llmcompressor.core import LifecycleCallbacks, create_session
from llmcompressor.modeling.restructures import RestructureHandler
from llmcompressor.modeling.restructures.moe.linearize import linearize_moe
from llmcompressor.modeling.restructures.offset_norm import NormCalibrationModule
from llmcompressor.modifiers.quantization import QuantizationModifier
from llmcompressor.modifiers.transform import QuIPModifier, SpinQuantModifier
from llmcompressor.pipelines import IndependentPipeline
from llmcompressor.pipelines.data_free import DataFreePipeline
from llmcompressor.pipelines.data_free import pipeline as datafree_pipeline
from llmcompressor.utils.dev import get_main_device


@pytest.mark.parametrize("offload_device", ["cpu", "disk"])
@pytest.mark.parametrize("streaming_save", [False, True])
def test_datafree_materializes_before_calibration_start(
    monkeypatch, tmp_path, offload_device, streaming_save
):
    model = torch.nn.Sequential(torch.nn.Linear(4, 4))
    expected = model[0].weight.detach().clone()
    offload_module(
        model[0],
        onload_device="cpu",
        offload_device=offload_device,
        **({"offload_dir": tmp_path} if offload_device == "disk" else {}),
    )
    set_onload_device(model, get_main_device())
    handler = RestructureHandler(model)
    handler.convert_model_to_meta()
    handler.apply_restructuring()
    calibration_start = LifecycleCallbacks.calibration_start
    epoch_end = LifecycleCallbacks.sequential_epoch_end
    calls = []

    def start_with_real_offloads():
        assert isinstance(model[0]._parameters, OffloadCache)
        torch.testing.assert_close(model[0].weight.cpu(), expected, rtol=0, atol=0)
        calls.append("calibration_start")
        calibration_start()

    def observe_real_weights(modules):
        if model[0] in modules.values():
            assert isinstance(model[0]._parameters, OffloadCache)
            torch.testing.assert_close(model[0].weight.cpu(), expected, rtol=0, atol=0)
            calls.append("observation")
        epoch_end(modules)

    monkeypatch.setattr(
        LifecycleCallbacks, "calibration_start", start_with_real_offloads
    )
    monkeypatch.setattr(
        LifecycleCallbacks, "sequential_epoch_end", observe_real_weights
    )
    recipe = QuantizationModifier(
        config_groups={
            "test": QuantizationScheme(
                targets=["Linear"],
                weights=QuantizationArgs(num_bits=8, strategy="channel"),
            )
        }
    )
    with create_session() as session:
        session.initialize(model=model, recipe=recipe, start=-1)
        assert model[0].weight.is_meta
        DataFreePipeline()(
            model,
            None,
            DatasetArguments(layerwise_compression=False),
            handler,
            streaming_save=streaming_save,
        )
        session.finalize()

    assert calls == ["calibration_start", "observation"]
    assert not hasattr(model[0], "weight_observer")
    assert all(not tensor.is_meta for tensor in model.state_dict().values())


@pytest.mark.parametrize("offload_device", ["cpu", "disk"])
def test_datafree_restores_norm_after_calibration_before_offload(
    monkeypatch, tmp_path, offload_device
):
    model = torch.nn.Sequential(Gemma2RMSNorm(4, eps=1e-6))
    model[0].weight = torch.nn.Parameter(torch.arange(4.0))
    offload_module(
        model[0],
        onload_device="cpu",
        offload_device=offload_device,
        **({"offload_dir": tmp_path} if offload_device == "disk" else {}),
    )
    device = get_main_device()
    set_onload_device(model, device)
    handler = RestructureHandler(model)
    handler.convert_model_to_meta()
    handler.apply_restructuring()
    source = handler.mapping[model[0]]["source"]
    calibration_end = LifecycleCallbacks.calibration_end
    calls = []

    def update_calibrated_norm():
        calibration_end()
        assert isinstance(model[0], NormCalibrationModule)
        torch.testing.assert_close(model[0].weight.cpu(), torch.arange(4.0) + 1)
        model[0].weight = torch.nn.Parameter(model[0].weight + 2)
        calls.append("calibration_end")

    monkeypatch.setattr(LifecycleCallbacks, "calibration_end", update_calibrated_norm)
    with create_session() as session:
        session.initialize(model=model, start=-1)
        DataFreePipeline()(
            model, None, DatasetArguments(layerwise_compression=False), handler
        )
        assert model[0] is source
        assert not handler.mapping
        session.finalize()

    assert calls == ["calibration_end"]
    restored = model[0]
    assert isinstance(restored, Gemma2RMSNorm)
    assert isinstance(restored._parameters, OffloadCache)
    assert str(restored._parameters.offload_device) == offload_device
    assert restored._parameters.onload_device == device
    if offload_device == "disk":
        assert restored._parameters.offload_dir == tmp_path
    torch.testing.assert_close(restored.weight.cpu(), torch.arange(4.0) + 2)


@pytest.mark.parametrize("offload_device", ["cpu", "disk"])
def test_datafree_offloads_each_module_before_materializing_next(
    monkeypatch, tmp_path, offload_device
):
    model = torch.nn.Sequential(
        *(torch.nn.Linear(32, 32, bias=False) for _ in range(3))
    )
    expected = [module.weight.detach().clone() for module in model]
    for module in model.modules():
        offload_module(
            module,
            onload_device="cpu",
            offload_device=offload_device,
            **({"offload_dir": tmp_path} if offload_device == "disk" else {}),
        )
    handler = RestructureHandler(model)
    handler.convert_model_to_meta()
    handler.apply_restructuring()
    cache_cls = type(handler.mapping[model[0]]["source"]._parameters)
    onload = cache_cls.onload
    reads = []
    preparing = True
    calibration_start = LifecycleCallbacks.calibration_start

    def start_calibration():
        nonlocal preparing
        assert all(isinstance(module._parameters, OffloadCache) for module in model)
        preparing = False
        calibration_start()

    def check_onload(cache, value):
        if preparing and value is not None and value.shape == (32, 32):
            index = len(reads)
            assert index < len(model)
            # This bounds device residency even when this test runs on CPU.
            for previous in list(model)[:index]:
                assert isinstance(previous._parameters, OffloadCache)
            for future in list(model)[index:]:
                assert not isinstance(future._parameters, OffloadCache)
                assert future.weight.is_meta
            reads.append(index)
        return onload(cache, value)

    monkeypatch.setattr(cache_cls, "onload", check_onload)
    monkeypatch.setattr(LifecycleCallbacks, "calibration_start", start_calibration)
    monkeypatch.setattr(
        datafree_pipeline, "get_main_device", lambda: torch.device("cpu")
    )
    with create_session() as session:
        session.initialize(
            model=model,
            recipe=QuantizationModifier(scheme="FP8_DYNAMIC"),
            start=-1,
        )
        DataFreePipeline()(
            model, None, DatasetArguments(layerwise_compression=False), handler
        )
        session.finalize()

    assert reads == list(range(len(model)))
    monkeypatch.setattr(cache_cls, "onload", onload)
    for module, weight in zip(model, expected):
        assert isinstance(module._parameters, OffloadCache)
        assert str(module._parameters.offload_device) == offload_device
        torch.testing.assert_close(module.weight, weight, rtol=0, atol=0)


@pytest.mark.parametrize("offload_device", ["cpu", "disk"])
@pytest.mark.parametrize("scheme", ["FP8_DYNAMIC", "NVFP4A16"])
@pytest.mark.parametrize("lazy_moe", [False, True])
@pytest.mark.parametrize("shared_weights", [False, True])
def test_datafree_matches_materialized_quantization(
    monkeypatch, tmp_path, offload_device, scheme, lazy_moe, shared_weights
):
    torch.manual_seed(42)
    model = torch.nn.Module()
    model.attn = torch.nn.ModuleDict(
        {
            name: torch.nn.Linear(32, 32, bias=False)
            for name in ("q_proj", "k_proj", "v_proj", "o_proj")
        }
    )
    if lazy_moe:
        model.config = Qwen3MoeConfig(
            hidden_size=32,
            moe_intermediate_size=32,
            num_experts=2,
            num_experts_per_tok=1,
        )
        model.experts = Qwen3MoeExperts(model.config)
    else:
        model.mlp = torch.nn.ModuleDict(
            {
                name: torch.nn.Linear(32, 32, bias=False)
                for name in ("gate_proj", "up_proj", "down_proj")
            }
        )
    # Bare Transformers expert modules allocate empty parameters; initialization
    # normally happens in the enclosing PreTrainedModel.post_init().
    for parameter in model.parameters():
        torch.nn.init.normal_(parameter, std=0.02)
    if shared_weights:
        model.attn.o_proj.weight = model.attn.q_proj.weight
    reference = copy.deepcopy(model)
    if lazy_moe:
        linearize_moe(reference)
    with create_session() as session:
        session.initialize(
            model=reference, recipe=QuantizationModifier(scheme=scheme), start=-1
        )
        LifecycleCallbacks.calibration_start()
        LifecycleCallbacks.sequential_epoch_end(dict(reference.named_modules()))
        LifecycleCallbacks.calibration_end()
        session.finalize()

    for module in model.modules():
        offload_module(
            module,
            onload_device="cpu",
            offload_device=offload_device,
            **({"offload_dir": tmp_path} if offload_device == "disk" else {}),
        )
    handler = RestructureHandler(model)
    handler.convert_model_to_meta()
    handler.apply_restructuring()
    monkeypatch.setattr(
        datafree_pipeline, "get_main_device", lambda: torch.device("cpu")
    )
    epoch_end = LifecycleCallbacks.sequential_epoch_end
    observed = []
    epochs = []

    def check_group(modules):
        epochs.append(list(modules))
        for name, module in modules.items():
            observer = getattr(module, "weight_observer", None)
            if observer is not None:
                assert not module.weight.is_meta
                assert isinstance(module._parameters, OffloadCache)
                observer.fusion_handler.validate_subgraph(set(modules.values()), name)
                observed.append(name)
        epoch_end(modules)

    monkeypatch.setattr(LifecycleCallbacks, "sequential_epoch_end", check_group)
    with create_session() as session:
        session.initialize(
            model=model, recipe=QuantizationModifier(scheme=scheme), start=-1
        )
        DataFreePipeline()(
            model, None, DatasetArguments(layerwise_compression=False), handler
        )
        assert not handler.mapping
        session.finalize()

    assert len(epochs) == 1
    assert len(observed) == len(set(observed))
    assert set(observed) == {
        name
        for name, module in model.named_modules()
        if isinstance(module, torch.nn.Linear)
    }
    actual, expected = model.state_dict(), reference.state_dict()
    assert actual.keys() == expected.keys()
    for name, tensor in actual.items():
        assert tensor.dtype == expected[name].dtype
        torch.testing.assert_close(
            tensor.float(), expected[name].float(), rtol=0, atol=0
        )
    for module in model.modules():
        assert isinstance(module._parameters, OffloadCache)
        assert str(module._parameters.offload_device) == offload_device


@pytest.mark.parametrize("transform_name", ["QuIP", "SpinQuant"])
def test_datafree_transform_then_quantization(monkeypatch, transform_name):
    def make_transform():
        if transform_name == "QuIP":
            return QuIPModifier(transform_type="hadamard")
        return SpinQuantModifier(rotations=["R1"], transform_type="hadamard")

    torch.manual_seed(42)
    model = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=8,
        )
    ).eval()
    reference = copy.deepcopy(model)
    for modifier in (make_transform(), QuantizationModifier(scheme="FP8_DYNAMIC")):
        with create_session() as session:
            session.initialize(model=reference, recipe=modifier, start=-1)
            LifecycleCallbacks.calibration_start()
            LifecycleCallbacks.sequential_epoch_end(dict(reference.named_modules()))
            LifecycleCallbacks.calibration_end()
            session.finalize()

    set_onload_device(model, torch.device("cpu"))
    handler = RestructureHandler(model)
    handler.convert_model_to_meta()
    handler.apply_restructuring()
    monkeypatch.setattr(
        datafree_pipeline, "get_main_device", lambda: torch.device("cpu")
    )
    with create_session() as session:
        session.initialize(
            model=model,
            recipe=[make_transform(), QuantizationModifier(scheme="FP8_DYNAMIC")],
            start=-1,
        )
        IndependentPipeline()(
            model, None, DatasetArguments(layerwise_compression=False), handler
        )
        assert not handler.mapping
        session.finalize()

    actual, expected = model.state_dict(), reference.state_dict()
    assert actual.keys() == expected.keys()
    for name, tensor in actual.items():
        torch.testing.assert_close(
            tensor.float(), expected[name].float(), rtol=0, atol=0
        )
