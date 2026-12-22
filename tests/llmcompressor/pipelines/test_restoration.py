import pytest
import torch
from compressed_tensors.offload import offload_module
from compressed_tensors.offload.cache import OffloadCache
from pydantic import PrivateAttr
from torch.utils.data import DataLoader
from transformers import PretrainedConfig
from transformers.models.gemma2.modeling_gemma2 import Gemma2RMSNorm

import llmcompressor.pipelines.data_free.pipeline as datafree
import llmcompressor.pipelines.sequential.pipeline as sequential
from llmcompressor.args.dataset_arguments import DatasetArguments
from llmcompressor.core import create_session
from llmcompressor.modeling.fuse import fuse_norm_linears
from llmcompressor.modeling.restructures import RestructureHandler
from llmcompressor.modeling.restructures.offset_norm import (
    NormCalibrationModule,
    OffsetNormRestructure,
)
from llmcompressor.modifiers import Modifier
from llmcompressor.pipelines import (
    BasicPipeline,
    DataFreePipeline,
    IndependentPipeline,
    SequentialPipeline,
)


class _NormModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = PretrainedConfig()
        self.norm = Gemma2RMSNorm(4, eps=1e-6)
        self.persistent_norm = Gemma2RMSNorm(4, eps=1e-6)
        self.linear = torch.nn.Linear(4, 4, bias=False)
        with torch.no_grad():
            self.norm.weight.fill_(0.25)
            self.linear.weight.copy_(torch.eye(4))

    def forward(self, inputs):
        return self.linear(self.norm(inputs))

    @property
    def device(self):
        return next(self.parameters()).device


class _NoOpModifier(Modifier):
    def on_initialize(self, state, **kwargs):
        return True


class _FuseNormModifier(_NoOpModifier):
    _norm: torch.nn.Module | None = PrivateAttr(default=None)

    def on_initialize(self, state, **kwargs):
        self._norm = state.model.norm
        return True

    def on_calibration_start(self, state, event, **kwargs):
        assert state.model.norm is self._norm
        assert isinstance(self._norm, NormCalibrationModule)

    def on_sequential_epoch_end(self, state, event, modules, **kwargs):
        # This is the norm fusion used by SpinQuant. It must use the effective
        # scale (1 + the native offset), even after earlier pipeline passes.
        fuse_norm_linears(state.model.norm, [state.model.linear])


@pytest.fixture(autouse=True)
def cpu_pipelines(monkeypatch):
    monkeypatch.setattr(datafree, "get_main_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(sequential, "get_main_device", lambda: torch.device("cpu"))


def _prepare(tmp_path, offload_device):
    model = _NormModel().eval()
    inputs = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    with torch.no_grad():
        expected = model(inputs).clone()
    data = DataLoader([{"inputs": inputs}], batch_size=None)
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
    return model, handler, data, expected


def _check_result(model, handler, data, expected, restore, offload_device, unowned=()):
    norm_cls = Gemma2RMSNorm if restore else NormCalibrationModule
    assert isinstance(model.norm, norm_cls)
    assert isinstance(model.persistent_norm, norm_cls)
    # Ancestors of the sequential targets are traced through rather than owned by
    # a subgraph, so their (here empty) direct state is never materialized
    assert set(handler.mapping) == set(unowned)
    norm_restructure = next(
        item for item in handler.restructures if isinstance(item, OffsetNormRestructure)
    )
    assert bool(norm_restructure.original_modules) is not restore
    for module in model.modules():
        if module in unowned:
            continue
        assert isinstance(module._parameters, OffloadCache)
        assert str(module._parameters.offload_device) == offload_device
    with torch.no_grad():
        torch.testing.assert_close(model(**next(iter(data))), expected, rtol=0, atol=0)


@pytest.mark.parametrize("offload_device", ["cpu", "disk"])
@pytest.mark.parametrize("restore", [True, False])
@pytest.mark.parametrize(
    "pipeline_cls,targets",
    [
        (DataFreePipeline, [""]),
        (SequentialPipeline, [""]),
        (SequentialPipeline, ["linear"]),
        (BasicPipeline, [""]),
    ],
    ids=["datafree", "sequential", "persistent-norm", "basic"],
)
def test_pipeline_restore_default_and_override(
    tmp_path, offload_device, restore, pipeline_cls, targets
):
    model, handler, data, expected = _prepare(tmp_path, offload_device)
    # The split graph exercises persistent-module restoration independently of
    # fusion, which needs the norm and linear weights in the same subgraph.
    modifier = _NoOpModifier() if targets == ["linear"] else _FuseNormModifier()
    args = DatasetArguments(sequential_targets=targets)
    with create_session() as session:
        session.initialize(model=model, recipe=modifier, start=-1)
        pipeline_cls()(
            model, data, args, handler, **({} if restore else {"restore": False})
        )
        session.finalize()
    # the split graph leaves the root as an unowned ancestor of the linear target
    unowned = [model] if targets == ["linear"] else []
    _check_result(
        model, handler, data, expected, restore, offload_device, unowned=unowned
    )


@pytest.mark.parametrize("offload_device", ["cpu", "disk"])
@pytest.mark.parametrize("layerwise_compression", [True, False])
@pytest.mark.parametrize(
    "first_sequential,last_sequential",
    [(False, False), (False, True), (True, False), (True, True)],
    ids=[
        "datafree-datafree",
        "datafree-sequential",
        "sequential-datafree",
        "sequential-sequential",
    ],
)
def test_independent_keeps_offset_norm_until_final_pipeline(
    tmp_path, offload_device, layerwise_compression, first_sequential, last_sequential
):
    model, handler, data, expected = _prepare(tmp_path, offload_device)
    recipe = [
        _NoOpModifier(requires_calibration_data=first_sequential),
        _NoOpModifier(requires_calibration_data=first_sequential),
        _FuseNormModifier(requires_calibration_data=last_sequential),
    ]
    args = DatasetArguments(
        sequential_targets=[""], layerwise_compression=layerwise_compression
    )
    with create_session() as session:
        session.initialize(model=model, recipe=recipe, start=-1)
        IndependentPipeline()(model, data, args, handler)
        session.finalize()
    assert args.layerwise_compression is layerwise_compression
    _check_result(model, handler, data, expected, True, offload_device)
