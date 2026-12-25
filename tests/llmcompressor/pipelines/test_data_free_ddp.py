import copy

import pytest
import torch
import torch.distributed as dist
from compressed_tensors.offload import set_onload_device

from llmcompressor.args.dataset_arguments import DatasetArguments
from llmcompressor.core import LifecycleCallbacks, create_session
from llmcompressor.modeling.restructures import RestructureHandler
from llmcompressor.modifiers.quantization import QuantizationModifier
from llmcompressor.pipelines.data_free import DataFreePipeline
from llmcompressor.pipelines.data_free import pipeline as datafree_pipeline
from tests.testing_utils import torchrun


@pytest.mark.unit
@torchrun(world_size=2)
def test_datafree_materialization_cpu_ddp_matches_single_process(monkeypatch):
    model = torch.nn.ModuleDict(
        {
            name: torch.nn.Linear(32, 32, bias=False)
            for name in ("q_proj", "k_proj", "v_proj")
        }
    )
    for index, module in enumerate(model.values(), 1):
        torch.nn.init.constant_(module.weight, index / 4)

    expected = {}
    for scheme in ("FP8_DYNAMIC", "NVFP4A16"):
        reference = copy.deepcopy(model)
        with create_session() as session:
            session.initialize(
                model=reference, recipe=QuantizationModifier(scheme=scheme), start=-1
            )
            LifecycleCallbacks.calibration_start()
            LifecycleCallbacks.sequential_epoch_end(dict(reference.named_modules()))
            LifecycleCallbacks.calibration_end()
            session.finalize()
        expected[scheme] = {
            name: tensor.float().clone()
            for name, tensor in reference.state_dict().items()
        }

    monkeypatch.setattr(
        datafree_pipeline, "get_main_device", lambda: torch.device("cpu")
    )
    dist.init_process_group(backend="gloo", init_method="env://")
    try:
        for scheme in expected:
            actual = copy.deepcopy(model)
            set_onload_device(actual, torch.device("cpu"))
            handler = RestructureHandler(actual)
            handler.convert_model_to_meta()
            handler.apply_restructuring()
            with create_session() as session:
                session.initialize(
                    model=actual, recipe=QuantizationModifier(scheme=scheme), start=-1
                )
                DataFreePipeline()(
                    actual, None, DatasetArguments(layerwise_compression=False), handler
                )
                session.finalize()
            # CPU qparams are shared across ranks; wait for every owner to finish
            # writing its scales before inspecting the shared tensors.
            dist.barrier()
            torch.testing.assert_close(
                {name: tensor.float() for name, tensor in actual.state_dict().items()},
                expected[scheme],
                rtol=0,
                atol=0,
            )
    finally:
        dist.destroy_process_group()
