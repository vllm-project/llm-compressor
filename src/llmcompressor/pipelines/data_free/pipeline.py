from typing import TYPE_CHECKING, Optional

import torch
from compressed_tensors.offload.cache import OffloadCache
from torch.utils.data.dataloader import DataLoader

from llmcompressor.core.session_functions import LifecycleCallbacks
from llmcompressor.modeling.restructures.offload import (
    offload_modules,
    onload_and_restructure_modules,
)
from llmcompressor.pipelines.registry import CalibrationPipeline
from llmcompressor.pipelines.sequential.async_writer import AsyncWriter
from llmcompressor.utils.dev import get_main_device

if TYPE_CHECKING:
    from llmcompressor.args.dataset_arguments import DatasetArguments
    from llmcompressor.modeling.restructures import RestructureHandler

__all__ = ["DataFreePipeline"]


@CalibrationPipeline.register("datafree")
class DataFreePipeline(CalibrationPipeline):
    @staticmethod
    def __call__(
        model: torch.nn.Module,
        dataloader: Optional[DataLoader],
        dataset_args: "DatasetArguments",
        restructure_handler: "RestructureHandler",
        *,
        streaming_save: bool = False,
        output_dir: str | None = None,
        stage: str | None = None,
        save_compressed: bool = True,
    ):
        """
        A pipeline for data-free calibration

        :param model: model being calibrated
        :param dataloader: loads data for calibration
        :param dataset_args: dataset arguments relevant to pipelines
        :param restructure_handler: handler prepared before modifier initialization
        :param streaming_save: accepted for composition; data-free offloads and saving
            keep their existing synchronous behavior
        :param output_dir: base checkpoint directory (unused)
        :param stage: optional recipe stage (unused)
        :param save_compressed: whether the saved checkpoint is compressed (unused)
        """
        model.__dict__.pop(AsyncWriter.MODEL_ATTRIBUTE, None)
        # some ops are still performed on the model by modifiers
        # we want those ops to occur on the GPU
        onload_device = get_main_device()

        # Materialize through the regular onload path. Callbacks can then stream
        # real weights from their offload caches instead of holding them all on GPU.
        modules = dict(model.named_modules())
        offload_kwargs = onload_and_restructure_modules(
            modules, restructure_handler, onload_device
        )
        offload_modules(modules, offload_kwargs)

        LifecycleCallbacks.calibration_start()
        LifecycleCallbacks.sequential_epoch_end(dict(model.named_modules()))
        LifecycleCallbacks.calibration_end()

        # Restore temporary conversions, then offload the restored modules again.
        modules = dict(model.named_modules())
        restructure_handler.restore_modules(modules)
        offload_modules(
            {
                name: module
                for name, module in modules.items()
                if not isinstance(module._parameters, OffloadCache)
            },
            offload_kwargs,
        )
