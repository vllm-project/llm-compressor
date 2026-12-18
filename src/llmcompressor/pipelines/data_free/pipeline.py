from typing import TYPE_CHECKING, Optional

import torch
from compressed_tensors.offload.cache import OffloadCache
from torch.utils.data.dataloader import DataLoader

from llmcompressor.core.session_functions import LifecycleCallbacks
from llmcompressor.pipelines.registry import CalibrationPipeline
from llmcompressor.pipelines.sequential.helpers import compress_subgraph_modules
from llmcompressor.pipelines.sequential.offload import (
    onload_and_restructure_modules,
    subgraph_offload_modules,
)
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
        restore: bool = True,
        streaming_save: bool = False,
        max_shard_size: int | str = "subgraph",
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
        :param restore: restore temporary module conversions after calibration
        :param streaming_save: accepted for composition; data-free offloads and saving
            keep their existing synchronous behavior
        :param max_shard_size: streaming shard size (unused)
        :param output_dir: base checkpoint directory (unused)
        :param stage: optional recipe stage (unused)
        :param save_compressed: whether the saved checkpoint is compressed (unused)
        """
        # some ops are still performed on the model by modifiers
        # we want those ops to occur on the GPU
        onload_device = get_main_device()

        # Prepare real offloaded weights before callbacks. Materialize and offload
        # one module at a time so the whole model never accumulates on the GPU.
        offload_kwargs = {}
        for name, module in model.named_modules():
            modules = {name: module}
            offload_kwargs.update(
                onload_and_restructure_modules(
                    modules, restructure_handler, onload_device
                )
            )
            subgraph_offload_modules(modules, offload_kwargs, async_offload=False)

        LifecycleCallbacks.calibration_start()
        LifecycleCallbacks.sequential_epoch_end(dict(model.named_modules()))
        LifecycleCallbacks.calibration_end()

        modules = dict(model.named_modules())
        if dataset_args.layerwise_compression:
            compress_subgraph_modules(modules)

        if restore:
            # Restore temporary conversions, then offload the restored modules again.
            restructure_handler.restore_modules(modules)
            subgraph_offload_modules(
                {
                    name: module
                    for name, module in modules.items()
                    if not isinstance(module._parameters, OffloadCache)
                },
                offload_kwargs,
                async_offload=False,
            )
