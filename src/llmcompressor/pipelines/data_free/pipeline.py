from typing import TYPE_CHECKING, Optional

import torch
from compressed_tensors.offload.store import TensorStore
from torch.utils.data.dataloader import DataLoader

from llmcompressor.core.session_functions import LifecycleCallbacks
from llmcompressor.modifiers.quantization.calibration import register_qparam_homes
from llmcompressor.pipelines.registry import CalibrationPipeline
from llmcompressor.pipelines.sequential.helpers import compress_subgraph_modules
from llmcompressor.utils.dev import get_main_device

if TYPE_CHECKING:
    from llmcompressor.args.dataset_arguments import DatasetArguments

__all__ = ["DataFreePipeline"]


@CalibrationPipeline.register("datafree")
class DataFreePipeline(CalibrationPipeline):
    @staticmethod
    def __call__(
        model: torch.nn.Module,
        dataloader: Optional[DataLoader],
        dataset_args: "DatasetArguments",
        store: "TensorStore",
        *,
        restore: bool = True,
    ):
        """
        A pipeline for data-free calibration

        :param model: model being calibrated
        :param dataloader: loads data for calibration
        :param dataset_args: dataset arguments relevant to pipelines
        :param store: tensor store holding the homes of the model's tensors
        :param restore: restore temporary module conversions after calibration
        """
        # some ops are still performed on the model by modifiers
        # we want those ops to occur on the GPU
        onload_device = get_main_device()

        # qparams were created on meta during modifier initialization
        register_qparam_homes(model, store)

        # Modifiers which edit weights at calibration start onload what they edit
        LifecycleCallbacks.calibration_start()

        # Stream the model through the device, one group of modules at a time, so
        # the whole model never accumulates on the GPU. Modules derived together
        # (such as linearized experts) are onloaded together.
        named = {module: name for name, module in model.named_modules()}
        for group in store.derivation_groups(named):
            modules = {named[module]: module for module in group}
            with store.onload(modules.values(), onload_device, finalize=restore):
                LifecycleCallbacks.sequential_epoch_end(modules)
                if dataset_args.layerwise_compression:
                    compress_subgraph_modules(modules)

        LifecycleCallbacks.calibration_end()
