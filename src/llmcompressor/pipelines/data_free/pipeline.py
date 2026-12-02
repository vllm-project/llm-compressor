from typing import TYPE_CHECKING, Optional

import torch
from compressed_tensors.offload import set_onload_device
from torch.utils.data.dataloader import DataLoader

from llmcompressor.core.session_functions import LifecycleCallbacks
from llmcompressor.pipelines.registry import CalibrationPipeline
from llmcompressor.utils.dev import get_main_device
from llmcompressor.utils.helpers import reset_hf_kernels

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
    ):
        """
        A pipeline for data-free calibration

        :param model: model being calibrated
        :param dataloader: loads data for calibration
        :param dataset_args: dataset arguments relevant to pipelines
        """
        # some ops are still performed on the model by modifiers
        # we want those ops to occur on the GPU
        # reset any hub kernels applied at load time (transformers>=5.25.0 default)
        # before the model is wrapped for offloading: swapping kernelized forwards
        # after offload wrappers are in place breaks them
        reset_hf_kernels(model)
        onload_device = get_main_device()
        set_onload_device(model, onload_device)

        LifecycleCallbacks.calibration_start()
        LifecycleCallbacks.sequential_epoch_end(dict(model.named_modules()))
        LifecycleCallbacks.calibration_end()
