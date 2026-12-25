from dataclasses import replace

import torch
from torch.utils.data.dataloader import DataLoader

from llmcompressor.args.dataset_arguments import DatasetArguments
from llmcompressor.modeling.restructures import RestructureHandler
from llmcompressor.pipelines.registry import CalibrationPipeline
from llmcompressor.pipelines.sequential import SequentialPipeline

__all__ = ["BasicPipeline", "run_calibration"]


@CalibrationPipeline.register("basic")
class BasicPipeline(CalibrationPipeline):
    @staticmethod
    def __call__(
        model: torch.nn.Module,
        dataloader: DataLoader,
        dataset_args: DatasetArguments | None,
        restructure_handler: RestructureHandler,
        *,
        restore: bool = True,
        streaming_save: bool = False,
        max_shard_size: int | str = "subgraph",
        output_dir: str | None = None,
        stage: str | None = None,
        save_compressed: bool = True,
    ):
        """
        Run a basic data pipeline.

        Calibrate the entire model as a single sequential subgraph, without tracing
        its forward method or propagating compression error between layers.

        :param model: model being calibrated
        :param dataloader: loads data for calibration
        :param dataset_args: dataset arguments relevant to pipelines
        :param restructure_handler: handler prepared before modifier initialization
        :param restore: restore temporary module conversions after calibration
        :param streaming_save: write checkpoint shards during the final calibration pass
        :param max_shard_size: streaming shard size or "subgraph"
        :param output_dir: base checkpoint directory
        :param stage: optional recipe-stage subdirectory
        :param save_compressed: whether the saved checkpoint is compressed
        """
        dataset_args = replace(
            dataset_args if dataset_args is not None else DatasetArguments(),
            sequential_targets=[""],  # root module
            sequential_targets_per_subgraph=1,
            propagate_error=False,
            log_sequential_error=False,
        )
        SequentialPipeline()(
            model,
            dataloader,
            dataset_args,
            restructure_handler,
            restore=restore,
            streaming_save=streaming_save,
            max_shard_size=max_shard_size,
            output_dir=output_dir,
            stage=stage,
            save_compressed=save_compressed,
        )


def run_calibration(
    model: torch.nn.Module,
    dataloader: DataLoader,
    restructure_handler: RestructureHandler,
):
    pipeline = BasicPipeline()
    pipeline(model, dataloader, None, restructure_handler)
