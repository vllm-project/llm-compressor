from dataclasses import replace

from torch.utils.data.dataloader import DataLoader
from transformers import PreTrainedModel

from llmcompressor.args.dataset_arguments import DatasetArguments
from llmcompressor.modeling.restructures import RestructureHandler
from llmcompressor.pipelines.registry import CalibrationPipeline
from llmcompressor.pipelines.sequential import SequentialPipeline

__all__ = ["BasicPipeline", "run_calibration"]


@CalibrationPipeline.register("basic")
class BasicPipeline(CalibrationPipeline):
    @staticmethod
    def __call__(
        model: PreTrainedModel,
        dataloader: DataLoader,
        dataset_args: DatasetArguments | None,
        restructure_handler: RestructureHandler,
        *,
        restore: bool = True,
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
        """
        dataset_args = replace(
            dataset_args if dataset_args is not None else DatasetArguments(),
            sequential_targets=[""],  # root module
            sequential_targets_per_subgraph=1,
            propagate_error=False,
            log_sequential_error=False,
        )
        SequentialPipeline()(
            model, dataloader, dataset_args, restructure_handler, restore=restore
        )


def run_calibration(
    model: PreTrainedModel,
    dataloader: DataLoader,
    restructure_handler: RestructureHandler,
):
    pipeline = BasicPipeline()
    pipeline(model, dataloader, None, restructure_handler)
