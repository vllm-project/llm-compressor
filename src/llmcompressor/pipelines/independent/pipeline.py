from typing import TYPE_CHECKING

import torch
from compressed_tensors.utils import patch_attr
from loguru import logger
from torch.utils.data.dataloader import DataLoader

from llmcompressor.core import active_session
from llmcompressor.pipelines.registry import CalibrationPipeline

if TYPE_CHECKING:
    from llmcompressor.args.dataset_arguments import DatasetArguments
    from llmcompressor.modeling.restructures import RestructureHandler

__all__ = ["IndependentPipeline"]


@CalibrationPipeline.register("independent")
class IndependentPipeline(CalibrationPipeline):
    @staticmethod
    def __call__(
        model: torch.nn.Module,
        dataloader: DataLoader,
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
        Data pipeline where each modifier is assigned its own calibration epoch and data
        pipeline

        :param model: model being calibrated
        :param dataloader: loads data for calibration
        :param dataset_args: dataset arguments relevant to pipelines
        :param restructure_handler: handler prepared before modifier initialization
        :param restore: restore temporary conversions in the final child pipeline
        :param streaming_save: enable checkpoint writes only for the final modifier
        :param max_shard_size: streaming shard size or "subgraph"
        :param output_dir: base checkpoint directory
        :param stage: optional recipe-stage subdirectory
        :param save_compressed: whether the saved checkpoint is compressed
        """
        _logger = logger.patch(lambda r: r.update(function="IndependentPipeline"))

        session = active_session()
        modifiers = session.lifecycle.recipe.modifiers
        with patch_attr(session.lifecycle.recipe, "modifiers", None):
            for index, modifier in enumerate(modifiers):
                mod_type = type(modifier).__name__
                session.lifecycle.recipe.modifiers = [modifier]
                pipeline = CalibrationPipeline.from_modifiers([modifier])
                pipeline_name = pipeline.__class__.__name__
                _logger.info(f"Inferred `{pipeline_name}` for `{mod_type}`")

                is_last = index == len(modifiers) - 1
                # Later modifier passes still need unpacked weights.
                compress_last = dataset_args.layerwise_compression and is_last
                with patch_attr(dataset_args, "layerwise_compression", compress_last):
                    pipeline(
                        model,
                        dataloader,
                        dataset_args,
                        restructure_handler,
                        restore=restore and is_last,
                        streaming_save=streaming_save and is_last,
                        max_shard_size=max_shard_size,
                        output_dir=output_dir,
                        stage=stage,
                        save_compressed=save_compressed,
                    )

                # restore modifiers on exit so model can be compressed based on recipe
