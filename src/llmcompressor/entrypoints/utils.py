"""
Utility functions for entrypoint pre and post-processing operations.

Provides common utility functions used by the one-shot
entrypoint. Includes model loading, configuration setup,
preprocessing steps, and post-processing operations for compression
workflows.
"""

import os
from pathlib import Path, PosixPath

from compressed_tensors import ModelCompressor
from compressed_tensors.distributed import is_source_process
from compressed_tensors.offload import from_accelerate, is_distributed
from loguru import logger
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoProcessor,
    PreTrainedModel,
)
from transformers.dynamic_module_utils import custom_object_save
from transformers.utils.quantization_config import CompressedTensorsConfig

from llmcompressor.args import (
    DatasetArguments,
    ModelArguments,
    RecipeArguments,
)
from llmcompressor.core import active_session, reset_session
from llmcompressor.logger import configure_distributed_logger
from llmcompressor.pipelines.sequential.async_writer import AsyncWriter
from llmcompressor.pytorch.model_load.helpers import (
    copy_files_from_model_cache,
    parse_dtype,
)
from llmcompressor.transformers.compression.compressed_tensors_utils import (
    _apply_expert_sparsity,
    modify_save_pretrained,
    resave_config,
    suspend_distributed_timeout,
    update_and_save_recipe,
)
from llmcompressor.transformers.compression.mtp import (
    has_mtp_in_checkpoint,
    save_mtp_tensors,
    validate_mtp_copy_source,
)
from llmcompressor.transformers.compression.processor_utils import (
    modify_save_pretrained as modify_processor_save_pretrained,
)
from llmcompressor.typing import Processor
from llmcompressor.utils import untie_word_embeddings


def pre_process(
    model_args: ModelArguments,
    dataset_args: DatasetArguments,
    output_dir: str | None,
):
    """
    Prepares the model and tokenizer/processor for calibration.
    - Initializes the model if it's specified as a path or string.
    - Applies patches to fix tied tensor issues and modifies `save_pretrained`
        behavior.
    - Initializes the processor if specified as a path or `None`.
    - Sets the minimum tokens per module if `dataset_args` are provided.
    Raises:
        FileNotFoundError: If the model or processor path is invalid.
    """
    # Detect distributed, update logger
    if is_distributed():
        configure_distributed_logger()

    # Initialize model
    if isinstance(model_args.model, (str, PosixPath)):
        model = initialize_model_from_path(model_args)
        model_args.model = model

    # Initialize processor if dataset provided
    if isinstance(model_args.processor, (str, type(None))):
        try:
            model_args.processor = initialize_processor_from_path(
                model_args, model_args.model
            )
        except Exception as e:
            if dataset_args.is_dataset_provided():
                raise RuntimeError(
                    "An error occurred when attempting to initialize "
                    "model processor, which is required when a dataset "
                    "is provided. To resolve, create and pass in a "
                    "processor directly to `oneshot`/`train`."
                ) from e
            elif output_dir:
                logger.warning(
                    "Model processor could not be auto-initialized and "
                    "will not be saved along with the model. To resolve, "
                    "create and pass in a processor directly to "
                    f"`oneshot`/`train`.\nInitialization Error: {e}"
                )

    # untie tie_word_embeddings weights
    if not model_args.tie_word_embeddings:
        untie_word_embeddings(model_args.model)

    # if the model was loaded with accelerate offloading, convert to CT offloading
    if hasattr(model_args.model, "hf_device_map"):
        from_accelerate(model_args.model)

    # wrap model.save_pretrained
    modify_save_pretrained(model_args.model)

    # wrap processor.save_pretrained to preserve the original
    # tokenizer/processor files on save
    if hasattr(model_args.processor, "save_pretrained"):
        modify_processor_save_pretrained(model_args.processor)


def post_process(
    model_args: ModelArguments | None = None,
    recipe_args: RecipeArguments | None = None,
    output_dir: str | None = None,
):
    """
    Saves the model and tokenizer/processor to the output directory if model_args,
    output_dir is provided.

    If the `output_dir` is not the default directory, the method resets lifecycle
    actions. The model is saved in a compressed format if specified in `model_args`.
    Additionally, the tokenizer or processor, if available, is also saved.

    Raises:
        ValueError: If saving fails due to an invalid `output_dir` or other issues.
    """
    if model_args is not None and output_dir is not None:
        if recipe_args is not None and getattr(recipe_args, "stage", None) is not None:
            output_dir = os.path.join(output_dir, recipe_args.stage)
            os.makedirs(output_dir, exist_ok=True)
            logger.info(f"[Save] Stage detected. Updating output_dir to {output_dir}")

        staged_index = active_session().state.streaming_checkpoint_index
        if staged_index is None:
            model_args.model.save_pretrained(
                output_dir, save_compressed=model_args.save_compressed
            )
        else:
            if Path(staged_index).parent != Path(output_dir).expanduser().resolve():
                raise ValueError(
                    f"Streaming checkpoint must be saved to {Path(staged_index).parent}"
                )
            with suspend_distributed_timeout():
                if is_source_process():
                    try:
                        source_mtp = None
                        if has_mtp_in_checkpoint(model_args.model) and not hasattr(
                            model_args.model, "mtp"
                        ):
                            source_mtp = validate_mtp_copy_source(model_args.model)
                        _save_streaming_metadata(model_args.model, output_dir)
                        AsyncWriter.publish_index(staged_index)
                        if source_mtp is not None:
                            logger.info(
                                "Use load_context(load_mtp=True) to quantize MTP "
                                "when supported by Transformers."
                            )
                            save_mtp_tensors(
                                model_args.model, output_dir, source_mtp=source_mtp
                            )
                    except BaseException:
                        AsyncWriter.discard_index(staged_index)
                        raise

        if model_args.processor is not None:
            model_args.processor.save_pretrained(output_dir)

    # Reset the one-time-use session upon completion
    if recipe_args is not None and recipe_args.clear_sparse_session:
        reset_session()


def _save_streaming_metadata(model: PreTrainedModel, output_dir: str) -> None:
    """Save model metadata after streaming has written its tensor shards."""
    compressor = ModelCompressor.from_pretrained_model(model)
    if hasattr(model, "_moe_sparsity_config"):
        compressor.quantization_config = _apply_expert_sparsity(
            model, compressor.quantization_config
        )

    model.config.dtype = str(model.dtype).removeprefix("torch.")
    model.config.architectures = [model.__class__.__name__.removeprefix("FSDP")]
    if model.is_remote_code():
        custom_object_save(model, output_dir, config=model.config)
    model.config.save_pretrained(output_dir)
    if model.can_generate():
        model.generation_config.save_pretrained(output_dir)

    resave_config(model.config, output_dir)
    compressor.update_config(output_dir)
    update_and_save_recipe(model.name_or_path, output_dir)
    copy_files_from_model_cache(model, output_dir)


def initialize_model_from_path(
    model_args: ModelArguments,
) -> PreTrainedModel:
    # Load pretrained model
    # The .from_pretrained methods guarantee that only one local process can
    # concurrently download model & vocab.
    model_path = model_args.model
    config = AutoConfig.from_pretrained(
        model_args.config_name if model_args.config_name else model_path,
        cache_dir=None,
        revision=model_args.model_revision,
        trust_remote_code=model_args.trust_remote_code_model,
    )

    last_checkpoint = None

    model_path = (
        last_checkpoint or model_args.model
        if hasattr(model_args, "model")
        else model_args.model_name_or_path
    )

    model_kwargs = {
        "config": config,
        "cache_dir": None,
        "revision": model_args.model_revision,
        "dtype": parse_dtype(model_args.precision),
        "trust_remote_code": model_args.trust_remote_code_model,
        # hub kernels swizzle module forwards and weight layouts, which are
        # incompatible with quantization (transformers>=5.25.0 enables them by
        # default at load time)
        "use_kernels": False,
    }

    # optimized models must be decompressed to carry out oneshot/train/etc
    q_config = getattr(config, "quantization_config", None)
    if (
        isinstance(q_config, dict)
        and q_config.get("quant_method") == "compressed-tensors"
    ) or getattr(q_config, "quant_method", None) == "compressed-tensors":
        logger.info("Found a compressed-tensors model, decompressing...")
        model_kwargs["quantization_config"] = CompressedTensorsConfig(dequantize=True)

    model = AutoModelForCausalLM.from_pretrained(model_path, **model_kwargs)
    if "sequence_length" in model_kwargs:
        model.seqlen = model_kwargs["sequence_length"]

    return model


def initialize_processor_from_path(
    model_args: ModelArguments, model: PreTrainedModel
) -> Processor:
    processor_src = model_args.processor or model.config._name_or_path
    # The use_fast=True option is not currently supported safely in Transformers
    # See: https://github.com/huggingface/transformers/pull/34836#issuecomment-2491809727  # noqa: E501
    try:
        processor = AutoProcessor.from_pretrained(
            processor_src,
            cache_dir=None,
            revision=model_args.model_revision,
            trust_remote_code=model_args.trust_remote_code_model,
        )

    except ValueError as exception:
        if any("trust_remote_code=True" in arg for arg in exception.args):
            raise ValueError(
                f"The repository for {processor_src} contains custom code which must "
                "be executed to correctly load the tokenizer/processor. You can "
                f"inspect the repository content at https://hf.co/{processor_src}.\n"
                "Please pass the argument `trust_remote_code_model=True`."
            )

        logger.debug("Could not load fast processor, loading slow processor instead")
        processor = AutoProcessor.from_pretrained(
            processor_src,
            cache_dir=None,
            revision=model_args.model_revision,
            trust_remote_code=model_args.trust_remote_code_model,
        )

    return processor
