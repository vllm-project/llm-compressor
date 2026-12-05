"""
Oneshot compression entrypoint for post-training model optimization.

Provides the main oneshot compression entry point for applying
quantization, pruning, and other compression techniques to pre-trained
models without additional training. Supports calibration-based compression
with various pipeline configurations for efficient model optimization.
"""

from __future__ import annotations

import copy
import os
from contextlib import ExitStack, suppress
from datetime import datetime
from functools import wraps
from pathlib import Path
from typing import TYPE_CHECKING, Callable

from compressed_tensors.base import (
    QUANTIZATION_CONFIG_NAME,
    QUANTIZATION_METHOD,
    QUANTIZATION_METHOD_NAME,
)
from compressed_tensors.distributed import is_distributed
from compressed_tensors.offload import set_onload_device
from compressed_tensors.utils import getattr_chain, match_named_modules
from loguru import logger
from torch.utils.data import DataLoader
from transformers import (
    AutoConfig,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    ProcessorMixin,
)

from llmcompressor.args import parse_args
from llmcompressor.core.session_functions import active_session
from llmcompressor.datasets import get_calibration_dataloader
from llmcompressor.entrypoints.utils import post_process, pre_process
from llmcompressor.modeling.moe.context import moe_calibration_context
from llmcompressor.modeling.moe.linearize import get_non_linearized_moes, linearize_moe
from llmcompressor.modifiers.quantization.quantization.mixin import QuantizationMixin
from llmcompressor.pipelines import CalibrationPipeline
from llmcompressor.pipelines.sequential.async_cache import detach_async_writer
from llmcompressor.pipelines.sequential.async_writer import AsyncWriter
from llmcompressor.pipelines.sequential.restructure import (
    RestructureHandler,
)
from llmcompressor.recipe import Recipe
from llmcompressor.transformers.compression.mtp import (
    has_mtp_in_checkpoint,
    validate_mtp_copy_source,
)
from llmcompressor.utils.dev import get_main_device
from llmcompressor.utils.helpers import (
    disable_hf_kernels,
    use_eager_attention,
)

__all__ = ["Oneshot", "oneshot"]


if TYPE_CHECKING:
    from datasets import Dataset, DatasetDict

    from llmcompressor.recipe import RecipeInput


TOKENIZERS_PARALLELISM_ENV = "TOKENIZERS_PARALLELISM"


class Oneshot:
    """
    Class responsible for carrying out one-shot calibration on a pretrained model.

    This class handles the entire lifecycle of one-shot calibration, including
    preprocessing (model and tokenizer/processor initialization), model optimization
    (quantization or sparsification), and postprocessing (saving outputs). The
    instructions for model optimization can be specified by using a recipe.

    - **Input Keyword Arguments:**
        `kwargs` are parsed into:
        - `model_args`: Arguments for loading and configuring a pretrained model
          (e.g., `AutoModelForCausalLM`).
        - `dataset_args`: Arguments for dataset-related configurations, such as
          calibration dataloaders.
        - `recipe_args`: Arguments for defining and configuring recipes that specify
          optimization actions.

        Parsers are defined in `src/llmcompressor/args/`.

    - **Lifecycle Overview:**
        The oneshot calibration lifecycle consists of three steps:
        1. **Preprocessing**:
            - Instantiates a pretrained model and tokenizer/processor.
            - Ensures input and output embedding layers are untied if they share
              tensors.
            - Patches the model to include additional functionality for saving with
              quantization configurations.
        2. **Oneshot Calibration**:
            - Optimizes the model using a global `CompressionSession` and applies
              recipe-defined modifiers (e.g., `GPTQModifier`, `QuantizationModifier`)
        3. **Postprocessing**:
            - Saves the model, tokenizer/processor, and configuration to the specified
              `output_dir`.

    - **Usage:**
        ```python
        oneshot = Oneshot(model=model, recipe=recipe, dataset=dataset)
        oneshot()

        # Access the processed components
        model = oneshot.model
        processor = oneshot.processor
        recipe = oneshot.recipe
        ```

    Methods:
        __init__(**kwargs):
            Initializes the `Oneshot` object by parsing input arguments, performing
            preprocessing, and setting instance attributes.

        __call__(**kwargs):
            Performs the one-shot calibration process by preparing a calibration
            dataloader, applying recipe modifiers to the model, and executing
            postprocessing steps.

        save():
            Saves the calibrated model and tokenizer/processor to the specified
            `output_dir`. Supports saving in compressed formats based on model
            arguments.

        apply_recipe_modifiers(calibration_dataloader, **kwargs):
            Applies lifecycle actions (e.g., `initialize`, `finalize`) using modifiers
            defined in the recipe. Each action is executed via the global
            `CompressionSession`.

    """

    @staticmethod
    def handle_error(func: Callable) -> Callable:
        """
        Decorator which removes the file log handler added for this run if `func`
        raises, so that later runs in the same process do not write to this run's
        log file
        """

        @wraps(func)
        def wrapper(self: Oneshot, *args, **kwargs):
            try:
                return func(self, *args, **kwargs)
            except BaseException:
                self._remove_log_handler()
                raise

        return wrapper

    @handle_error
    def __init__(
        self,
        log_dir: str | None = None,
        **kwargs,
    ):
        """
        Initializes the `Oneshot` class with provided arguments.

        Parses the input keyword arguments into `model_args`, `dataset_args`, and
        `recipe_args`. Performs preprocessing to initialize the model and
        tokenizer/processor.

        :param model_args: ModelArguments parameters, responsible for controlling
            model loading and saving logic
        :param dataset_args: DatasetArguments parameters, responsible for controlling
            dataset loading, preprocessing and dataloader loading
        :param recipe_args: RecipeArguments parameters, responsible for containing
            recipe-related parameters
        :param output_dir: Path to save the output model after carrying out oneshot
        :param log_dir: Path to save logs during oneshot run.
            Nothing is logged to file if None.
        """
        # File log handler added for this run, removed when the run ends
        self._log_handler_id = None

        # Warn if oneshot is called with `torchrun` but did not call `init_dist`
        if "TORCHELASTIC_RUN_ID" in os.environ and not is_distributed():
            logger.warning(
                "Detected torchrun environment, but no distributed process group was "
                "found. If you intended to run with distributed data parallelism, "
                "call 'compressed_tensors.offload.init_dist()' before calling oneshot."
            )

        # Disable tokenizer parallelism to prevent warning when using
        # multiprocessing for dataset preprocessing. The warning occurs because
        # FastTokenizer's internal threading conflicts with dataset.map's num_proc.
        # See: https://github.com/vllm-project/llm-compressor/issues/2007
        if TOKENIZERS_PARALLELISM_ENV not in os.environ:
            os.environ[TOKENIZERS_PARALLELISM_ENV] = "false"
            logger.warning(
                "Disabling tokenizer parallelism due to threading conflict between "
                "FastTokenizer and Datasets. Set "
                f"{TOKENIZERS_PARALLELISM_ENV}=false to "
                "suppress this warning."
            )

        # Set up file logging (no default files):
        # 1) If LLM_COMPRESSOR_LOG_FILE is set, log to that file.
        # 2) Else, if an explicit log_dir is provided, create a timestamped file there.
        log_file = os.environ.get("LLM_COMPRESSOR_LOG_FILE", "").strip()
        if log_file:
            p = Path(log_file).expanduser()
            p.parent.mkdir(parents=True, exist_ok=True)
            self._log_handler_id = logger.add(
                str(p),
                level="DEBUG",
            )
        elif log_dir:
            os.makedirs(log_dir, exist_ok=True)
            date_str = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
            self._log_handler_id = logger.add(
                f"{log_dir}/oneshot_{date_str}.log",
                level="DEBUG",
            )

        self.use_eager_attention = kwargs.pop("use_eager_attention", False)
        model_args, dataset_args, recipe_args, output_dir = parse_args(**kwargs)

        self.model_args = model_args
        self.dataset_args = dataset_args
        self.recipe_args = recipe_args
        self.async_writer: AsyncWriter | None = None

        if model_args.streaming_save:
            if output_dir is None:
                raise ValueError("streaming_save requires output_dir")
            if not dataset_args.layerwise_compression:
                raise ValueError("streaming_save requires layerwise_compression=True")
            if not dataset_args.pipeline == "sequential":
                raise ValueError("streaming_save requires pipeline=sequential")
            if not model_args.save_compressed:
                raise ValueError("streaming_save requires save_compressed=True")

        # Stage runs save to a stage-specific subdirectory. Resolve this once so
        # streaming shard writes and post-processing metadata share the same path.
        if output_dir is not None and recipe_args.stage is not None:
            output_dir = os.path.join(output_dir, recipe_args.stage)
            logger.info(
                f"Oneshot output_dir resolved to {output_dir} for stage "
                f"{recipe_args.stage}"
            )
        self.output_dir = output_dir

        # initialize the model and processor
        pre_process(model_args, dataset_args, output_dir)

        # Set instance attributes
        self.model = self.model_args.model
        self.processor = self.model_args.processor
        self.recipe = self.recipe_args.recipe

        if model_args.streaming_save and getattr(
            self.model, "_hf_peft_config_loaded", False
        ):
            raise ValueError("streaming_save does not support PEFT adapter checkpoints")

        self.validate_model(self.model)

    @handle_error
    def __call__(self):
        """
        Performs one-shot calibration.

        This method prepares a calibration dataloader using dataset arguments and
        applies recipe-based modifiers to optimize the model. The lifecycle actions
        are executed sequentially, and the modified model is saved during
        postprocessing.

        """

        try:
            calibration_dataloader = get_calibration_dataloader(
                self.dataset_args, self.processor
            )
            self.apply_recipe_modifiers(
                calibration_dataloader=calibration_dataloader,
                recipe_stage=self.recipe_args.stage,
            )
            post_process(
                model_args=self.model_args,
                recipe_args=self.recipe_args,
                output_dir=self.output_dir,
                async_writer=self.async_writer,
            )
            if self.async_writer is not None:
                # The source rank closes during publish; other ranks only use the
                # shared worker for their local offload-cache writes.
                self.async_writer.close()
            self._remove_log_handler()
        except BaseException:
            if self.async_writer is not None:
                self.async_writer.abort()
            raise
        finally:
            if self.async_writer is not None and not self.async_writer.streaming_save:
                detach_async_writer(self.model, self.async_writer)

    def _remove_log_handler(self):
        """
        Remove the file log handler added for this run, if any
        """
        if self._log_handler_id is not None:
            # the handler may have already been removed, e.g. by `logger.remove()`
            with suppress(ValueError):
                logger.remove(self._log_handler_id)
            self._log_handler_id = None

    def apply_recipe_modifiers(
        self,
        calibration_dataloader: DataLoader | None,
        recipe_stage: str | None = None,
    ):
        """
        Applies recipe modifiers to the model during the lifecycle.

        The modifiers are defined in the recipe and executed via lifecycle actions
        (`initialize`, `finalize`) through the global `CompressionSession`.


        :param: calibration_dataloader: Dataloader for calibration data.

        Raises:
            RuntimeError: If any modifier fails during execution.
        """

        session = active_session()
        session.reset()
        session.state.async_writer = None

        # disable any hf hub kernels applied at load time (the
        # transformers>=5.25.0 default) before the model is touched by
        # modifiers or wrapped by a pipeline: the offload wrappers capture
        # the forwards they find in place, and swapping kernelized forwards
        # after they are wrapped breaks them
        disable_hf_kernels(self.model)

        if (
            not self.dataset_args.lazy_linearization
            and len(get_non_linearized_moes(self.model)) > 0
        ):
            logger.warning(
                "Detected an MoE model which has not been linearized. First load "
                "model `with llmcompressor.modeling.moe.linearize.load_quantizable_moe`"
                " before passing to `oneshot`. Falling back to post-load linearization."
            )
            linearize_moe(self.model)

        # Dispatch real weights once; meta conversion retains these caches on sources.
        set_onload_device(self.model, get_main_device())
        restructure_handler = RestructureHandler(
            self.model,
            layerwise_decompression=self.dataset_args.layerwise_decompression,
        )
        restructure_handler.convert_model_to_meta()
        restructure_handler.apply_restructuring()

        # (Helen INFERENG-661): validate recipe modifiers before initialization
        # Apply calibration contexts for the entire calibration process
        with ExitStack() as stack:
            if self.dataset_args.moe_calibrate_all_experts:
                stack.enter_context(moe_calibration_context())
            if self.use_eager_attention:
                stack.enter_context(use_eager_attention(self.model))

            # Modifiers may adjust dataset arguments in place during calibration
            # (e.g. AutoRoundModifier forces propagate_error=False). State holds a
            # copy, and the pipelines below are run with that same copy, so such
            # adjustments take effect without mutating the user's arguments
            session.state.dataset_args = copy.copy(self.dataset_args)
            session.state.layerwise_decompression = (
                self.dataset_args.layerwise_decompression
            )
            session.state.layerwise_compression = (
                self.dataset_args.layerwise_compression
            )

            session.initialize(
                model=self.model,
                start=-1,
                recipe=self.recipe,
                recipe_stage=recipe_stage,
                recipe_args=self.recipe_args.recipe_args,
                calib_data=calibration_dataloader,
                sequential_targets=self.dataset_args.sequential_targets,
                pipeline=self.dataset_args.pipeline,
            )

            user_pipeline = self.dataset_args.pipeline
            pipeline = CalibrationPipeline.from_modifiers(
                session.lifecycle.recipe.modifiers, user=user_pipeline
            )

            is_sequential = pipeline.__class__.__name__ == "SequentialPipeline"
            if self.model_args.streaming_save and not is_sequential:
                raise ValueError(
                    "streaming_save requires the sequential calibration pipeline"
                )
            if is_sequential:
                self.async_writer = AsyncWriter(
                    output_dir=self.output_dir,
                    streaming_save=self.model_args.streaming_save,
                )
                session.state.async_writer = self.async_writer

            pipeline(
                self.model,
                calibration_dataloader,
                session.state.dataset_args,
                restructure_handler=restructure_handler,
            )

        session.finalize()

    def validate_model(self, model: PreTrainedModel):
        """
        Validate that oneshot can be applied to model.
        Report decompression requirements for compressed-tensors checkpoints.
        Raise error if model is quantized with any other quant method.
        """
        if has_mtp_in_checkpoint(model) and not hasattr(model, "mtp"):
            validate_mtp_copy_source(model)
            logger.warning(
                "MTP layers are not loaded for quantization and will be copied "
                "unchanged when saving. Use load_context(load_mtp=True) "
                "to quantize them when supported by Transformers."
            )
        if hasattr(model, "mtp") and self.recipe:
            recipe = Recipe.create_instance(
                self.recipe, target_stage=self.recipe_args.stage
            )
            for modifier in recipe.modifiers:
                if (
                    isinstance(modifier, QuantizationMixin)
                    and modifier.requires_calibration_data
                    and any(
                        name.startswith("mtp.")
                        for name, _ in match_named_modules(
                            model, modifier.resolved_targets, modifier.ignore
                        )
                    )
                ):
                    # TODO: Support MTP forward execution and sequential offloading
                    # during calibration before allowing data-dependent MTP schemes.
                    raise ValueError(
                        "MTP calibration is not supported in oneshot; MTP targets "
                        "currently support data-free schemes only."
                    )
        # Check on-disk config first because decompressed models
        # no longer retain quantization_config in memory
        config = AutoConfig.from_pretrained(
            model.config.name_or_path,
            trust_remote_code=self.model_args.trust_remote_code_model,
        )
        qconfig = getattr_chain(config, QUANTIZATION_CONFIG_NAME, None)
        quant_method = (
            qconfig.get(QUANTIZATION_METHOD_NAME, None) if qconfig is not None else None
        )

        # Fall back to in-memory config for models with
        # quantization_config set programmatically
        resolution = (
            "To resolve, load a full-precision checkpoint instead, or dequantize the "
            "checkpoint first with the compressed-tensors convert_checkpoint entrypoint"
            " -- https://github.com/vllm-project/compressed-tensors/blob/"
            "main/examples/convert_checkpoint/kimi_k26_example.py"
        )
        if quant_method is None:
            return

        elif quant_method == QUANTIZATION_METHOD:
            logger.warning(
                "Detected a model already quantized in the `compressed-tensors` "
                "format. Modules requiring the general decompression transform "
                "require layerwise_decompression=True. MoE linearization "
                "decompresses its own expert weights independently of this flag."
            )
        else:
            raise ValueError(
                "oneshot does not currently support models that are already quantized "
                f"in a different format ({quant_method}). {resolution}"
            )


def oneshot(
    # Model arguments
    model: str | PreTrainedModel,
    config_name: str | None = None,
    tokenizer: str | PreTrainedTokenizerBase | None = None,
    processor: str | ProcessorMixin | None = None,
    precision: str = "auto",
    tie_word_embeddings: bool = True,
    trust_remote_code_model: bool = False,
    save_compressed: bool = True,
    model_revision: str = "main",
    # Recipe arguments
    recipe: RecipeInput | None = None,
    recipe_args: list[str] | None = None,
    clear_sparse_session: bool = False,
    stage: str | None = None,
    # Dataset arguments
    dataset: str | Dataset | DatasetDict | DataLoader | None = None,
    dataset_config_name: str | None = None,
    dataset_path: str | None = None,
    splits: str | list[str] | dict[str, str] | None = None,
    batch_size: int = 1,
    data_collator: str | Callable = "truncation",
    num_calibration_samples: int = 512,
    shuffle_calibration_samples: bool = True,
    max_seq_length: int | None = None,
    pad_to_max_length: bool = False,
    text_column: str = "text",
    concatenate_data: bool = False,
    streaming: bool = False,
    overwrite_cache: bool = False,
    preprocessing_num_workers: int | None = None,
    dataloader_num_workers: int = 0,
    min_tokens_per_module: float | None = None,
    moe_calibrate_all_experts: bool = True,
    lazy_linearization: bool = True,
    pipeline: str | None = "independent",
    use_eager_attention: bool = False,
    tracing_ignore: list[str] = [
        "_update_causal_mask",
        "create_causal_mask",
        "_update_mamba_mask",
        "make_causal_mask",
        "get_causal_mask",
        "mask_interface",
        "mask_function",
        "_prepare_4d_causal_attention_mask",
        "_prepare_fsmt_decoder_inputs",
        "_prepare_4d_causal_attention_mask_with_cache_position",
        "_update_linear_attn_mask",
        "project_per_layer_inputs",
        "_apply_attn_res",
    ],
    sequential_targets: list[str] | None = None,
    sequential_offload_device: str = "cpu",
    quantization_aware_calibration: bool = True,
    stage_weights_in_pinned_memory: bool = False,
    layerwise_decompression: bool = False,
    log_sequential_error: bool = False,
    # Miscellaneous arguments
    output_dir: str | None = None,
    log_dir: str | None = None,
    **kwargs,
) -> PreTrainedModel:
    """
    Performs oneshot calibration on a model.

    # Model arguments
    :param model: A pretrained model identifier from huggingface.co/models or a path
        to a local model. Required parameter.
    :param distill_teacher: Teacher model (a trained text generation model)
        for distillation.
    :param config_name: Pretrained config name or path if not the same as
        model_name.
    :param tokenizer: Pretrained tokenizer name or path if not the same as
        model_name.
    :param processor: Pretrained processor name or path if not the same as
        model_name.
    :param precision: Precision to cast model weights to, default to auto.
    :param tie_word_embeddings: Whether the model's input and output word embeddings
        should be left tied if possible. False means always untie.
    :param trust_remote_code_model: Whether to allow for custom models to execute
        their own modeling files.
    :param save_compressed: Whether to compress quantized weights during save.
    :param model_revision: The specific model version to use (can be branch name,
        tag, or commit id).

    # Recipe arguments
    :param recipe: A LLM Compressor recipe. Accepts a path (or list
        of paths) to recipe YAML file(s), a Modifier instance (or
        list), or a Recipe object (or list).
    :param recipe_args: List of recipe arguments to evaluate, in the
        format "key1=value1", "key2=value2".
    :param clear_sparse_session: Whether to clear CompressionSession/
        CompressionLifecycle data between runs.
    :param stage: The stage of the recipe to use for oneshot.

    # Dataset arguments
    :param dataset: The dataset to use for calibration. Can be a dataset name
        (str, via the datasets library), a HuggingFace Dataset or DatasetDict,
        or a pre-built PyTorch DataLoader. When a DataLoader is passed, the
        internal dataset-to-dataloader conversion is skipped.
    :param dataset_config_name: The configuration name of the dataset
        to use.
    :param dataset_path: Path to a custom dataset. Supports json, csv, dvc.
    :param splits: Optional percentages of each split to download.
    :param batch_size: calibration dataset batch size. During calibration,
        LLM Compressor disables lm_head output computations to reduce memory
        usage from large calibration batch sizes. Large batch sizes may result
        excess padding or truncation, depending on the data_collator
    :param data_collator: The function to use to form a batch from the dataset. Can
        also specify 'truncation' or 'padding' to truncate or pad non-uniform sequence
        lengths in a batch. Defaults to 'truncation'.
    :param num_calibration_samples: Number of samples to use for one-shot
        calibration.
    :param shuffle_calibration_samples: Whether to shuffle the dataset before
        calibration.
    :param max_seq_length: Maximum total input sequence length after tokenization.
    :param pad_to_max_length: Whether to pad all samples to `max_seq_length`.
    :param text_column: Key to use as the `text` input to tokenizer/processor.
    :param concatenate_data: Whether to concatenate datapoints to fill
        max_seq_length.
    :param streaming: True to stream data from a cloud dataset.
    :param overwrite_cache: Whether to overwrite the cached preprocessed datasets.
    :param preprocessing_num_workers: Number of processes for dataset preprocessing.
    :param dataloader_num_workers: Number of worker processes for data loading. Default
        is 0 (safe for low CPU/GPU memory). Set to 2 or more for faster calibration if
        you have sufficient RAM. Custom data collators may not work with
        multiprocessing.
    :param min_tokens_per_module: Minimum percentage of tokens per
        module, relevant for MoE models.
    :param moe_calibrate_all_experts: Whether to calibrate all experts during MoE
        model calibration. When True, all experts will see all tokens during
        calibration, ensuring proper quantization statistics. When False, only
        routed experts will be used. Only relevant for MoE models. Default is True.
    :param lazy_linearization: Whether to linearize MoE experts when their subgraph
        is onloaded. Sequential targets must keep each lazily linearized experts block
        intact. Set False to linearize upfront and allow expert-level targets.
        Default is True.
    :param pipeline: Calibration pipeline used to calibrate model Options:
        ['basic', 'datafree', 'sequential', 'independent']
    :param use_eager_attention: Whether to force eager attention during tracing and
        calibration. By default, the model's configured attention implementation is
        used for both.
    :param tracing_ignore: List of functions to ignore during tracing, either
        {module}.{method_name} or {function_name}
    :param sequential_targets: List of layer targets for the sequential pipeline.
        This is typically a single DecoderLayer. Not specifying this argument will
        cause the sequential pipeline to default to using the `no_split_params`
        specified by the HF model definition
    :param sequential_offload_device: Device used to offload intermediate activations
        between sequential layers. It is recommended to use `cuda:1` if using more
        than one gpu. Default is cpu.
    :param quantization_aware_calibration: Deprecated. This argument has no effect
        and will be removed in a future release.
    :param stage_weights_in_pinned_memory: When using the sequential pipeline, stage
        offloaded module tensors in pinned CPU memory before onloading them to the
        execution device. Default False.
    :param layerwise_decompression: Allow decompression of compressed-tensors modules
        during restructuring. If False, restructuring raises when a module still
        needs decompression. MoE linearization decompresses its own expert weights
        independently of this flag. Default False.
    :param log_sequential_error: Only relevant for the sequential pipeline. If True,
        compute and log the SQNR between each subgraph's pre-compression
        and post-compression outputs, independent of propagate_error.
        Default is False.
    # Miscellaneous arguments
    :param output_dir: Path to save the output model after calibration.
        Nothing is saved if None.
    :param log_dir: Path to save logs during oneshot run.
        Nothing is logged to file if None.
    :return: The calibrated PreTrainedModel
    """

    # pass all args directly into Oneshot
    local_args = {
        k: v for k, v in locals().items() if k not in ("local_args", "kwargs")
    }
    one_shot = Oneshot(**local_args, **kwargs)
    one_shot()

    return one_shot.model
