"""
Dataset argument classes for LLM compression workflows.

This module defines dataclass-based argument containers for configuring dataset
loading, preprocessing, and calibration parameters across different dataset
sources and processing pipelines. Supports various input formats including
HuggingFace datasets, custom JSON/CSV files, and DVC-managed datasets.
"""

import warnings
from dataclasses import dataclass, field
from typing import Callable

from datasets import Dataset, DatasetDict
from torch.utils.data import DataLoader


@dataclass
class DVCDatasetArguments:
    """
    Arguments for calibration using DVC
    """

    dvc_data_repository: str | None = field(
        default=None,
        metadata={"help": "Path to repository used for dvc_dataset_path"},
    )


@dataclass
class CustomDatasetArguments(DVCDatasetArguments):
    """
    Arguments for calibration using custom datasets
    """

    dataset_path: str | None = field(
        default=None,
        metadata={
            "help": (
                "Path to the custom dataset. Supports json, csv, dvc. "
                "For DVC, the to dvc dataset to load, of format dvc://path. "
                "For csv or json, the path containing the dataset. "
            ),
        },
    )

    text_column: str = field(
        default="text",
        metadata={
            "help": (
                "Optional key to be used as the `text` input to tokenizer/processor "
                "after dataset preprocesssing"
            )
        },
    )

    remove_columns: None | str | list[str] = field(
        default=None,
        metadata={"help": "Column names to remove after preprocessing (deprecated)"},
    )

    preprocessing_func: None | str | Callable = field(
        default=None,
        metadata={
            "help": (
                "Deprecated. Preprocess and tokenize custom datasets before passing "
                "them to oneshot(); see examples/custom_dataset_example.py. "
                "This argument will be removed in a future release."
            )
        },
    )

    batch_size: int | str = field(
        default=1,
        metadata={
            "help": (
                "Calibration batch size. During calibration, LLM Compressor disables "
                "lm_head output computations to reduce memory usage from large "
                "batch sizes. Large batch sizes may result in excess padding or "
                "truncation, depending on the data_collator. Use 'auto' to size "
                "batches by tokens to fit within `gpu_memory_utilization`, grouping "
                "calibration samples of similar length. Falls back to 1 where memory "
                "cannot be estimated. Default is 1."
            )
        },
    )

    data_collator: str | Callable = field(
        default="truncation",
        metadata={
            "help": (
                "The function to use to form a batch from the dataset. Can also "
                "specify 'truncation' or 'padding' to truncate or pad non-uniform "
                "sequence lengths in a batch. Defaults to 'truncation'."
            )
        },
    )

    def __post_init__(self):
        if self.preprocessing_func is not None:
            warnings.warn(
                "`preprocessing_func` is deprecated and will be removed in a future "
                "release. Preprocess and tokenize the dataset before passing it to "
                "oneshot(); see examples/custom_dataset_example.py.",
                FutureWarning,
                stacklevel=3,
            )

        # defined on DatasetArguments; read here so the warning points at the caller
        if getattr(self, "min_tokens_per_module", None) is not None:
            warnings.warn(
                "`min_tokens_per_module` is deprecated, has no effect, and will be "
                "removed in a future release.",
                FutureWarning,
                stacklevel=3,
            )

        self.validate()

    def validate(self):
        """
        Raise a ValueError if any argument has an invalid value. Subclasses extend this
        rather than `__post_init__`, so that the deprecation warning above keeps
        pointing at the caller
        """


@dataclass
class DatasetArguments(CustomDatasetArguments):
    """
    Arguments pertaining to what data we are going to use for
    calibration

    Using `HfArgumentParser` we can turn this class into argparse
    arguments to be able to specify them on the command line
    """

    dataset: str | Dataset | DatasetDict | DataLoader | None = field(
        default=None,
        metadata={
            "help": (
                "The dataset to use for calibration. Supports a dataset name "
                "(str, via the datasets library), a DatasetDict from HF, or a "
                "pre-built PyTorch DataLoader."
            )
        },
    )
    dataset_config_name: str | None = field(
        default=None,
        metadata={
            "help": ("The configuration name of the dataset to use"),
        },
    )
    max_seq_length: int | None = field(
        default=None,
        metadata={
            "help": "The maximum total input sequence length after tokenization. "
            "Sequences longer than this will be truncated, sequences shorter will "
            "be padded. If None, no truncation is applied (tokenizer uses its "
            "model_max_length)."
        },
    )
    concatenate_data: bool = field(
        default=False,
        metadata={
            "help": "Whether or not to concatenate datapoints to fill max_seq_length"
        },
    )
    raw_kwargs: dict = field(
        default_factory=dict,
        metadata={"help": "Additional keyboard args to pass to datasets load_data"},
    )
    splits: None | str | list[str] | dict[str, str] = field(
        default=None,
        metadata={
            "help": (
                "Optional dataset split selector. Passing a string like 'train' or "
                "'train[:50%%]' is strongly recommended. Legacy dict input is "
                "deprecated and only supported for calibration compatibility "
                "(for example: {'calibration': 'train[:50%%]'})."
            )
        },
    )
    num_calibration_samples: int | None = field(
        default=512,
        metadata={"help": "Number of samples to use for one-shot calibration"},
    )
    shuffle_calibration_samples: bool = field(
        default=True,
        metadata={
            "help": "whether to shuffle the dataset before selecting calibration data"
        },
    )
    streaming: bool | None = field(
        default=False,
        metadata={"help": "True to stream data from a cloud dataset"},
    )
    overwrite_cache: bool = field(
        default=False,
        metadata={"help": "Overwrite the cached preprocessed datasets or not."},
    )
    preprocessing_num_workers: int | None = field(
        default=None,
        metadata={"help": "The number of workers to use for dataset processing."},
    )
    pad_to_max_length: bool = field(
        default=False,
        metadata={
            "help": "Whether to pad all samples to `max_seq_length`. If False, "
            "will pad the samples dynamically when batching to the maximum length "
            "in the batch (which can be faster on GPU but will be slower on TPU)."
        },
    )
    min_tokens_per_module: float | None = field(
        default=None,
        metadata={
            "help": (
                "Deprecated and has no effect. This argument is not read "
                "anywhere and will be removed in a future release."
            ),
        },
    )
    moe_calibrate_all_experts: bool = field(
        default=True,
        metadata={
            "help": (
                "Whether to calibrate all experts during MoE model calibration. "
                "When True, all experts will see all tokens during calibration, "
                "ensuring proper quantization statistics for all experts. "
                "When False, only routed experts will be used. "
                "Only relevant for MoE models. Default is True."
            ),
        },
    )
    lazy_linearization: bool = field(
        default=True,
        metadata={
            "help": "Linearize MoE experts when their subgraph is onloaded. "
            "Sequential targets must keep each experts block intact. "
            "Set False to linearize upfront and allow expert-level targets. "
            "Default True."
        },
    )
    # --- pipeline arguments --- #
    pipeline: str | None = field(
        default="independent",
        metadata={
            "help": "Calibration pipeline used to calibrate model"
            "Options: ['basic', 'datafree', 'sequential', independent]"
        },
    )
    tracing_ignore: list[str] = field(
        default_factory=lambda: [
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
        metadata={
            "help": "List of functions to ignore during tracing, either "
            "{module}.{method_name} or {function_name}"
        },
    )
    sequential_targets: list[str] | None = field(
        default=None,
        metadata={
            "help": "List of layer targets for the sequential pipeline. "
            "This is typically a single DecoderLayer. "
            "Not specifying this argument will cause the sequential pipeline to "
            "default to using the `no_split_params` specified by the HF model "
            "definition"
        },
    )
    sequential_offload_device: str = field(
        default="cpu",
        metadata={
            "help": "Device used to offload intermediate activations between "
            "sequential layers. It is recommended to use `cuda:1` if using more "
            "than one gpu. Default is cpu."
        },
    )
    sequential_targets_per_subgraph: int | str = field(
        default=1,
        metadata={
            "help": "Number of sequential targets to include per subgraph. "
            "Higher values use more VRAM but are faster to calibrate. Use 'auto' to "
            "group as many consecutive targets as fit within "
            "`gpu_memory_utilization`. Default is 1."
        },
    )
    gpu_memory_utilization: float = field(
        default=0.9,
        metadata={
            "help": "Only used when sequential_targets_per_subgraph='auto' or "
            "batch_size='auto'. Fraction "
            "of the GPU's total memory that sequential calibration may use. Memory "
            "already in use, by other processes or by modules kept onloaded for the "
            "whole calibration, counts against it. Lower it if calibration runs out "
            "of memory, which leaves more headroom for what the memory estimate "
            "misses. Default is 0.9."
        },
    )
    quantization_aware_calibration: bool = field(
        default=True,
        metadata={
            "help": "Deprecated. This argument has no effect and will be removed "
            "in a future release."
        },
    )
    propagate_error: bool = field(
        default=True,
        metadata={
            "help": "Only relevant for the sequential pipeline. If True, use quantized "
            "layer outputs as the inputs to the next sequential layer. If False, use "
            "unquantized layer outputs as the inputs to the next sequential layer. "
            "Default is True"
        },
    )
    log_sequential_error: bool = field(
        default=False,
        metadata={
            "help": "Only relevant for the sequential pipeline. If True, compute and "
            "log the SQNR between each subgraph's pre-compression and "
            "post-compression outputs, independent of propagate_error. "
            "Default is False."
        },
    )
    use_loss_mask: bool = field(
        default=False,
        metadata={
            "help": "Whether to use the 'loss_mask' field from the batch during "
            "calibration. When True, only tokens where loss_mask=1 contribute "
            "to the AWQ optimization objective, to the GPTQ Hessian, and to "
            "the REAP expert saliency and MoNe fusion statistics."
        },
    )
    dataloader_num_workers: int = field(
        default=0,
        metadata={
            "help": "Number of worker processes for data loading. Default is 0 (safe "
            "for low CPU/GPU memory). Set to 2 or more for faster calibration if you "
            "have sufficient RAM. Custom data collators may not work with "
            "multiprocessing."
        },
    )
    stage_weights_in_pinned_memory: bool = field(
        default=False,
        metadata={
            "help": "When using the sequential pipeline, stage offloaded module "
            "tensors in pinned CPU memory before onloading them to the execution "
            "device. Only moves weights. Default False."
        },
    )
    layerwise_decompression: bool = field(
        default=False,
        metadata={
            "help": "Allow decompression of compressed-tensors modules during "
            "restructuring. Default False; remaining modules that need this "
            "operation raise an error. MoE linearization decompresses its own "
            "expert weights independently of this flag."
        },
    )
    layerwise_compression: bool = field(
        default=False,
        metadata={
            "help": "When True, each layer is compressed after propagation in the "
            "sequential pipeline. Reduces peak memory by keeping only the "
            "active layer decompressed. Default False."
        },
    )

    def validate(self):
        super().validate()

        if self.batch_size != "auto" and (
            not isinstance(self.batch_size, int)
            or isinstance(self.batch_size, bool)
            or self.batch_size < 1
        ):
            raise ValueError(
                'batch_size must be a positive integer or "auto", got '
                f"{self.batch_size!r}"
            )

        targets_per_subgraph = self.sequential_targets_per_subgraph
        if targets_per_subgraph != "auto" and (
            not isinstance(targets_per_subgraph, int) or targets_per_subgraph < 1
        ):
            raise ValueError(
                "sequential_targets_per_subgraph must be a positive integer or "
                f'"auto", got {targets_per_subgraph!r}'
            )

        # both estimate the same memory budget; sizing batches and subgraphs from it
        # at the same time would double-count it
        if self.batch_size == "auto" and targets_per_subgraph == "auto":
            raise ValueError(
                'batch_size="auto" and sequential_targets_per_subgraph="auto" cannot '
                "both be used at once. Set one of them to a fixed integer."
            )

        if not 0 < self.gpu_memory_utilization <= 1:
            raise ValueError(
                "gpu_memory_utilization must be greater than 0 and at most 1, got "
                f"{self.gpu_memory_utilization}"
            )

    def is_dataset_provided(self) -> bool:
        return self.dataset is not None or self.dataset_path is not None
