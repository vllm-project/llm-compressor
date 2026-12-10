import contextlib
import logging
import os
import tempfile
from functools import wraps

import torch
from compressed_tensors.offload import dispatch_model, load_offloaded_model
from compressed_tensors.utils import deprecated, patch_attr
from huggingface_hub import snapshot_download
from loguru import logger
from safetensors.torch import save_file
from transformers import (
    AutoModelForCausalLM,
    AutoProcessor,
    AutoTokenizer,
    PreTrainedModel,
)
from transformers.conversion_mapping import extract_weight_conversions_for_model

from llmcompressor.typing import Processor

try:
    # Transformers < v5 support
    from transformers.modeling_utils import TORCH_INIT_FUNCTIONS
except ImportError:
    # Transformers v5 support
    from transformers.initialization import TORCH_INIT_FUNCTIONS
from transformers.utils import SAFE_WEIGHTS_INDEX_NAME, WEIGHTS_INDEX_NAME

__all__ = [
    "skip_weights_download",
    "patch_transformers_logger_level",
    "get_main_device",
    "get_high_precision",
    "dispatch_for_generation",
    "load_context",
]


@contextlib.contextmanager
def _disable_hub_kernels_on_load(
    model_cls: type[PreTrainedModel] = AutoModelForCausalLM,
):
    """
    Context manager under which `from_pretrained` defaults to loading models
    without hf hub kernels (`use_kernels=False`).

    transformers>=5.25.0 enables hub kernels by default at load time, which both
    crashes loads which resolve to the meta device (e.g. non-source distributed
    ranks and `device_map="meta"`) and swaps module forwards with kernel
    implementations, bypassing the hooks and autowrapping added by LLM Compressor.
    An explicit `use_kernels` value passed by the caller is respected.
    """
    original_from_pretrained = model_cls.from_pretrained

    @classmethod
    @wraps(original_from_pretrained)
    def patched(cls, *args, **kwargs):
        kwargs.setdefault("use_kernels", False)
        return original_from_pretrained.__func__(cls, *args, **kwargs)

    with patch_attr(model_cls, "from_pretrained", patched):
        yield


@contextlib.contextmanager
def _preserve_original_processor_files(
    processor_cls: type[Processor] | tuple[type[Processor], ...],
):
    """
    Context manager under which processors loaded with
    `processor_cls.from_pretrained` have their `save_pretrained` wrapped to
    preserve the original tokenizer/processor files on save (see
    `processor_utils.modify_save_pretrained`)
    """
    from llmcompressor.transformers.compression.processor_utils import (
        modify_save_pretrained,
    )

    if not isinstance(processor_cls, tuple):
        processor_cls = (processor_cls,)

    def patch_processor_cls(cls: type[Processor]):
        original_from_pretrained = cls.from_pretrained

        @classmethod
        @wraps(original_from_pretrained)
        def patched(cls_, *args, **kwargs):
            processor = original_from_pretrained.__func__(cls_, *args, **kwargs)
            if hasattr(processor, "save_pretrained"):
                modify_save_pretrained(processor)
            return processor

        return patch_attr(cls, "from_pretrained", patched)

    with contextlib.ExitStack() as stack:
        for cls in processor_cls:
            stack.enter_context(patch_processor_cls(cls))
        yield


@contextlib.contextmanager
def load_context(
    model_cls: type[PreTrainedModel] = AutoModelForCausalLM,
    processor_cls: type[Processor] | tuple[type[Processor], ...] | None = (
        AutoProcessor,
        AutoTokenizer,
    ),
    *,
    load_mtp: bool = True,
):
    """
    Context manager for loading HuggingFace models with both offloading and
    MoE linearization support.

    This context manager combines `load_offloaded_model` and `load_quantizable_moe`
    contexts to provide a unified interface for loading models that may require
    either or both capabilities. Models are loaded without hf hub kernels, which
    are incompatible with quantization (see `_disable_hub_kernels_on_load`)

    Processors (including tokenizers) loaded under this context have their
    `save_pretrained` wrapped to preserve the original tokenizer/processor
    files on save, discarding any in-memory modifications made during a
    compression run (see `processor_utils.modify_save_pretrained`)

    :param model_cls: The model class to patch, defaults to AutoModelForCausalLM
    :param processor_cls: The processor class(es) to patch, defaults to
        `(AutoProcessor, AutoTokenizer)`. Pass None to disable processor patching
    :param load_mtp: Load Transformers-supported MTP layers before MoE conversion
        and distributed offloading. Defaults to True. MTP calibration is not yet
        supported.
    """
    from llmcompressor.modeling.restructures.moe.linearize import load_quantizable_moe
    from llmcompressor.transformers.compression.mtp import (
        _finalize_mtp_weight_conversions,
        load_with_mtp_model,
    )

    with contextlib.ExitStack() as stack:
        # entered first so that it is the innermost patch: the default is applied
        # just before the unpatched `from_pretrained`, after the loaders below
        # have resolved device maps (including meta devices for non-source ranks)
        stack.enter_context(_disable_hub_kernels_on_load(model_cls))
        if load_mtp:
            stack.enter_context(load_with_mtp_model(model_cls))
        stack.enter_context(load_offloaded_model(model_cls))
        stack.enter_context(load_quantizable_moe(model_cls))
        if load_mtp:
            stack.enter_context(_finalize_mtp_weight_conversions(model_cls))
        if processor_cls is not None:
            stack.enter_context(_preserve_original_processor_files(processor_cls))
        yield


@contextlib.contextmanager
def skip_weights_download(model_class: type[PreTrainedModel] = AutoModelForCausalLM):
    """
    Context manager under which models are initialized without having to download
    the model weight files. This differs from `init_empty_weights` in that weights are
    allocated on to assigned devices with random values, as opposed to being on the meta
    device. Models are also loaded without hf hub kernels, which are incompatible with
    quantization (see `_disable_hub_kernels_on_load`)

    :param model_class: class to patch, defaults to `AutoModelForCausalLM`
    """
    original_fn = model_class.from_pretrained
    weights_files = [
        "*.bin",
        "*.safetensors",
        "*.pth",
        SAFE_WEIGHTS_INDEX_NAME,
        WEIGHTS_INDEX_NAME,
        "*.msgpack",
        "*.pt",
    ]

    @classmethod
    def patched(cls, *args, **kwargs):
        nonlocal tmp_dir

        # intercept model stub
        model_stub = args[0] if args else kwargs.pop("pretrained_model_name_or_path")

        # download files into tmp dir
        os.makedirs(tmp_dir, exist_ok=True)
        snapshot_download(
            repo_id=model_stub, local_dir=tmp_dir, ignore_patterns=weights_files
        )

        # make an empty weights file to avoid errors
        weights_file_path = os.path.join(tmp_dir, "model.safetensors")
        save_file({}, weights_file_path, metadata={"format": "pt"})

        # load from tmp dir without hf hub kernels, which crash on meta devices and
        # bypass the hooks and autowrapping added by LLM Compressor
        kwargs.setdefault("use_kernels", False)
        model = original_fn.__func__(cls, tmp_dir, **kwargs)

        # replace model_path
        model.name_or_path = model_stub
        model.config._name_or_path = model_stub

        # normally transformers populates `_weight_conversions` based on which were used
        # but none were used (since no weights were loaded), so populate directly
        # so that saving in original checkpoint format still works
        model._weight_conversions = extract_weight_conversions_for_model(model)

        return model

    with (
        tempfile.TemporaryDirectory() as tmp_dir,
        patch_attr(model_class, "from_pretrained", patched),
        skip_weights_initialize(),
        patch_transformers_logger_level(),
    ):
        yield


@contextlib.contextmanager
def skip_weights_initialize(use_zeros: bool = False):
    """
    Very similar to `transformers.model_utils.no_init_weights`, except that torch.Tensor
    initialization functions are also patched to account for tensors which are
    initialized not on the meta device
    """

    def skip(tensor: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        if use_zeros:
            return tensor.fill_(0)
        return tensor

    with contextlib.ExitStack() as stack:
        for name in TORCH_INIT_FUNCTIONS.keys():
            stack.enter_context(patch_attr(torch.nn.init, name, skip))
            stack.enter_context(patch_attr(torch.Tensor, name, skip))
        yield


@contextlib.contextmanager
def patch_transformers_logger_level(level: int = logging.ERROR):
    """
    Context under which the transformers logger's level is modified

    This can be used with `skip_weights_download` to squelch warnings related to
    missing parameters in the checkpoint

    :param level: new logging level for transformers logger. Logs whose level is below
        this level will not be logged
    """
    transformers_logger = logging.getLogger("transformers.modeling_utils")
    restore_log_level = transformers_logger.getEffectiveLevel()

    transformers_logger.setLevel(level=level)
    try:
        yield
    finally:
        transformers_logger.setLevel(level=restore_log_level)


def get_main_device() -> torch.device:
    is_distributed_enable = torch.distributed.is_initialized()
    rank = 0 if not is_distributed_enable else torch.distributed.get_rank()

    # Check for unsupported MPS + distributed combination
    if hasattr(torch, "mps") and torch.mps.is_available():
        if is_distributed_enable:
            raise RuntimeError("Parallelism has not been supported for MPS")
        return torch.device("mps")

    elif torch.accelerator.is_available():
        accel_type = torch.accelerator.current_accelerator().type
        return torch.device(accel_type, rank)
    else:
        logger.warning("No accelerator available! Compressing model on CPU instead")
        return torch.device("cpu")


def get_high_precision() -> torch.dtype:
    main_device = get_main_device()

    if main_device.type == "mps":  # MPS does not support float64
        return torch.float32

    return torch.float64


@deprecated("compressed_tensors.offload::dispatch_model")
@wraps(dispatch_model)
def dispatch_for_generation(*args, **kwargs) -> PreTrainedModel:
    """
    Dispatch a model autoregressive generation. This means that modules are dispatched
    evenly across avaiable devices and kept onloaded if possible.

    :param model: model to dispatch
    :param hint_batch_size: reserve memory for batch size of inputs
    :param hint_batch_seq_len: reserve memory for sequence of length of inputs
    :param hint_model_dtype: reserve memory for model's dtype.
        Will be inferred from model if none is provided
    :param hint_extra_memory: extra memory reserved for model serving
    :param no_split_modules: names of module classes which should not be split
        across multiple devices
    :return: dispatched model
    """
    return dispatch_model(*args, **kwargs)
