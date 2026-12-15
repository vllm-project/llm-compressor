import os
from typing import Iterable, Literal, Optional

import torch
from compressed_tensors.entrypoints.convert import Converter
from compressed_tensors.entrypoints.convert.convert_checkpoint import convert_checkpoint
from compressed_tensors.quantization import QuantizationConfig, QuantizationScheme
from compressed_tensors.utils.safetensors_load import (
    get_checkpoint_files,
    get_weight_map,
)

from llmcompressor.entrypoints.model_free.converter import ModelFreePtqConverter
from llmcompressor.entrypoints.model_free.overthink import OverthinkPenalizer
from llmcompressor.entrypoints.model_free.spinquant import (
    SpinQuantConverter,
    SpinQuantConverterMapping,
)
from llmcompressor.entrypoints.model_free.validate import (
    validate_config,
    validate_safetensors_index,
)

__all__ = [
    "model_free_ptq",
    "OverthinkPenalizer",
    "SpinQuantConverter",
    "SpinQuantConverterMapping",
]


def model_free_ptq(
    model_stub: str | os.PathLike,
    save_directory: str | os.PathLike,
    scheme: QuantizationScheme | str | None = None,
    config: QuantizationConfig | None = None,
    ignore: Iterable[str] = tuple(),
    max_workers: int | Literal["auto"] = "auto",
    device: Optional[str | torch.device | list[str | torch.device]] = None,
    converter: Converter | list[Converter] | tuple[Converter, ...] | None = None,
):
    """
    Quantize a model without the need for a model definition. This function
    operates on a model stub or folder containing weights saved in safetensors
    files.

    For microscale schemes (NVFP4, MXFP4), fused weight sets (q/k/v, gate/up)
    are handled correctly even when split across shards. Each shard job receives
    a precomputed inverse_weight_map specifying exactly which tensors to load
    from which files — enabling true partial reads with no runtime discovery
    and no redundant tensor reads.

    :param model_stub: huggingface model hub or path to local weights files
    :param save_directory: directory to save quantized weights to
    :param scheme: weight quantization scheme or preset scheme name.
        Mutually exclusive with config.
    :param config: quantization config containing one or more schemes and
        optional kv cache quantization. Mutually exclusive with scheme.
    :param ignore: modules to ignore, in addition to MoE routers, lm_head
        and embedding layers, which are ignored by default (see
        `llmcompressor.entrypoints.model_free.converter.DEFAULT_IGNORE`).
        Modules ending with "norm" are also automatically ignored
    :param max_workers: maximum number of concurrent worker threads.
        Effective concurrency may be lower when GPU memory is tight. If "auto"
        (default), the number of workers is chosen from the number of
        safetensors files, the estimated memory of each job, the free memory of
        each device, and the number of CPUs available. Host memory is not taken
        into account, so pass a smaller number of workers if quantization runs
        out of host memory.
    :param device: device(s) for quantization. Accepts a single device
        string/object or a list. When multiple devices are given, shards
        are dynamically assigned based on real-time GPU memory.
    :param converter: optional converter to apply to the checkpoint before
        running model-free PTQ. Accepts a single converter, a list, or a tuple;
        they run in the given order and model-free PTQ is applied last. A
        single converter behaves as before. For example, pass an fp8
        dequantizer followed by a SpinQuantConverter

    Weight observer defaults match quantization modifiers when calibration data
    is unavailable: FP8 and most weight formats use ``memoryless_minmax``, while
    NVFP4 and MXFP4 use ``memoryless_mse``. MSE observers receive the same
    format-specific search kwargs as quantization modifiers. Explicit
    ``observer`` and ``observer_kwargs`` values on the scheme are preserved.
    """
    model_files = get_checkpoint_files(model_stub)
    config = validate_config(config, scheme, ignore)
    validate_safetensors_index(model_files, config)

    weight_map = get_weight_map(model_files)
    mfptq = ModelFreePtqConverter(config, weight_names=weight_map.keys())
    if converter is None:
        converters = []
    elif isinstance(converter, (list, tuple)):
        converters = list(converter)
    else:
        converters = [converter]
    converters.append(mfptq)

    convert_checkpoint(
        model_stub=model_stub,
        save_directory=save_directory,
        converter=converters,
        max_workers=max_workers,
        device=device,
    )
