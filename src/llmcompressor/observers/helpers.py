"""
Helper functions for observer token counting and analysis.

Provides utility functions for analyzing observer statistics
and token counts across model modules. Used for monitoring compression
effects and understanding model behavior during quantization and
pruning operations.
"""

import warnings

import torch
from compressed_tensors.quantization import QuantizationArgs, QuantizationStrategy
from compressed_tensors.quantization.utils import (
    maybe_pad_tensor_for_block_quant,
    strategy_cdiv,
)
from torch.nn import Module

from llmcompressor.observers.fused_mappings import get_fused_layers

__all__ = [
    "flatten_for_calibration",
    "fuse_weight_observers",
    "ema_reduce",
    "resolve_averaging_constant",
    "ACTIVATION_OBS",
]

ACTIVATION_OBS = ("input", "output", "q", "k", "v")


def flatten_for_calibration(
    value: torch.Tensor,
    base_name: str,
    args: QuantizationArgs,
) -> torch.Tensor:
    """
    Reshapes the value according to the quantization strategy for the purposes of
    scale/zp calibration. The value after flattening has the following shape:

    `(num_observations, *qparam_shape, group_size)`

    For block quantization, value will be zero-padded if it is not evenly
    divisible by block_size, so as not to distort the calculated qparams and to be
    compatible with vllm block-wise kernels that do not require even divisibility.

    The first dim is the number of observations (usually the batch size times number of
    tokens), the middle dims are the dimension of the scales, and the last dim is the
    number of elements being quantized per group.

    :param value: value being flattened
    :param base_name: weight, input, output, q/k/v. Used to characterize the value as
        being a weight, activation, or attention state
    :param args: quantization args for determining how the value is flattened
    :return: value which has been reshaped for calibration
    """
    if base_name == "weight":
        return _flatten_weight(value, args)
    elif base_name in ("input", "output"):
        return _flatten_activation(value, args)
    elif base_name in ("q", "k", "v"):
        return _flatten_attention(value, args)
    else:
        raise ValueError(f"Unknown quantization base name: {base_name}")


def _flatten_weight(value: torch.Tensor, args: QuantizationArgs):
    # value.shape = (num_rows, num_cols)

    if args.strategy == QuantizationStrategy.TENSOR:
        # (1, 1, num_weight_elems)
        return value.reshape((1, 1, -1))

    if args.strategy == QuantizationStrategy.TOKEN:
        raise ValueError("Token quantization cannot be applied to weights")

    if args.strategy == QuantizationStrategy.CHANNEL:
        # (1, num_rows, 1, num_cols)
        return value.unsqueeze(-2).unsqueeze(0)

    if args.strategy in (QuantizationStrategy.GROUP, QuantizationStrategy.TENSOR_GROUP):
        # (1, num_rows, num_groups, group_size)
        return value.unflatten(-1, (-1, args.group_size)).unsqueeze(0)

    if args.strategy == QuantizationStrategy.BLOCK:
        # (1, num_block_rows, num_block_cols, block_width * block_height)
        block_height, block_width = args.block_structure

        # If shape is incompatible, zero-pad to compatible shape
        # so as not to distort resultant qparams
        value = maybe_pad_tensor_for_block_quant(value, args.block_structure)
        rows, cols = value.shape

        block_rows = strategy_cdiv(rows, block_height, args.strategy, strict=True)
        block_cols = strategy_cdiv(cols, block_width, args.strategy, strict=True)
        return (
            value.reshape(block_rows, block_height, block_cols, block_width)
            .transpose(1, 2)
            .flatten(-2, -1)
            .unsqueeze(0)
        )

    if args.strategy == QuantizationStrategy.ATTN_HEAD:
        raise ValueError("Attention head quantization cannot be applied to weights")

    raise ValueError(f"Unknown strategy {args.strategy}")


def _flatten_activation(value: torch.Tensor, args: QuantizationArgs):
    # value.shape = (batch_size, seq_len, hidden_dim)

    if args.strategy == QuantizationStrategy.TENSOR:
        # (batch_size * seq_len, 1, hidden_dim)
        return value.reshape((-1, 1, value.size(-1)))

    if args.strategy == QuantizationStrategy.TOKEN:
        # (batch_size, seq_len, hidden_dim)
        # warning: token quantization uses `compute_dynamic_scales_and_zp`
        return value

    if args.strategy == QuantizationStrategy.CHANNEL:
        raise ValueError("Channel quantization cannot be applied to activations")

    if args.strategy in (QuantizationStrategy.GROUP, QuantizationStrategy.TENSOR_GROUP):
        # (batch_size * seq_len, num_groups, group_size)
        # warning: group activation quantization uses compute_dynamic_scales_and_zp
        return value.flatten(0, 1).unflatten(-1, (-1, args.group_size))

    if args.strategy == QuantizationStrategy.BLOCK:
        raise ValueError("Block quantization cannot be applied to activations")

    if args.strategy == QuantizationStrategy.ATTN_HEAD:
        raise ValueError("Attention head quantization cannot be applied to activations")

    raise ValueError(f"Unknown strategy {args.strategy}")


def _flatten_attention(value: torch.Tensor, args: QuantizationArgs):
    # value.shape = (batch_size, num_heads, seq_len, head_dim)

    if args.strategy == QuantizationStrategy.TENSOR:
        # (batch_size * seq_len, 1, num_heads * head_dim)
        return value.transpose(1, 2).flatten(0, 1).flatten(-2, -1).unsqueeze(-2)

    if args.strategy == QuantizationStrategy.TOKEN:
        raise ValueError("Token quantization cannot be applied to attention")

    if args.strategy == QuantizationStrategy.CHANNEL:
        raise ValueError("Channel quantization cannot be applied to attention")

    if args.strategy in (QuantizationStrategy.GROUP, QuantizationStrategy.TENSOR_GROUP):
        raise ValueError("Group quantization cannot be applied to attention")

    if args.strategy == QuantizationStrategy.BLOCK:
        raise ValueError("Block quantization cannot be applied to attention")

    if args.strategy == QuantizationStrategy.ATTN_HEAD:
        # (batch_size * seq_len, num_heads, 1, 1, head_dim)
        return value.transpose(1, 2).flatten(0, 1).unsqueeze(-2).unsqueeze(-2)

    raise ValueError(f"Unknown strategy {args.strategy}")


def fuse_weight_observers(model: Module, modules: list[Module] | None = None):
    """
    Link weight observers across fused layer groups for shared global_scale.

    For TENSOR_GROUP quantization (e.g. NVFP4), vLLM requires that fused
    layers (Q/K/V attention, gate/up MLP) share the same global_scale.
    This function links their observers so that get_qparams() computes
    global_scale from the combined statistics of all observers in the group.
    Fused groups are defined in llmcompressor.observers.fused_mappings.

    :param model: model whose weight observers should be linked
    :param modules: optional subset of modules to search for fused layer groups
    """
    from llmcompressor.observers.fusion import FusionHandler

    allowed_modules = set(modules) if modules is not None else None
    for submodule in model.modules():
        for fused_layers in get_fused_layers(submodule):
            layers_to_fuse = list(fused_layers.values())
            # During layerwise calibration only fuse groups that are wholly
            # owned by the active subgraph. In particular, do not use observers
            # from modules that have not been decompressed and initialized yet.
            if allowed_modules is not None and not set(layers_to_fuse).issubset(
                allowed_modules
            ):
                continue
            fusion_name_group = tuple(fused_layers.keys())

            only_obs = True
            only_tensor_group = True
            observers_and_modules = []
            for layer in layers_to_fuse:
                obs = getattr(layer, "weight_observer", None)
                if obs is None:
                    only_obs = False
                    continue
                if obs.args.strategy != QuantizationStrategy.TENSOR_GROUP:
                    only_tensor_group = False
                    continue
                observers_and_modules.append((obs, layer))
            if len(observers_and_modules) == 0:
                continue

            start = f"Some layers in fused group: {fusion_name_group} have"
            end = ", need all fused layers to have same quantization"
            assert only_obs, f"{start} no weight observer{end}"
            assert only_tensor_group, f"{start} non-TENSOR_GROUP quantization{end}"

            FusionHandler.fuse(observers_and_modules)


def lerp(start: torch.Tensor, end: torch.Tensor, weight: float) -> torch.Tensor:
    """Linear interpolation — torch.lerp is not implemented for all dtypes."""
    return (start * (1.0 - weight)) + (end * weight)


def ema_reduce(
    prior: torch.Tensor | None,
    per_token: torch.Tensor,
    averaging_constant: float,
) -> torch.Tensor:
    """
    Apply the moving average once per token, in order, along the first dimension of
    `per_token`. This makes the result independent of how tokens are grouped into
    samples, batches, or packed rows: a token contributes the same whether it is
    observed alone or alongside others.

    Equivalent to, but computed in closed form rather than token by token::

        value = prior  # or the first token when prior is None
        for token in per_token:
            value = lerp(value, token, averaging_constant)

    The running statistic is kept at fp32 or higher even for low-precision
    observations, so that a single token's update — which can be smaller than the
    resolution of the observed dtype — is not rounded away. `get_qparams` casts
    the statistic back to the observed dtype.

    :param prior: running statistic before this observation, or None if the first
    :param per_token: per-token statistics of shape (num_tokens, *qparam_shape)
    :param averaging_constant: moving-average weight of each token
    :return: the updated running statistic of shape (*qparam_shape)
    """
    num_tokens = per_token.size(0)
    # averaging produces fractional values, so integer observations become float;
    # bf16/fp16 statistics would round away the sub-resolution per-token updates
    # of the default constant, stalling the average and making the result depend
    # on how tokens are batched
    dtype = torch.promote_types(per_token.dtype, torch.float32)
    per_token = per_token.to(dtype=dtype)

    if averaging_constant >= 1.0:
        # a weight of 1 keeps only the most recent token. The averaging observers
        # never reach this branch: they treat a constant >= 1 as "no averaging"
        # and keep the statistic of the whole observation, which is what the
        # pre-per-token observers did for averaging_constant == 1.0.
        return per_token[-1]

    # token t (counting from the last) carries weight averaging_constant * decay**t
    decay = 1.0 - averaging_constant
    exponents = torch.arange(num_tokens - 1, -1, -1, device=per_token.device)
    weights = averaging_constant * decay ** exponents.to(dtype=dtype)

    if prior is None:
        # the first token initializes the statistic, so it keeps the leftover weight
        weights[0] = decay ** (num_tokens - 1)
        result = torch.zeros_like(per_token[0])
    else:
        result = decay**num_tokens * prior.to(dtype=dtype)

    weights = weights.reshape(num_tokens, *([1] * (per_token.dim() - 1)))
    result = result + (weights * per_token).sum(dim=0)
    return result


def resolve_averaging_constant(observer_kwargs: dict) -> float:
    """
    Resolve ``averaging_constant`` for a moving-average observer, warning when it
    is set explicitly.

    The moving average is applied once per token rather than once per calibration
    batch, so a value tuned for the previous per-batch semantics (e.g. ``0.01``)
    now weights *every token* that heavily: a single 2048-token sample would
    leave the prior statistic with a weight of ``0.99 ** 2048``. The default
    keeps the decay of the old ``0.01`` per-batch default over a 2048-token
    sample.

    :param observer_kwargs: the observer's resolved observer_kwargs
    :return: the moving-average weight applied to each token
    """
    if "averaging_constant" in observer_kwargs:
        warnings.warn(
            f"averaging_constant={observer_kwargs['averaging_constant']!r} is "
            "applied once per token instead of once per calibration batch; a "
            "value tuned for the previous per-batch semantics (e.g. 0.01) will "
            "behave much more aggressively under per-token updates. The "
            "per-token default is 5e-6, which decays like 0.01 over a "
            "2048-token sample.",
            UserWarning,
            stacklevel=2,
        )
        return observer_kwargs["averaging_constant"]
    # per-token default, equivalent to ~0.01 over a 2048-token sample
    return 5e-6
