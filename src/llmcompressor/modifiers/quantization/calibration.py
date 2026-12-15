from collections.abc import Iterable
from itertools import product
from typing import Any

import torch
from compressed_tensors.quantization import (
    DynamicType,
    QuantizationArgs,
    QuantizationStatus,
)
from compressed_tensors.quantization.lifecycle.forward import forward_quantize
from compressed_tensors.utils import (
    getattr_chain,
    update_offload_parameter,
)
from loguru import logger
from torch.nn import Module

from llmcompressor.modifiers.utils.pytorch_helpers import (
    apply_loss_mask,
    get_current_loss_mask,
)
from llmcompressor.observers import Observer
from llmcompressor.observers.base import ObserverKwargs

__all__ = [
    "materialize_qparams",
    "initialize_observer",
    "observe",
    "update_qparams",
    "calibrate_input_hook",
    "calibrate_output_hook",
    "freeze_module_quantization",
    "apply_calibration_status",
    "reset_quantization_status",
    "calibrate_query_hook",
    "calibrate_key_hook",
    "calibrate_value_hook",
]


@torch.no_grad()
def materialize_qparams(module: Module, device: torch.device) -> None:
    """Fill remaining meta qparams after checkpoint state has been transferred.

    Only direct parameters are considered; future subgraphs must stay on meta.
    Preserve initialized tensor identities, aliases, and custom attributes.
    """
    for name, current_tensor in module.named_parameters(recurse=False):
        base_name, _, suffix = name.partition("_")
        if (
            base_name not in ("input", "weight", "output", "q", "k", "v")
            or suffix not in ("scale", "global_scale", "zero_point")
            or not current_tensor.is_meta
        ):
            continue
        value = torch.nn.Parameter(
            torch.full_like(
                current_tensor, 1 if name.endswith("_scale") else 0, device=device
            ),
            requires_grad=current_tensor.requires_grad,
        )
        value.__dict__ = current_tensor.__dict__.copy()
        torch.utils.swap_tensors(current_tensor, value)


def initialize_observer(
    module: Module,
    base_name: str,
    *,
    observer_kwargs: ObserverKwargs | None = None,
):
    """
    Initialize observer module and attach as submodule.
    The name of the observer is fetched from the quantization_args.
    The name is then used to load the observer from the registry and attached
    to the module. The name of the observer uses the base_name provided.

    This function always initializes memoryless observers for weights

    :param module: torch.nn.Module that the observer is being attached to
    :param base_name: str used to name the observer attribute
    :param observer_kwargs: resolved observer keyword arguments

    """
    if observer_kwargs is None:
        observer_kwargs = {}

    if base_name == "weight":
        arg_name = "weights"
    elif base_name == "output":
        arg_name = "output_activations"
    else:  # input, q, k, v
        arg_name = "input_activations"

    args: QuantizationArgs = getattr_chain(
        module, f"quantization_scheme.{arg_name}", None
    )
    if args is None:
        return
    if args.dynamic is True:
        if base_name == "weight":
            raise ValueError("Dynamic weight quantization cannot use an observer")
        return

    observer = args.observer
    if observer is None:
        observer = "memoryless_minmax" if base_name == "weight" else "minmax"

    # training is no longer supported: always use memoryless for weights
    if base_name == "weight" and args.observer in ("static_minmax", "minmax"):
        observer = "memoryless_minmax"
        logger.warning(
            "Overriding weight observer for lower memory usage "
            f"({args.observer} -> {observer})",
            log_once=True,
        )
    if base_name == "weight" and args.observer in ("mse",):
        observer = "memoryless_mse"
        logger.warning(
            "Overriding weight observer for lower memory usage "
            f"({args.observer} -> {observer})",
            log_once=True,
        )

    observer = Observer.load_from_registry(
        observer, base_name=base_name, args=args, **observer_kwargs
    )
    module.register_module(f"{base_name}_observer", observer)
    observer.attach(module)


def _is_module_collection(value: Any) -> bool:
    """
    Whether a value is a collection of modules rather than a single module.

    Container modules such as `ModuleDict` are both `Module` and `Iterable`, so the
    module check has to come first: iterating a `ModuleDict` yields its keys, which
    are strings, and iterating a one character string yields itself, so recursing
    into a container module never terminates. `str` is excluded for the same reason,
    so that a string passed here by mistake is ignored rather than recursed into.
    """
    return isinstance(value, Iterable) and not isinstance(value, (Module, str))


def observe(
    module: Module | Iterable[Module],
    base_name: str,
):
    """
    Run observers to accumulate statistics on modules.
    Must be called before update_qparams.

    :param module: module or iterable of modules with observer attributes
    :param base_name: substring used to fetch the observer and value to observe
    """
    if _is_module_collection(module):
        for m in module:
            observe(m, base_name)
        return

    observer = getattr(module, f"{base_name}_observer", None)
    if observer is None:
        return

    observer(getattr(module, base_name))


def update_qparams(
    module: Module | Iterable[Module],
    base_name: str | Iterable[str],
    only_update_onload: bool = False,
):
    """
    Compute quantization parameters from observer statistics and store on module.

    For dynamic quantization, scale/zp updates are skipped (scale/zp are
    computed at inference time). For non-TENSOR_GROUP strategies, global_scale
    is None and naturally skipped.

    :param module: torch.nn.Module with attached observer (or iterable of modules)
    :param base_name: substring used to fetch the observer, scales, and zp.
        Can be a string or iterable of strings.
    :only_update_onload: option to only update the onloaded value, useful
        when we want to do a temporary update or in DDP situations where
        we want only want one rank to update the offload+onload to avoid
        multiple writes to the offload (rest just update onload)
    """
    is_collection = _is_module_collection(module)
    if is_collection or not isinstance(base_name, str):
        modules = module if is_collection else [module]
        base_names = [base_name] if isinstance(base_name, str) else base_name
        for m, b in product(modules, base_names):
            update_qparams(m, b, only_update_onload=only_update_onload)
        return

    observer = getattr(module, f"{base_name}_observer", None)
    if observer is None:
        return
    if not observer.has_statistics:
        logger.warning(
            f"Attempted to calibrate a module {base_name} without statistics. This is "
            " often indicative of a bad calibration setup, such as not using "
            "`moe_calibrate_all_experts` or selecting the wrong calibration pipeline."
        )
        return

    # Dynamic (activation) quantization: only store global_scale, not scale/zp
    args = observer.args
    is_dynamic = getattr(args, "dynamic", False) in (True, DynamicType.LOCAL)

    qparams = observer.get_qparams()
    for param_name, param_val in qparams.items():
        if param_val is None:
            continue
        if is_dynamic and param_name in ("scale", "zero_point"):
            continue
        full_param_name = f"{base_name}_{param_name}"
        if hasattr(module, full_param_name):
            if not only_update_onload:  # update offload + onload
                update_offload_parameter(module, full_param_name, param_val)
            else:  # only update onload
                getattr(module, full_param_name).data = param_val


def _select_masked_tokens(value: torch.Tensor, seq_dim: int) -> torch.Tensor:
    """
    With `use_loss_mask=True`, keep only the tokens where the current batch's loss
    mask is nonzero, as one sequence (batch size 1) with the dims of `value`.

    :param value: (batch_size, seq_len, hidden_dim) activations if `seq_dim` is 1,
        or (batch_size, num_heads, seq_len, head_dim) attention states if it is 2
    """
    mask = get_current_loss_mask()
    if mask is None:
        return value
    if seq_dim == 1:
        return apply_loss_mask(value, mask).unsqueeze(0)

    states = value.transpose(1, 2)  # (batch_size, seq_len, num_heads, head_dim)
    kept = apply_loss_mask(states.flatten(2), mask).unflatten(-1, states.shape[2:])
    return kept.unsqueeze(0).transpose(1, 2)


def calibrate_input_hook(module: Module, args: Any):
    """
    Hook to calibrate input activations by accumulating statistics in the observer.
    With `use_loss_mask=True`, only tokens selected by the loss mask are observed.
    """
    args = args[0] if isinstance(args, tuple) else args
    module.input_observer(_select_masked_tokens(args, seq_dim=1))


def calibrate_output_hook(module: Module, _args: Any, output: torch.Tensor):
    """
    Hook to calibrate output activations by accumulating statistics in the observer.
    With `use_loss_mask=True`, only tokens selected by the loss mask are observed.
    """
    module.output_observer(_select_masked_tokens(output, seq_dim=1))
    output = forward_quantize(
        module=module,
        value=output,
        base_name="output",
        args=module.quantization_scheme.output_activations,
    )
    return output


def calibrate_query_hook(module: Module, query_states: torch.Tensor):
    module.q_observer(_select_masked_tokens(query_states, seq_dim=2))


def calibrate_key_hook(module: Module, key_states: torch.Tensor):
    module.k_observer(_select_masked_tokens(key_states, seq_dim=2))


def calibrate_value_hook(module: Module, value_states: torch.Tensor):
    module.v_observer(_select_masked_tokens(value_states, seq_dim=2))


def apply_calibration_status(module: Module):
    scheme = getattr(module, "quantization_scheme", None)
    if not scheme:
        # no quantization scheme nothing to do
        return
    module.quantization_status = QuantizationStatus.CALIBRATION


def freeze_module_quantization(module: Module):
    """
    deletes observers when calibration is complete.

    apply to full model with `model.apply(freeze_module_quantization)`

    :param module: module to freeze quantization for
    """
    scheme = getattr(module, "quantization_scheme", None)
    if not scheme:
        # no quantization scheme nothing to do
        return

    if module.quantization_status in (
        QuantizationStatus.FROZEN,
        QuantizationStatus.COMPRESSED,
    ):
        return

    # remove observers
    for name in ("input", "weight", "output", "q", "k", "v"):
        obs_name = f"{name}_observer"
        if hasattr(module, obs_name):
            getattr(module, obs_name).detach(module)
            delattr(module, obs_name)

    module.quantization_status = QuantizationStatus.FROZEN


def reset_quantization_status(model: Module):
    for module in model.modules():
        if hasattr(module, "quantization_status"):
            delattr(module, "quantization_status")
