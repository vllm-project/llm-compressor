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
            or suffix not in ("scale", "global_scale", "zero_point", "codebook")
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
    force_datafree: bool = False,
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
    :param force_datafree: replace a weight observer that depends on calibration
        data with a data-free one (``memoryless_minmax``). Used for modules that
        never run during calibration (e.g. MTP draft layers living outside the
        traced forward graph), where a data-dependent observer such as
        ``imatrix_mse`` would have no activation statistics and would produce a
        degenerate MX scale. Observers that work from the weights alone, such as
        ``memoryless_minmax`` or ``memoryless_mse``, are kept as they are.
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
    if base_name == "weight" and force_datafree:
        # The module is not forwarded during calibration, so an observer that
        # needs activation statistics would never collect any. The MX
        # (MXFP4/MXFP8) scale itself is data-free (generate_mx_scales uses only
        # the weight block max), so memoryless_minmax produces a correct scale.
        # Observers that already work from the weights alone are left untouched.
        observer_type = Observer.get_value_from_registry(observer)
        if observer_type.requires_calibration_data:
            logger.warning(
                "Overriding weight observer for modules that are not forwarded "
                f"during calibration ({observer} -> memoryless_minmax)",
                log_once=True,
            )
            observer = "memoryless_minmax"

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


def calibrate_input_hook(module: Module, args: Any):
    """
    Hook to calibrate input activations by accumulating statistics in the observer.
    """
    args = args[0] if isinstance(args, tuple) else args
    module.input_observer(args)


def calibrate_output_hook(module: Module, _args: Any, output: torch.Tensor):
    """
    Hook to calibrate output activations by accumulating statistics in the observer.
    """
    module.output_observer(output)
    output = forward_quantize(
        module=module,
        value=output,
        base_name="output",
        args=module.quantization_scheme.output_activations,
    )
    return output


def calibrate_query_hook(module: Module, query_states: torch.Tensor):
    module.q_observer(query_states)


def calibrate_key_hook(module: Module, key_states: torch.Tensor):
    module.k_observer(key_states)


def calibrate_value_hook(module: Module, value_states: torch.Tensor):
    module.v_observer(value_states)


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

    # remove observers
    for name in ("input", "weight", "output", "q", "k", "v"):
        obs_name = f"{name}_observer"
        if hasattr(module, obs_name):
            getattr(module, obs_name).detach(module)
            delattr(module, obs_name)

    if module.quantization_status != QuantizationStatus.COMPRESSED:
        module.quantization_status = QuantizationStatus.FROZEN


def reset_quantization_status(model: Module):
    for module in model.modules():
        if hasattr(module, "quantization_status"):
            delattr(module, "quantization_status")
