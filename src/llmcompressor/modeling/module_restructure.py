from __future__ import annotations

from abc import ABC, abstractmethod
from copy import copy

import torch
from torch.nn import Module


class ModuleRestructure(ABC):
    """Apply one model-wide restructure and repeat it on selected real sources."""

    requires_restore: bool = False

    @abstractmethod
    def restructure_targets(
        self,
        model: Module,
        mapping: dict[Module, dict],
    ) -> Module:
        """Restructure the meta model and record operations on retained sources."""

    @abstractmethod
    def restructure_sources(
        self,
        targets: dict[Module, dict],
        device: torch.device,
        offload_kwargs: dict[str, dict],
    ) -> None:
        """Restructure onloaded sources to match the initialized target structure.

        Replacements also transfer their state; in-place operations leave transfer
        to the caller after all restructures finish.
        """

    def restore(
        self,
        model: Module,
        targets: dict[Module, dict],
        modules: dict[str, Module] | None = None,
    ) -> Module:
        """Restore temporary conversions, leaving permanent restructures unchanged."""
        return model


def replace_module(model: Module, source: Module, target: Module) -> Module:
    """Replace a module, including every shared alias and the root itself."""
    if model is source:
        return target
    if source is not target:
        for parent in list(model.modules()):
            for name, child in parent._modules.items():
                if child is source:
                    parent._modules[name] = target
    return model


def new_qparam_tensor(
    name: str, current_tensor: torch.Tensor, device: torch.device
) -> torch.nn.Parameter:
    """Allocate real qparam storage matching an initialized meta parameter."""
    return torch.nn.Parameter(
        torch.full_like(
            current_tensor, 1 if name.endswith("_scale") else 0, device=device
        ),
        requires_grad=current_tensor.requires_grad,
    )


@torch.no_grad()
def transfer_module_state(
    target: Module,
    source: Module,
    device: torch.device,
) -> None:
    """Adopt direct source storage while preserving target tensors and their aliases.

    Sources must already have the target device/dtype.
    """
    for state_name in ("_parameters", "_buffers"):
        source_state = getattr(source, state_name)
        target_state = getattr(target, state_name)
        for name, current_tensor in target_state.items():
            value = source_state.pop(name, None)
            if current_tensor is None or not current_tensor.is_meta:
                # target doesn't need to be filled, e.g. linear without bias
                # or shared tensor already restructured-in somewhere before
                continue
            if value is None:
                # qparams initialized on meta modules as meta
                # but don't exist on the source modules
                value = new_qparam_tensor(name, current_tensor, device)
            elif current_tensor.shape != value.shape:
                raise ValueError(
                    f"Cannot materialize {name}: target shape "
                    f"{tuple(current_tensor.shape)} differs from source shape "
                    f"{tuple(value.shape)}"
                )
            else:
                # Create a new tensor object sharing the source storage, without copying weights.
                # Swap this temporary object so other references to the original source tensor
                # remain real rather than becoming meta. This protects the source storage
                value = copy(value)
                # `requires_grad` lives in pytorch internal tensor metadata, outside __dict__
                value.requires_grad_(current_tensor.requires_grad)
            value.__dict__ = current_tensor.__dict__.copy()
            torch.utils.swap_tensors(current_tensor, value)
        source_state.clear()
