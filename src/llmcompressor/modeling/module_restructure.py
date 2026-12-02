from __future__ import annotations

from abc import ABC, abstractmethod

import torch
from torch.nn import Module


class ModuleRestructure(ABC):
    """Apply one model-wide restructure and repeat it on selected real sources."""

    @abstractmethod
    def restructure_targets(
        self,
        model: Module,
        mapping: dict[Module, dict],
    ) -> Module:
        """Restructure the meta model and record operations on retained sources."""

    @abstractmethod
    def restructure_and_transfer_sources(
        self,
        targets: dict[Module, dict],
        device: torch.device,
        offload_kwargs: dict[str, dict],
    ) -> None:
        """Restructure onloaded sources and transfer state to initialized targets.

        An in-place operation can defer transfer to a later restructure in the entry.
        Release the entry's source after transfer. Temporary restructures own any
        source modules they retain for restoration.
        """

    def restore(
        self,
        model: Module,
        modules: dict[str, Module],
    ) -> Module:
        """Restore temporary conversions, leaving permanent restructures unchanged."""
        return model


def replace_module_references(model: Module, source: Module, target: Module) -> Module:
    """Replace a module, including every shared alias and the root itself."""
    if model is source:
        return target
    if source is not target:
        for parent in list(model.modules()):
            for name, child in parent._modules.items():
                if child is source:
                    parent._modules[name] = target
    return model


@torch.no_grad()
def transfer_module_state(
    target: Module,
    source: Module,
) -> None:
    """Move direct source parameters and buffers onto an initialized target module.

    Sources must already have the target device/dtype. Tensors absent from the
    source and already materialized target tensors are left unchanged.
    """
    for state_name in ("_parameters", "_buffers"):
        source_state = getattr(source, state_name)
        target_state = getattr(target, state_name)
        for name, current_tensor in target_state.items():
            value = source_state.pop(name, None)
            if current_tensor is None or not current_tensor.is_meta or value is None:
                # Keep real target state; new qparams are materialized separately.
                continue
            if current_tensor.shape != value.shape:
                raise ValueError(
                    f"Cannot materialize {name}: target shape "
                    f"{tuple(current_tensor.shape)} differs from source shape "
                    f"{tuple(value.shape)}"
                )
            value.requires_grad_(current_tensor.requires_grad)
            target_state[name] = value
        source_state.clear()
