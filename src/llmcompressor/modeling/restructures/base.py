"""Restructure interface and direct module-state transfer utilities."""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch
from torch.nn import Module

__all__ = [
    "ModuleRestructure",
    "replace_module_references",
    "transfer_module_state",
]


class ModuleRestructure(ABC):
    """Define a conversion on meta targets and their retained real sources.

    Target restructuring runs once, before modifier initialization and tracing.
    Source restructuring runs for each subgraph after its sources are onloaded.
    Temporary conversions can implement ``restore`` to recover the native module
    before offload; permanent conversions inherit the no-op implementation.
    """

    @abstractmethod
    def restructure_targets(
        self,
        model: Module,
        mapping: dict[Module, dict],
    ) -> Module:
        """Restructure the meta model and return its possibly replaced root.

        ``mapping`` is the handler's internal target-to-entry dictionary. An
        entry is ``{"source": module, "restructures": [...]}``; register this
        operation by appending to the entry's ``restructures`` list. A
        replacement must move its entry to the new target and update any
        child entries it replaces.
        """

    @abstractmethod
    def restructure_and_transfer_sources(
        self,
        targets: dict[Module, dict],
    ) -> None:
        """Restructure onloaded sources and transfer state into live targets.

        ``targets`` contains only the pending entries registered for this
        operation. Modify their sources, then transfer direct tensor state into
        the existing live targets, preserving modifier hooks and target module
        identities. Remove each entry's ``source`` after transfer
        (``del entry["source"]``); temporary restructures own any sources they
        retain for restoration.
        """

    def restore(
        self,
        model: Module,
        modules: dict[str, Module],
    ) -> Module:
        """Restore temporary conversions within the supplied FQN-to-module dict.

        Update both the model and ``modules`` when replacing a target, so the next
        offload operates on the restored object. Tensor residency is managed by
        the pipeline's onload/offload helpers. Return the possibly replaced root.
        """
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
