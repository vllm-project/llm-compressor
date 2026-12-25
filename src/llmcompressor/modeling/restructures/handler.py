"""Prepare the live model on meta and retain sources until materialization."""

from __future__ import annotations

import copy
from collections.abc import Iterable, Mapping
from types import MappingProxyType

import torch
from compressed_tensors.offload.module import remove_module_offload
from torch.nn import Module, Parameter

from llmcompressor.modeling.restructures.base import ModuleRestructure
from llmcompressor.modeling.restructures.decompression import DecompressionRestructure
from llmcompressor.modeling.restructures.moe.linearize import (
    MoELinearizationRestructure,
)
from llmcompressor.modeling.restructures.offset_norm import OffsetNormRestructure

__all__ = ["RestructureHandler"]


class RestructureHandler:
    """Retain real sources while the live model initializes and traces on meta.

    The handler owns one pending entry per live target: an entry is a dict
    ``{"source": holder, "restructures": [...]}`` binding the live meta module to
    its retained source and the restructures registered on it. Sources are
    removed after transfer; temporary restructures own their restoration state.

    Call ``convert_model_to_meta`` and ``apply_restructuring`` before initializing
    modifiers. Pipelines then use this handler with the helpers in ``offload`` to
    stage and materialize each subgraph, restore temporary conversions, and offload
    calibrated tensors. Only registered parameters and buffers become meta;
    ordinary module attributes retain their existing values.

    ``model`` and ``restructures`` are read-only views, and ``mapping`` is a
    read-only view of the pending entries. Entry dicts are the handler's
    internal state: read them freely, never mutate them from outside the
    package; first-party code that hands entries back to restructures reads
    them with ``pending_entries`` instead. ``apply_restructuring`` and
    ``restore_modules`` return the (possibly replaced) model root.
    """

    def __init__(self, model: Module, *, layerwise_decompression: bool = False):
        self._model = model
        self._mapping: dict[Module, dict] = {}
        self._restructures = [MoELinearizationRestructure()]
        if layerwise_decompression:
            self._restructures.append(DecompressionRestructure())
        self._restructures.append(OffsetNormRestructure())

    @property
    def model(self) -> Module:
        """The live model, adopting any replacement made by a restructure."""
        return self._model

    @property
    def mapping(self) -> Mapping[Module, dict]:
        """Read-only view of the pending target-to-entry dictionary."""
        return MappingProxyType(self._mapping)

    @property
    def restructures(self) -> tuple[ModuleRestructure, ...]:
        """Ordered restructures applied to targets and during restoration."""
        return tuple(self._restructures)

    def pending_entries(self, modules: Iterable[Module]) -> dict[Module, dict]:
        """Return the internal (mutable) entries for pending modules.

        For first-party callers that hand entries to restructures; the
        returned dicts are the handler's own entries, not copies.
        """
        return {
            module: self._mapping[module]
            for module in modules
            if module in self._mapping
        }

    def delay_loading(self, module: Module) -> Module:
        """Retain direct tensor state on a shallow copy and leave meta placeholders.

        The source keeps the original state dictionaries, including offload caches.
        It is a tensor holder, not a separately executable copy of the model tree;
        its children still refer to live modules. Shared real tensor identities
        remain on the sources, while target placeholders can be independent.
        """

        def to_meta(tensor, parameter=False):
            empty = torch.empty_like(tensor, device="meta")
            # for tracing
            return (
                Parameter(empty, requires_grad=tensor.requires_grad)
                if parameter or isinstance(tensor, Parameter)
                else empty
            )

        # 1. Make copy of the original module
        source = copy.copy(module)
        # Remove the live module's offload wrapper along with its caches, so later
        # offloading doesn't wrap the same dispatch twice. Sources keep their caches.
        remove_module_offload(module, onload_tensors=False)

        # 2. Create mapping for each target module. Include source module
        # and some other metadata
        for name in ("_parameters", "_buffers"):
            state = getattr(source, name)
            state = getattr(state, "offloaded_values", state)
            setattr(
                module,
                name,
                {
                    key: to_meta(tensor, name == "_parameters")
                    if tensor is not None
                    else None
                    for key, tensor in state.items()
                },
            )
        self._mapping[module] = {
            "source": source,
            "restructures": [],
        }
        return module

    def convert_model_to_meta(self) -> None:
        """Delay registered state once per module, including shared module aliases.

        Configure source offload/onload devices before this call. Ordinary tensor
        attributes are left alone; only ``_parameters`` and ``_buffers`` are delayed.
        """
        nodes = list(self.model.modules())
        for module in nodes:
            self.delay_loading(module)

    def apply_restructuring(self) -> Module:
        """Run ordered meta conversions and associate replacements with real sources.

        MoE linearization runs first, followed by optional checkpoint decompression
        and temporary offset-norm conversion. Source conversion follows the same
        order during materialization; MoE conversion handles its own decompression.

        Returns the (possibly replaced) model root.
        """
        for restructure in self._restructures:
            self._model = restructure.restructure_targets(self._model, self._mapping)
        return self._model

    def restore_modules(self, modules: dict[str, Module]) -> Module:
        """Undo temporary restructures and update live module references.

        ``modules`` maps FQNs to the live modules to restore; it is updated in
        place. Returns the (possibly replaced) model root.
        """
        for restructure in reversed(self._restructures):
            self._model = restructure.restore(self._model, modules)
        return self._model

    def pop_entry(self, module: Module) -> dict | None:
        """Remove and return the pending entry for ``module``, or ``None``."""
        return self._mapping.pop(module, None)
