"""Prototype whole-model meta initialization and delayed restructuring."""

from __future__ import annotations

import copy

import torch
from compressed_tensors.offload.module import remove_module_offload
from torch.nn import Module, Parameter

from llmcompressor.modeling.decompression import DecompressionRestructure
from llmcompressor.modeling.moe.linearize import MoELinearizationRestructure
from llmcompressor.modeling.offset_norm import OffsetNormRestructure

__all__ = ["RestructureHandler"]


class RestructureHandler:
    """Retain real sources while the live model initializes and traces on meta.

    ``mapping`` maps live targets to their source and ordered restructures. Sources
    are removed after transfer; temporary restructures own their restoration state.
    """

    def __init__(self, model: Module, *, layerwise_decompression: bool = False):
        self.model = model
        self.mapping: dict[Module, dict] = {}
        self.restructures = [MoELinearizationRestructure()]
        if layerwise_decompression:
            self.restructures.append(DecompressionRestructure())
        self.restructures.append(OffsetNormRestructure())

    def delay_loading(self, module: Module) -> Module:
        """Move direct tensor ownership to a copied holder, leaving meta tensors."""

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
        self.mapping[module] = {
            "source": source,
            "restructures": [],
        }
        return module

    def convert_model_to_meta(self) -> None:
        """Delay registered parameters/buffers, leaving live module attributes alone."""
        nodes = list(self.model.modules())
        for module in nodes:
            self.delay_loading(module)

    def apply_restructuring(self) -> None:
        """Restructure the meta model and associate replacements with real sources."""
        for restructure in self.restructures:
            self.model = restructure.restructure_targets(self.model, self.mapping)

    def restore_modules(self, modules: dict[str, Module]) -> None:
        """Undo temporary restructures and update live module references."""
        for restructure in reversed(self.restructures):
            self.model = restructure.restore(self.model, modules)
