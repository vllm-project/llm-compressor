"""Prepare the live model on meta and retain sources until materialization."""

from __future__ import annotations

import copy

import torch
from compressed_tensors.offload.module import OffloadCache, remove_module_offload
from torch.nn import Module, Parameter

from llmcompressor.modeling.restructures.decompression import DecompressionRestructure
from llmcompressor.modeling.restructures.moe.linearize import (
    MoELinearizationRestructure,
)
from llmcompressor.modeling.restructures.offset_norm import OffsetNormRestructure

__all__ = ["RestructureHandler"]


class RestructureHandler:
    """Retain real sources while the live model initializes and traces on meta.

    ``mapping`` maps live targets to their source and ordered restructures. Sources
    are removed after transfer; temporary restructures own their restoration state.

    Call ``convert_model_to_meta`` and ``apply_restructuring`` before initializing
    modifiers. Pipelines then use this handler with the helpers in ``offload`` to
    stage and materialize each subgraph, restore temporary conversions, and offload
    calibrated tensors. Only registered parameters and buffers become meta;
    ordinary module attributes retain their existing values.
    """

    def __init__(self, model: Module, *, layerwise_decompression: bool = False):
        self.model = model
        self.mapping: dict[Module, dict] = {}
        self.restructures = [MoELinearizationRestructure()]
        if layerwise_decompression:
            self.restructures.append(DecompressionRestructure())
        self.restructures.append(OffsetNormRestructure())

    def delay_loading(self, module: Module) -> Module:
        """Retain direct tensor state on a shallow copy and leave meta placeholders.

        The source keeps the original state dictionaries, including offload caches.
        It is a tensor holder, not a separately executable copy of the model tree;
        its children still refer to live modules. Shared real tensor identities
        remain on the sources, while target placeholders can be independent.
        """
        # already delayed: delaying again would stack meta placeholders on top
        # of the existing sources, losing the real weights entirely. This makes
        # `convert_model_to_meta` idempotent, so pipelines can call it before
        # tracing even when the model is already on the meta device. Offload
        # wrappers are not skipped: delaying also unwraps them
        tensors = list(module._parameters.values()) + list(module._buffers.values())
        wrapped = isinstance(module._parameters, OffloadCache) or isinstance(
            module._buffers, OffloadCache
        )
        if not wrapped and all(
            tensor.device.type == "meta" for tensor in tensors if tensor is not None
        ):
            return module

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
        """Delay registered state once per module, including shared module aliases.

        Configure source offload/onload devices before this call. Ordinary tensor
        attributes are left alone; only ``_parameters`` and ``_buffers`` are delayed.
        """
        nodes = list(self.model.modules())
        for module in nodes:
            self.delay_loading(module)

    def apply_restructuring(self) -> None:
        """Run ordered meta conversions and associate replacements with real sources.

        MoE linearization runs first, followed by optional checkpoint decompression
        and temporary offset-norm conversion. Source conversion follows the same
        order during materialization; MoE conversion handles its own decompression.
        """
        for restructure in self.restructures:
            self.model = restructure.restructure_targets(self.model, self.mapping)

    def restore_modules(self, modules: dict[str, Module]) -> None:
        """Undo temporary restructures and update live module references."""
        for restructure in reversed(self.restructures):
            self.model = restructure.restore(self.model, modules)
