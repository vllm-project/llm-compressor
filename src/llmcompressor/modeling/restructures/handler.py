"""Apply ordered restructures to the meta model, once."""

from __future__ import annotations

from compressed_tensors.offload.store import TensorStore
from torch.nn import Module

from llmcompressor.modeling.restructures.decompression import DecompressionRestructure
from llmcompressor.modeling.restructures.moe.linearize import (
    MoELinearizationRestructure,
)
from llmcompressor.modeling.restructures.offset_norm import OffsetNormRestructure

__all__ = ["RestructureHandler"]


class RestructureHandler:
    """Apply restructures to a model whose tensors are held by a ``TensorStore``.

    Each restructure runs exactly once, on meta, and describes the tensors of the
    modules it creates as derivations of the original tensors. There are no
    retained source modules: the store's homes are the single record of where every
    tensor's value comes from. Restoring temporary restructures is handled by
    store finalizers when the converted modules are offloaded.

    MoE linearization runs first, followed by optional checkpoint decompression
    and temporary offset-norm conversion.
    """

    def __init__(
        self,
        model: Module,
        store: TensorStore,
        *,
        layerwise_decompression: bool = False,
    ):
        self.model = model
        self.store = store
        self.restructures = [MoELinearizationRestructure()]
        if layerwise_decompression:
            self.restructures.append(DecompressionRestructure())
        self.restructures.append(OffsetNormRestructure())

    def apply_restructuring(self) -> Module:
        """Run ordered meta conversions and return the possibly replaced root."""
        for restructure in self.restructures:
            self.model = restructure.apply(self.model, self.store)
        return self.model
