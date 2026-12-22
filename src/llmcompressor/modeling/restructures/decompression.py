"""Decompress checkpoints on meta, then repeat on their onloaded source weights."""

import torch
from compressed_tensors.compressors import decompress_module
from compressed_tensors.quantization import QuantizationMetadata, QuantizationStatus
from torch.nn import Embedding, Linear, Module, Parameter

from llmcompressor.modeling.restructures.base import (
    ModuleRestructure,
    RestructureEntry,
    transfer_module_state,
)


class DecompressionRestructure(ModuleRestructure):
    """Decompress input weights on meta, then repeat on their retained real sources."""

    def restructure_targets(
        self,
        model: Module,
        mapping: dict[Module, RestructureEntry],
    ) -> Module:
        for module in model.modules():
            if getattr(module, "quantization_status", None) not in (
                QuantizationStatus.COMPRESSED,
                QuantizationStatus.DECOMPRESSED,
            ):
                continue
            mapping[module].register(self)
            self._decompress(module)
        return model

    def restructure_and_transfer_sources(
        self,
        targets: dict[Module, RestructureEntry],
    ) -> None:
        """Decompress sources, transfer their weights, and release them."""
        for target, entry in targets.items():
            source = entry.take_source()
            self._decompress(source)
            transfer_module_state(target, source)

    @staticmethod
    def _decompress(module: Module) -> None:
        status = getattr(module, "quantization_status", None)
        if status == QuantizationStatus.COMPRESSED:
            decompress_module(module, leave_decompressed=False)
            # Packed meta tensors can only approximate unpadded dimensions.
            # Linear/embedding modules retain their exact logical shape.
            shape = None
            if isinstance(module, Linear):
                shape = (module.out_features, module.in_features)
            elif isinstance(module, Embedding):
                shape = (module.num_embeddings, module.embedding_dim)
            if shape is not None and module.weight.is_meta:
                weight = module.weight
                module.weight = Parameter(
                    torch.empty(shape, device="meta", dtype=weight.dtype),
                    requires_grad=weight.requires_grad,
                )
        elif status == QuantizationStatus.DECOMPRESSED:
            # Loaders may have already unpacked the weights.
            QuantizationMetadata.clear_quantization(module)
            del module.quantization_status
