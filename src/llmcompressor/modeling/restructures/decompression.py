"""Decompress checkpoints on meta, then repeat on their onloaded source weights."""

import torch
from compressed_tensors.compressors import decompress_module
from compressed_tensors.offload.store import TensorStore
from compressed_tensors.quantization import QuantizationMetadata, QuantizationStatus
from torch.nn import Embedding, Linear, Module, Parameter

from llmcompressor.modeling.restructures.base import (
    ModuleRestructure,
    derive_module,
)


class DecompressionRestructure(ModuleRestructure):
    """Decompress checkpoint modules on meta, deriving dense weights lazily."""

    def apply(self, model: Module, store: TensorStore) -> Module:
        for module in list(model.modules()):
            if getattr(module, "quantization_status", None) not in (
                QuantizationStatus.COMPRESSED,
                QuantizationStatus.DECOMPRESSED,
            ):
                continue
            derive_module(store, module, self._decompress_in_place)
        return model

    @classmethod
    def _decompress_in_place(cls, module: Module) -> Module:
        cls._decompress(module)
        return module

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
