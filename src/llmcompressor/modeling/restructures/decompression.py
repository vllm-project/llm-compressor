"""Decompress checkpoints on meta, then repeat on their onloaded source weights."""

import copy
from functools import wraps
from types import MethodType
from typing import TYPE_CHECKING

import torch
from compressed_tensors.compressors import decompress_module
from compressed_tensors.quantization import QuantizationMetadata, QuantizationStatus
from compressed_tensors.utils import match_modules_set, match_named_modules
from compressed_tensors.utils.match import is_match
from torch.nn import Embedding, Linear, Module, Parameter
from torch.utils._pytree import tree_leaves

from llmcompressor.modeling.restructures.base import (
    ModuleRestructure,
    transfer_module_state,
)

if TYPE_CHECKING:
    from llmcompressor.modifiers import Modifier


def resolve_decompression_targets(
    model: Module, modifiers: list["Modifier"]
) -> set[Module]:
    """Resolve direct recipe targets and the partners their transforms modify."""
    from llmcompressor.core import State
    from llmcompressor.modifiers.pruning.expert_sparsity.base import (
        ExpertPruningModifierBase,
    )
    from llmcompressor.modifiers.pruning.expert_sparsity.utils import get_experts_router
    from llmcompressor.modifiers.transform.awq.base import AWQModifier
    from llmcompressor.modifiers.transform.awq.dynamic_mappings import (
        get_layer_mappings_from_model,
    )
    from llmcompressor.modifiers.transform.quip.base import QuIPModifier
    from llmcompressor.modifiers.transform.smoothquant.base import SmoothQuantModifier
    from llmcompressor.modifiers.transform.spinquant.base import SpinQuantModifier

    targets = set()
    for modifier in modifiers:
        if isinstance(modifier, SmoothQuantModifier):
            # Mapping inference normally happens at initialization, which comes later.
            prepared = modifier.model_copy(
                update={"mappings": modifier._infer_mappings_from_model(model)}
            )
            for mapping in prepared._resolve_mappings(model):
                targets.update((mapping.smooth_layer, *mapping.balance_layers))
        elif isinstance(modifier, SpinQuantModifier):
            # Initialization only infers mappings and transform configuration.
            # Use a copy so target resolution does not initialize the real modifier.
            prepared = modifier.model_copy()
            SpinQuantModifier.on_initialize(prepared, State(model=model))
            targets.update(module for _, module in prepared._get_targets(model))
            targets.update(
                module
                for _, module in match_named_modules(
                    model, [prepared.mappings.embedding]
                )
            )
            for mapping in prepared.norm_mappings:
                for modules in match_modules_set(
                    model, (mapping.norm, *mapping.linears)
                ):
                    targets.update(tree_leaves(modules))
        elif isinstance(modifier, QuIPModifier):
            config = modifier.transform_config or modifier._create_config()
            for scheme in config.config_groups.values():
                for arg in scheme.apply:
                    targets.update(
                        module
                        for _, module in match_named_modules(
                            model, arg.targets, arg.ignore
                        )
                    )
        elif isinstance(modifier, ExpertPruningModifierBase):
            for name, moe in model.named_modules():
                experts, router = get_experts_router(name, moe)
                if (
                    experts is None
                    or router is None
                    or is_match(name, moe, modifier.ignore)
                ):
                    continue
                targets.update(experts.modules())
                targets.update(router.modules())
        else:
            patterns = getattr(modifier, "resolved_targets", None)
            if patterns is None:
                patterns = getattr(modifier, "targets", None)
            if isinstance(patterns, str):
                patterns = [patterns]
            ignore = getattr(modifier, "ignore", None)
            if isinstance(ignore, str):
                ignore = [ignore]
            targets.update(
                module for _, module in match_named_modules(model, patterns, ignore)
            )

    # AWQ balances all layers in each mapping that contains a direct target.
    direct_targets = targets.copy()
    for modifier in modifiers:
        if not isinstance(modifier, AWQModifier):
            continue
        mappings = (
            modifier.mappings
            if modifier.mappings is not None
            else get_layer_mappings_from_model(model)
        )
        for mapping in mappings:
            for smooth, *balance in match_modules_set(
                model, (mapping.smooth_layer, *mapping.balance_layers)
            ):
                layers = set(smooth + tree_leaves(balance))
                if layers & direct_targets:
                    targets.update(layers)
    return targets


class DecompressionRestructure(ModuleRestructure):
    """Decompress input weights on meta, then repeat on their retained real sources."""

    def __init__(
        self,
        modifiers: list["Modifier"] | None = None,
        *,
        decompress_untargeted: bool = True,
    ):
        self.modifiers = modifiers or []
        self.decompress_untargeted = decompress_untargeted

    def restructure_targets(
        self,
        model: Module,
        mapping: dict[Module, dict],
    ) -> Module:
        candidates = [
            module
            for module in model.modules()
            if getattr(module, "quantization_status", None)
            in (QuantizationStatus.COMPRESSED, QuantizationStatus.DECOMPRESSED)
        ]
        if not candidates:
            return model

        targets = (
            set()
            if self.decompress_untargeted
            else resolve_decompression_targets(model, self.modifiers)
        )

        for module in candidates:
            if not self.decompress_untargeted and module not in targets:
                if module.quantization_status == QuantizationStatus.COMPRESSED:
                    self._wrap_compressed_forward(module)
                continue
            mapping[module]["restructures"].append(self)
            self._decompress(module)
        return model

    def restructure_and_transfer_sources(self, targets, device, offload_kwargs):
        """Decompress sources, transfer their weights, and release them."""
        for target, entry in targets.items():
            self._decompress(entry["source"])
            transfer_module_state(target, entry["source"])
            del entry["source"]

    @staticmethod
    def _decompress(module: Module) -> None:
        status = getattr(module, "quantization_status", None)
        if status == QuantizationStatus.COMPRESSED:
            decompress_module(module, leave_decompressed=False)
            DecompressionRestructure._fix_meta_shape(module)
        elif status == QuantizationStatus.DECOMPRESSED:
            # Loaders may have already unpacked the weights.
            QuantizationMetadata.clear_quantization(module)
            del module.quantization_status

    @staticmethod
    def _fix_meta_shape(module: Module) -> None:
        # Packed meta tensors can only approximate unpadded dimensions.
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

    @staticmethod
    def _wrap_compressed_forward(module: Module) -> None:
        """Execute an untouched packed module without changing its checkpoint state.

        Compressed-tensors does not provide packed forward kernels. Decompress a
        shallow module copy for the duration of a forward, leaving the original
        packed parameters and quantization metadata intact.
        """
        scheme = getattr(module, "quantization_scheme", None)
        if scheme is None or scheme.weights is None:
            return
        forward = module.forward
        if getattr(forward, "_llmcompressor_packed_forward", False):
            return
        if not isinstance(forward, MethodType):
            raise TypeError("A compressed module must have a bound forward method")

        @wraps(forward)
        def compressed_forward(self, *args, **kwargs):
            if (
                getattr(self, "quantization_status", None)
                != QuantizationStatus.COMPRESSED
            ):
                return forward.__func__(self, *args, **kwargs)
            temporary = copy.copy(self)
            temporary._parameters = dict(self._parameters)
            temporary._buffers = dict(self._buffers)
            temporary.quantization_scheme = copy.deepcopy(self.quantization_scheme)
            decompress_module(temporary, leave_decompressed=True)
            DecompressionRestructure._fix_meta_shape(temporary)
            return forward.__func__(temporary, *args, **kwargs)

        compressed_forward._llmcompressor_packed_forward = True
        module.forward = MethodType(compressed_forward, module)
