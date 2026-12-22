"""
Temporary calibration restructuring and restoration for offset-norm layers.

Some architectures (Gemma, Qwen3Next) use an offset normalization pattern where
the forward pass computes ``output * (1 + weight)`` instead of the standard
``output * weight``.  This breaks any modifier that smooths norm weights
(AWQ, SmoothQuant, SpinQuant) because dividing a (1+weight) parameter by scales
produces incorrect results.

This module provides the infrastructure to temporarily replace offset-norm
modules with standard-norm equivalents during calibration, and restore the
original convention after modifiers have run.

Key components:
- NormCalibrationModule: Abstract base class for norm calibration modules
- OffsetNormRestructure: Temporary norm conversion and restoration
"""

from abc import ABC, abstractmethod
from collections.abc import Mapping
from types import MappingProxyType

import torch
from compressed_tensors.registry import RegistryMixin, standardize_lookup_name

from llmcompressor.modeling.restructures.base import (
    ModuleRestructure,
    RestructureEntry,
    replace_module_references,
    transfer_module_state,
)

__all__ = [
    "NormCalibrationModule",
    "get_norm_calibration_targets",
    "OffsetNormRestructure",
]


class NormCalibrationModule(ABC, torch.nn.Module, RegistryMixin):
    """
    Abstract base class for norm calibration modules.

    Calibration modules replace original norm modules during the calibration
    phase so that modifiers see standard ``output * weight`` semantics.
    """

    @abstractmethod
    def restore(self, original: torch.nn.Module) -> torch.nn.Module:
        """
        Restore the original module with updated weights.

        Returns:
            The original module with weights converted back to offset convention
        """
        ...


@NormCalibrationModule.register(
    "GemmaRMSNorm",
    alias=[
        "Gemma2RMSNorm",
        "Gemma3RMSNorm",
        "MuseGlimmerTextCenteredRMSNorm",
        "Qwen3NextRMSNorm",
        "Qwen3_5RMSNorm",
        "Qwen3_5MoeRMSNorm",
        "VaultGemmaRMSNorm",
        "RecurrentGemmaRMSNorm",
        "T5GemmaRMSNorm",
        "T5Gemma2RMSNorm",
        "Step3p7RMSNorm",
        "MiniMaxM3VLRMSNorm",
        "MuseSparkTextCenteredRMSNorm",
    ],
)
class CalibrationOffsetNorm(NormCalibrationModule):
    """
    Replaces offset-norm modules (``output * (1 + weight)``) with standard-norm
    equivalents (``output * weight``) during calibration.

    On conversion: ``self.weight = 1 + original.weight``
    On restore: ``original.weight = self.weight - 1``
    """

    def __init__(self, original: torch.nn.Module):
        super().__init__()
        self.eps = original.eps
        self._orig_dtype = original.weight.dtype
        self.weight = torch.nn.Parameter(
            (1.0 + original.weight.data.float()).to(original.weight.dtype)
        )

    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output = self._norm(x.float())
        output = output * self.weight.float()
        return output.type_as(x)

    def restore(self, original: torch.nn.Module) -> torch.nn.Module:
        original.weight.data = (self.weight.data.float() - 1.0).to(self._orig_dtype)
        return original


class OffsetNormRestructure(ModuleRestructure):
    """Own offset-norm conversion, materialization, and restoration."""

    def __init__(self):
        # Retain native sources until calibration finishes and they can be restored.
        self._original_modules: dict[NormCalibrationModule, torch.nn.Module] = {}

    @property
    def original_modules(self) -> Mapping[NormCalibrationModule, torch.nn.Module]:
        """Read-only view of the native sources retained until restore."""
        return MappingProxyType(self._original_modules)

    def restructure_targets(
        self,
        model: torch.nn.Module,
        mapping: dict[torch.nn.Module, RestructureEntry],
    ) -> torch.nn.Module:
        targets = get_norm_calibration_targets(model)
        for _, original, class_name in targets:
            target = NormCalibrationModule.load_from_registry(
                class_name, original=original
            )
            entry = mapping.pop(original)
            entry.register(self)
            mapping[target] = entry
            model = replace_module_references(model, original, target)
        return model

    def restructure_and_transfer_sources(
        self,
        targets: dict[torch.nn.Module, RestructureEntry],
    ) -> None:
        for target, entry in targets.items():
            # onload
            source = entry.take_source()
            # create real source CalibrationOffsetNorm module from source weights
            converted = type(target)(original=source)
            transfer_module_state(target, converted)
            # A shallow-copied holder can have a forward bound to the old meta norm.
            source.forward = source.forward.__func__.__get__(source)
            self._original_modules[target] = source

    def restore(self, model, modules):
        for target in modules.values():
            if target in self._original_modules:
                original = self._original_modules.pop(target)
                model = replace_module_references(
                    model, target, target.restore(original)
                )
                # Update subgraph_modules
                for alias, module in modules.items():
                    if module is target:
                        modules[alias] = original
        return model


def get_norm_calibration_targets(
    model: torch.nn.Module,
) -> list[tuple[str, torch.nn.Module, str]]:
    """Return registered norms that require calibration restructuring."""
    return [
        (name, module, module.__class__.__name__)
        for name, module in model.named_modules()
        if _is_registered(module.__class__.__name__, NormCalibrationModule)
    ]


def _is_registered(name: str, subclass: RegistryMixin):
    lookup = standardize_lookup_name(name)
    return (
        lookup in subclass.registered_names() or lookup in subclass.registered_aliases()
    )
