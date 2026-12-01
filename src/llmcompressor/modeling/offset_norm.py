"""
Calibration restructuring for offset-norm layers.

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

import torch
from compressed_tensors.registry import RegistryMixin, standardize_lookup_name

from llmcompressor.modeling.module_restructure import (
    ModuleRestructure,
    replace_module,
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

    is_permanent: bool = False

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

    is_permanent = False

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

    requires_restore = True

    def restructure_targets(
        self,
        model: torch.nn.Module,
        mapping: dict[torch.nn.Module, dict],
    ) -> torch.nn.Module:
        targets = get_norm_calibration_targets(model)
        for name, source, class_name in targets:
            target = NormCalibrationModule.load_from_registry(
                class_name, original=source
            )
            entry = mapping.pop(source)
            entry["restructures"].append(self)
            mapping[target] = entry
            model = replace_module(model, source, target)
        return model

    def restructure_sources(self, targets, device, offload_kwargs):
        for target, entry in targets.items():
            converted = type(target)(original=entry["source"])
            transfer_module_state(target, converted)
            entry["materialized"] = True

    def restore(self, model, targets, modules=None):
        for target, entry in targets.items():
            source = entry["source"]
            source.forward = source.forward.__func__.__get__(source)
            target.restore(source)
            model = replace_module(model, target, source)
            if modules is not None:
                for name, module in modules.items():
                    if module is target:
                        modules[name] = source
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
