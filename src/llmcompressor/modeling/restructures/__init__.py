"""Single-pass model restructuring on meta.

``ModuleRestructure`` converts the meta model once and describes converted tensors
as derivations held by a ``compressed_tensors.offload.store.TensorStore``.
``RestructureHandler`` applies restructures in order. MoE loading, linearization,
and repacking live in :mod:`.moe`.
"""

from .base import ModuleRestructure, derive_module
from .decompression import DecompressionRestructure
from .handler import RestructureHandler
from .moe.linearize import MoELinearizationRestructure
from .offset_norm import OffsetNormRestructure

__all__ = [
    "ModuleRestructure",
    "derive_module",
    "RestructureHandler",
    "DecompressionRestructure",
    "MoELinearizationRestructure",
    "OffsetNormRestructure",
]
