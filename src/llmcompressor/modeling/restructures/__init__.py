"""Model preparation on meta, deferred weight conversion, and restoration.

``RestructureHandler`` owns pending real sources while modifiers initialize the
live meta model. ``ModuleRestructure`` defines each conversion's lifecycle.
``RestructureEntry`` is the per-target record binding a live meta module to its
retained source and the ordered restructures registered on it. Materialization
and staging helpers live in ``llmcompressor.pipelines.sequential``; MoE
loading, linearization, and repacking live in :mod:`.moe`.
"""

from .base import ModuleRestructure, RestructureEntry
from .decompression import DecompressionRestructure
from .handler import RestructureHandler
from .moe.linearize import MoELinearizationRestructure
from .offset_norm import OffsetNormRestructure

__all__ = [
    "ModuleRestructure",
    "RestructureEntry",
    "RestructureHandler",
    "DecompressionRestructure",
    "MoELinearizationRestructure",
    "OffsetNormRestructure",
]
