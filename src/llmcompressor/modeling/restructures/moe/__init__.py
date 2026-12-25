"""MoE checkpoint mappings, calibration experts, linearization, and repacking.

Architecture adapters register replacements with ``LinearExperts2D``. Load-time
mappings can construct those experts directly; ``MoELinearizationRestructure``
converts fused experts when materializing their weights during calibration.
"""
