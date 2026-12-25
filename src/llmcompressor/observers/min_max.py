import math

import torch
from torch import distributed as dist

from llmcompressor.observers.base import MinMaxTuple, Observer
from llmcompressor.observers.helpers import lerp

__all__ = [
    "MemorylessMinMaxObserver",
    "MXFP4CeilXObserver",
    "StaticMinMaxObserver",
    "MinMaxObserver",
]


_DEFAULT_CEIL_X_SCALE_FACTOR = 7 / 7.25


@Observer.register("memoryless_minmax")
class MemorylessMinMaxObserver(Observer):
    """
    Compute quantization parameters by taking the min/max of the observed value.
    """

    _act_sync_dict = {}

    def update_statistics_from_observed(self, observed: torch.Tensor) -> None:
        self.min_vals, self.max_vals = _get_min_max(observed)


@Observer.register("mxfp4_ceil_x")
class MXFP4CeilXObserver(MemorylessMinMaxObserver):
    """Scale observed min/max by ``scale_factor`` before qparam generation."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.scale_factor = self.args.observer_kwargs.get(
            "scale_factor", _DEFAULT_CEIL_X_SCALE_FACTOR
        )
        if not math.isfinite(self.scale_factor) or self.scale_factor <= 0:
            raise ValueError(
                f"scale_factor must be finite and positive, got {self.scale_factor}"
            )

    def update_statistics_from_observed(self, observed: torch.Tensor) -> None:
        super().update_statistics_from_observed(observed)
        self.min_vals *= self.scale_factor
        self.max_vals *= self.scale_factor


@Observer.register("static_minmax")
class StaticMinMaxObserver(MemorylessMinMaxObserver):
    """
    Compute quantization parameters by taking the min/max of all observed values.
    """

    _act_sync_dict = {
        "min_vals": dist.ReduceOp.MIN,
        "max_vals": dist.ReduceOp.MAX,
    }

    def update_statistics_from_observed(self, observed: torch.Tensor) -> None:
        min_vals, max_vals = _get_min_max(observed)

        if hasattr(self, "min_vals"):
            self.min_vals = torch.min(min_vals, self.min_vals)
            self.max_vals = torch.max(max_vals, self.max_vals)
        else:
            self.min_vals = min_vals
            self.max_vals = max_vals


@Observer.register("minmax")
class MinMaxObserver(Observer):
    """
    Compute quantization parameters by taking the moving average of min/max values.

    Activations are averaged once per calibration sample rather than once per batch,
    so results do not depend on the calibration batch size.
    """

    _update_per_sample = True

    _act_sync_dict = {
        "min_vals": dist.ReduceOp.AVG,
        "max_vals": dist.ReduceOp.AVG,
    }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.avg_constant = self.args.observer_kwargs.get("averaging_constant", 0.01)

    def update_statistics_from_observed(self, observed: torch.Tensor) -> None:
        min_vals, max_vals = _get_min_max(observed)

        if hasattr(self, "min_vals") and self.avg_constant != 1.0:
            min_vals = lerp(self.min_vals, min_vals, self.avg_constant)
            max_vals = lerp(self.max_vals, max_vals, self.avg_constant)

        self.min_vals = min_vals
        self.max_vals = max_vals


def _get_min_max(observed: torch.Tensor) -> MinMaxTuple:
    min_vals = torch.amin(observed, dim=(0, -1))
    max_vals = torch.amax(observed, dim=(0, -1))

    return min_vals, max_vals
