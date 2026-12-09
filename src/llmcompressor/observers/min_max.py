import torch
from torch import distributed as dist

from llmcompressor.observers.base import MinMaxTuple, Observer
from llmcompressor.observers.helpers import ema_reduce, resolve_averaging_constant

__all__ = ["MemorylessMinMaxObserver", "StaticMinMaxObserver", "MinMaxObserver"]


@Observer.register("memoryless_minmax")
class MemorylessMinMaxObserver(Observer):
    """
    Compute quantization parameters by taking the min/max of the observed value.
    """

    _act_sync_dict = {}

    def update_statistics_from_observed(self, observed: torch.Tensor) -> None:
        self.min_vals, self.max_vals = _get_min_max(observed)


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
    Compute quantization parameters by taking the moving average of min/max values,
    updated once per token so that the result does not depend on the calibration batch
    size or on how tokens are packed into rows.
    """

    _act_sync_dict = {
        "min_vals": dist.ReduceOp.AVG,
        "max_vals": dist.ReduceOp.AVG,
    }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.avg_constant = resolve_averaging_constant(self.args.observer_kwargs)

    def update_statistics_from_observed(self, observed: torch.Tensor) -> None:
        if self.avg_constant >= 1.0:
            # a constant of 1 disables averaging: keep the min/max of the whole
            # observation, as this observer did before updates became per token
            self.min_vals, self.max_vals = _get_min_max(observed)
            return

        # per-token min/max, keeping the observation (token) dimension
        min_vals = torch.amin(observed, dim=-1)
        max_vals = torch.amax(observed, dim=-1)

        self.min_vals = ema_reduce(
            getattr(self, "min_vals", None), min_vals, self.avg_constant
        )
        self.max_vals = ema_reduce(
            getattr(self, "max_vals", None), max_vals, self.avg_constant
        )


def _get_min_max(observed: torch.Tensor) -> MinMaxTuple:
    min_vals = torch.amin(observed, dim=(0, -1))
    max_vals = torch.amax(observed, dim=(0, -1))

    return min_vals, max_vals
