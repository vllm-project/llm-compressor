# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Observers that fit codebook qparams for codebook weight formats."""

import math
from typing import ClassVar

import torch
from compressed_tensors.quantization import QuantizationType
from loguru import logger
from torch import distributed as dist
from torch.utils.hooks import RemovableHandle

from llmcompressor.modifiers.experimental.lutb.observers.codebook_fitting import (
    fit_lut_b_codebook,
)
from llmcompressor.modifiers.utils.hooks import HooksMixin
from llmcompressor.observers.base import Observer

__all__ = ["CodebookMSEObserver", "CodebookIMatrixObserver"]

IMATRIX_PRECISION = torch.float32


class _CodebookObserver(Observer):
    """Base class that fits codebook qparams when the weight is observed."""

    _stats_attrs = ["_fitted_codebooks", "_fitted_scales"]

    def __init__(self, base_name: str, args, **kwargs):
        if base_name != "weight":
            raise ValueError("Codebook observers currently support weights only")
        super().__init__(base_name=base_name, args=args, **kwargs)
        self.fit_kwargs = dict(self.args.observer_kwargs or {})
        unexpected = set(self.fit_kwargs) - {
            "scale_fit_iterations",
            "max_tiles_per_chunk",
        }
        if unexpected:
            raise TypeError(
                f"Unexpected codebook observer options: {sorted(unexpected)}"
            )
        if self.args.type != QuantizationType.CODEBOOK:
            raise ValueError(
                f"{type(self).__name__} requires type='codebook', got {self.args.type}"
            )

    @torch.no_grad()
    def forward(self, observed: torch.Tensor) -> "_CodebookObserver":
        """Fit from the original weight tensor; tile reshaping happens in the fitter."""
        if observed.numel() == 0 or (self.is_weight_obs and self.has_statistics):
            return self
        if not self.is_weight_obs:
            raise ValueError(
                "Codebook observers currently support weight quantization only"
            )
        if not observed.is_floating_point():
            raise TypeError(
                "Codebook fitting expects floating point weights, got "
                f"{observed.dtype}"
            )
        codebooks, scales = fit_lut_b_codebook(
            observed,
            self.args,
            importance=self._importance(observed),
            **self.fit_kwargs,
        )
        self._fitted_codebooks = codebooks
        self._fitted_scales = scales
        return self

    def _importance(self, weight: torch.Tensor) -> torch.Tensor | None:
        return None

    @torch.no_grad()
    def get_qparams(self) -> dict[str, torch.Tensor]:
        if not self.has_statistics:
            raise AssertionError(
                "No codebook fit available. Call observer(weight) first."
            )
        codebooks = self._fitted_codebooks
        scales = self._fitted_scales
        self.delete_statistics(check_fused=False)
        return {"codebook": codebooks, "scale": scales}

    def update_statistics_from_observed(self, observed: torch.Tensor) -> None:
        # Fitting is in forward so observers receive the original weight shape.
        raise NotImplementedError


@Observer.register("codebook_mse")
class CodebookMSEObserver(_CodebookObserver):
    """Fit codebook parameters by minimizing unweighted weight reconstruction MSE."""


@Observer.register("codebook_imatrix")
class CodebookIMatrixObserver(_CodebookObserver):
    """Fit codebook parameters by minimizing activation-importance weighted MSE."""

    requires_calibration_data: ClassVar[bool] = True

    _act_sync_dict = {
        "_imatrix_sum": dist.ReduceOp.SUM,
        "_imatrix_count": dist.ReduceOp.SUM,
    }
    _stats_attrs = ["_fitted_codebooks", "_fitted_scales"]

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._imatrix_sum: torch.Tensor | None = None
        self._imatrix_count: torch.Tensor | None = None
        self._imatrix_hook: RemovableHandle | None = None

    def attach(self, module: torch.nn.Module) -> None:
        if self._imatrix_hook is not None:
            self._imatrix_hook.remove()
        weight = getattr(module, "weight", None)
        if weight is None or weight.ndim < 2:
            raise ValueError("codebook_imatrix requires a module with a matrix weight")
        self._weight_shape = tuple(weight.shape)
        in_features = weight.shape[-1]
        self._imatrix_sum = torch.zeros(
            in_features, dtype=IMATRIX_PRECISION, device=weight.device
        )
        self._imatrix_count = torch.zeros((), dtype=torch.int64, device=weight.device)

        def _hook(mod, args):
            if (
                HooksMixin._HOOKS_DISABLED
                and getattr(self, "_imatrix_hook", None)
                not in HooksMixin._HOOKS_KEEP_ENABLED
            ):
                return
            x = args[0] if isinstance(args, tuple) else args
            if isinstance(x, tuple):
                x = x[0]
            if not isinstance(x, torch.Tensor) or x.numel() == 0:
                return
            x = x.detach().to(dtype=IMATRIX_PRECISION)
            if x.ndim == 1:
                x = x.unsqueeze(0)
            if x.shape[-1] != in_features:
                raise ValueError(
                    "codebook_imatrix input width does not match weight: "
                    f"{x.shape[-1]} != {in_features}"
                )
            self._imatrix_sum = self._imatrix_sum.to(x.device)
            self._imatrix_count = self._imatrix_count.to(x.device)
            self._imatrix_sum.add_(x.square().sum(dim=tuple(range(x.ndim - 1))))
            self._imatrix_count.add_(math.prod(x.shape[:-1]))

        self._imatrix_hook = module.register_forward_pre_hook(_hook)

    def detach(self, module: torch.nn.Module) -> None:
        if self._imatrix_hook is not None:
            self._imatrix_hook.remove()
            self._imatrix_hook = None

    def _importance(self, weight: torch.Tensor) -> torch.Tensor:
        if self._imatrix_sum is None or self._imatrix_count is None:
            raise RuntimeError("codebook_imatrix observer is not attached to a module")
        if self._imatrix_count.item() == 0:
            raise ValueError(
                "codebook_imatrix requires calibration inputs; no importance data "
                "was collected"
            )
        importance = self._imatrix_sum / self._imatrix_count.to(torch.float32)
        if importance.numel() != weight.shape[-1]:
            raise ValueError(
                "codebook_imatrix size does not match the weight input dimension: "
                f"{importance.numel()} != {weight.shape[-1]}"
            )
        if not torch.isfinite(importance).all() or torch.any(importance < 0):
            raise ValueError(
                "codebook_imatrix importance must be finite and non-negative"
            )
        if torch.all(importance == 0):
            logger.warning("codebook_imatrix is all zero; using uniform importance")
            return torch.ones_like(importance)
        return importance / importance.mean().clamp_min(torch.finfo(torch.float32).tiny)
