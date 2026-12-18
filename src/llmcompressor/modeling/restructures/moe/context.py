import contextlib
from contextvars import ContextVar
from dataclasses import dataclass

import torch


@dataclass
class _ExpertForward:
    """The shared activation and optional GPTQ increment for one expert loop."""

    input: torch.Tensor
    version: int
    gram: torch.Tensor | None = None
    stream: int | None = None
    precision: str | None = None


_expert_forward: ContextVar[_ExpertForward | None] = ContextVar(
    "expert_forward", default=None
)


@contextlib.contextmanager
def _expert_forward_context(inp: torch.Tensor):
    # Inference tensors have no mutation counter. A nested invocation must
    # shadow its parent even when its own input is ineligible.
    scope = None
    if (
        type(inp) is torch.Tensor
        and inp.device.type == "cuda"
        and inp.ndim == 2
        and inp.layout == torch.strided
        and not inp.is_inference()
    ):
        scope = _ExpertForward(inp, inp._version)
    token = _expert_forward.set(scope)
    try:
        yield
    finally:
        _expert_forward.reset(token)


_CALIBRATE_ALL_EXPERTS = False


def get_calibrate_all_experts_flag() -> bool:
    return _CALIBRATE_ALL_EXPERTS


@contextlib.contextmanager
def moe_calibration_context():
    global _CALIBRATE_ALL_EXPERTS

    restore_value, _CALIBRATE_ALL_EXPERTS = _CALIBRATE_ALL_EXPERTS, True
    try:
        yield
    finally:
        _CALIBRATE_ALL_EXPERTS = restore_value
