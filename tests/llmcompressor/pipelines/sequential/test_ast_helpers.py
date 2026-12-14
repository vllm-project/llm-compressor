import functools
import importlib.util
import inspect
from types import FunctionType

import pytest
import torch
import torch.fx

from llmcompressor.pipelines.sequential.ast_helpers import (
    autowrap_forward,
    get_unwrapped_forward,
)


def _no_wraps_decorator(fn):
    """A decorator that does NOT use functools.wraps.

    This mirrors the shape of ``transformers.integrations.accelerate.
    force_accelerate_hooks`` (see ``transformers/integrations/accelerate.py``),
    which wraps ``forward`` with an inner ``def wrapped(self, *args, **kwargs)``
    without copying ``__wrapped__`` / ``__name__`` onto the wrapper. As a result
    ``inspect.unwrap`` cannot recover the original function and
    ``inspect.getsource`` returns the *wrapper's* source.
    """

    side_effect = {"called": 0}

    def wrapped(self, *args, **kwargs):
        side_effect["called"] += 1
        return fn(self, *args, **kwargs)

    wrapped._side_effect = side_effect
    return wrapped


class _DecoratedForwardModule(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(4, 4)

    @_no_wraps_decorator
    def forward(self, x):
        return self.linear(x)


class _PlainForwardModule(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(4, 4)

    def forward(self, x):
        return self.linear(x)


@pytest.mark.regression
def test_autowrap_forward_handles_unwrapped_decorator():
    """autowrap_forward must not raise KeyError when ``forward`` is wrapped by a
    decorator that omits ``functools.wraps``.

    Regression test for the closure-unwrap bug: previously
    ``inspect.getsource`` returned the wrapper's source (defining a function
    named ``wrapped``), so the ``namespace["forward"]`` lookup raised
    ``KeyError: 'forward'`` and sequential-pipeline calibration could not trace
    such modules at all.
    """
    module = _DecoratedForwardModule()

    with autowrap_forward(module, ignore=[]):
        pass

    # The autowrapped forward should be callable and produce correct output.
    x = torch.randn(2, 4)
    expected = module.linear(x)
    with torch.no_grad():
        out = module(x)
    assert torch.allclose(out, expected)
    # The decorator's side effect must still fire, proving the decorator was
    # re-applied (getsource on the original includes the decorator line, so
    # exec re-applies it).
    assert module.forward._side_effect["called"] == 1


@pytest.mark.regression
def test_autowrap_forward_plain_module_unchanged():
    """autowrap_forward behaviour for an undecorated forward is unchanged."""
    module = _PlainForwardModule()

    with autowrap_forward(module, ignore=[]):
        pass

    x = torch.randn(2, 4)
    expected = module.linear(x)
    with torch.no_grad():
        out = module(x)
    assert torch.allclose(out, expected)


@pytest.mark.unit
def test_get_unwrapped_forward_plain_module():
    """`get_unwrapped_forward` returns the function which implements `forward`."""
    module = _PlainForwardModule()

    forward = get_unwrapped_forward(module)

    assert isinstance(forward, FunctionType)  # not a bound method
    assert forward is _PlainForwardModule.forward


@pytest.mark.unit
def test_get_unwrapped_forward_strips_no_wraps_decorator():
    """`get_unwrapped_forward` recovers the original function from a decorator which
    does not use `functools.wraps`.

    `module.forward` is a bound method wrapping the decorator's `wrapped` function, so
    the original `forward` is only reachable through the wrapper's closure cells.
    """
    module = _DecoratedForwardModule()

    forward = get_unwrapped_forward(module)

    assert isinstance(forward, FunctionType)
    assert forward.__name__ == "forward"
    assert "def forward" in inspect.getsource(forward)


@pytest.mark.unit
def test_get_unwrapped_forward_functools_wraps_decorator():
    """`inspect.unwrap` handles decorators which do use `functools.wraps`."""

    def _wraps_decorator(fn):
        @functools.wraps(fn)
        def wrapped(self, *args, **kwargs):
            return fn(self, *args, **kwargs)

        return wrapped

    class _WrapsDecoratedModule(torch.nn.Module):
        @_wraps_decorator
        def forward(self, x):
            return x

    forward = get_unwrapped_forward(_WrapsDecoratedModule())

    assert isinstance(forward, FunctionType)
    assert forward.__name__ == "forward"


_LAZY_ANNOTATIONS_SOURCE = """\
from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from missing_module import MissingCache


class LazyAnnotationsModule(torch.nn.Module):
    def forward(self, x: torch.Tensor, cache: MissingCache | None = None):
        return x
"""


@pytest.mark.regression
def test_autowrap_forward_keeps_lazy_annotations(tmp_path):
    """autowrap_forward must keep annotations lazy in the recompiled forward.

    ``inspect.getsource`` returns only the ``def`` block, so the module-level
    ``from __future__ import annotations`` is missing from the recompiled source.
    Without it, an annotation that names a symbol imported under ``TYPE_CHECKING``
    (e.g. ``MtpCache`` in Transformers' ``MtpModel``) is evaluated eagerly when the
    autowrapped forward is compiled and raises ``NameError``.
    """
    source = tmp_path / "lazy_annotations_module.py"
    source.write_text(_LAZY_ANNOTATIONS_SOURCE)
    spec = importlib.util.spec_from_file_location("lazy_annotations_module", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    instance = module.LazyAnnotationsModule()
    with autowrap_forward(instance, ignore=[]):
        x = torch.ones(2, 4)
        assert torch.equal(instance(x), x)
