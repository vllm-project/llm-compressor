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


def _load_module_from_source(name: str, source_text: str, tmp_path):
    """Write ``source_text`` to a real file and import it as a module.

    ``inspect.getsource`` needs the source to be readable from disk, which is
    what ``autowrap_forward`` relies on.
    """
    path = tmp_path / f"{name}.py"
    path.write_text(source_text)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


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
    module = _load_module_from_source(
        "lazy_annotations_module", _LAZY_ANNOTATIONS_SOURCE, tmp_path
    )

    instance = module.LazyAnnotationsModule()
    with autowrap_forward(instance, ignore=[]):
        x = torch.ones(2, 4)
        assert torch.equal(instance(x), x)


_EAGER_ANNOTATIONS_SOURCE = """\
import torch


class EagerAnnotationsModule(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x
"""


@pytest.mark.unit
def test_autowrap_forward_keeps_eager_annotations(tmp_path):
    """autowrap_forward must not make annotations lazy for a module that does not
    use `from __future__ import annotations`.

    The future flag is carried over from the source function's code object, so a
    module without it keeps evaluated annotations in the recompiled forward.
    """
    module = _load_module_from_source(
        "eager_annotations_module", _EAGER_ANNOTATIONS_SOURCE, tmp_path
    )

    instance = module.EagerAnnotationsModule()
    with autowrap_forward(instance, ignore=[]):
        annotations = instance.forward.__annotations__

    assert annotations == {"x": torch.Tensor, "return": torch.Tensor}


@pytest.mark.regression
def test_autowrap_forward_preserves_defining_class():
    class Base(torch.nn.Module):
        def forward(self, value):
            return value + 1

    class Parent(Base):
        def forward(self, *args):
            values = tuple((*args,))
            return super().forward(*values) * 2

    class Child(Parent):
        pass

    module = Child()

    with autowrap_forward(module, ignore=[]):
        assert module(3) == 8


@pytest.mark.regression
def test_autowrap_forward_preserves_nested_class_context():
    make_forward = 5

    class Base(torch.nn.Module):
        def forward(self, value):
            return value + 1

    class Child(Base):
        def forward(self, value):
            nonlocal make_forward

            def call_parent(instance):
                return super().forward(value)

            make_forward += 1
            return call_parent(self) + make_forward

    module = Child()

    with autowrap_forward(module, ignore=[]):
        assert module(3) == 10

    assert make_forward == 6


@pytest.mark.regression
def test_autowrap_forward_supports_zero_argument_super():
    class Base(torch.nn.Module):
        def forward(self, value):
            return value + 1

    class Child(Base):
        def forward(self, value):
            return super().forward(value) * 2

    module = Child()

    with autowrap_forward(module, ignore=[]):
        assert module(3) == 8
        traced = torch.fx.symbolic_trace(torch.nn.Sequential(module))
        assert traced(3) == 8


def make_forward(value):
    return value * 2


@pytest.mark.regression
def test_autowrap_forward_preserves_global_factory_name():
    class Base(torch.nn.Module):
        def forward(self, value):
            return value + 1

    class Child(Base):
        def forward(self, value):
            return make_forward(super().forward(value))

    module = Child()
    assert module(3) == 8
    with autowrap_forward(module, ignore=[]):
        assert module(3) == 8


def forward(value):
    return value * 2


@pytest.mark.regression
def test_autowrap_forward_preserves_global_forward_in_defaults():
    class Base(torch.nn.Module):
        def forward(self, value):
            return value + 1

    class Child(Base):
        def forward(self, value=forward(3)):
            if value < 0:
                return super().forward(value)
            return value

    module = Child()
    assert module() == 6
    with autowrap_forward(module, ignore=[]):
        assert module.forward.__name__ == "forward"
        assert module() == 6
