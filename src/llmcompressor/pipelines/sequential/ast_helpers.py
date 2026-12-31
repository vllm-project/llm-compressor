import __future__

import ast
import contextlib
import inspect
import linecache
import sys
import textwrap
import traceback
from types import FunctionType
from typing import Callable

import torch
from compressed_tensors.utils import patch_attr

from llmcompressor.pipelines.sequential.ast_utils import AutoWrapper

__all__ = ["autowrap_forwards", "append_autowrap_source_on_fail"]


def get_unwrapped_forward(module: torch.nn.Module) -> Callable:
    """
    Get the original function which implements the `forward` method of a module,
    stripping away any decorators which may have been applied to it.

    `inspect.unwrap` only follows the `__wrapped__` attribute, which is set by
    decorators which use `functools.wraps`. Decorators which do not use
    `functools.wraps`, such as transformers' `force_accelerate_hooks` (see
    `transformers/integrations/accelerate.py`), leave no `__wrapped__` attribute
    behind, meaning that `inspect.getsource` returns the source of the *wrapper*,
    which defines a function named `wrapped` rather than `forward`. In this case,
    fall back to searching the wrapper's closure cells for the original function.

    Note that the source of the original function includes its decorator lines,
    meaning that decorators are reapplied when the source is recompiled and their
    behavior is preserved (e.g. accelerate hook setup).

    :param module: module whose forward function should be retrieved
    :return: function which implements the module's forward method
    """
    forward = inspect.unwrap(module.forward)

    # `module.forward` is a bound method, whose underlying function holds the closure
    if inspect.ismethod(forward):
        forward = forward.__func__

    if getattr(forward, "__name__", None) == "forward":
        return forward

    for cell in getattr(forward, "__closure__", None) or ():
        try:
            contents = cell.cell_contents
        except ValueError:  # cell is empty
            continue

        if isinstance(contents, FunctionType) and contents.__name__ == "forward":
            return contents

    return forward


@contextlib.contextmanager
def autowrap_forwards(modules: list[torch.nn.Module], ignore: list[str]):
    """
    Replace the `forward` method of the given modules with a recompiled version where
    all untraceble code patterns are removed and replaced with torch.fx function
    wrappers

    :param modules: list of modules whose forward methods should be replaced
    :param ignore: explicit list of function names to wrap
    """
    with contextlib.ExitStack() as stack:
        for module in modules:
            if not isinstance(module, (torch.nn.ModuleList, torch.nn.ModuleDict)):
                stack.enter_context(autowrap_forward(module, ignore))
        yield


@contextlib.contextmanager
def autowrap_forward(module: torch.nn.Module, ignore: list[str]):
    """
    Replace the `forward` method of the given module with a recompiled version where
    all untraceble code patterns are removed and replaced with torch.fx function
    wrappers.

    For a list of untraceable code patterns and their explainations, see
    https://github.com/vllm-project/llm-compressor/pull/1411

    :param module: module whose forward method should be replaced
    :param ignore: explicit list of function names to wrap
    """
    # check forward method is implemented
    if module.forward.__name__ == "_forward_unimplemented":
        raise ValueError(
            "Cannot calibrate model which does not implement `forward` method. Please "
            "either implement a forward method on the model, or pass a submodule to "
            "`oneshot`. For example, `oneshot(model.thinker, ...)`"
        )

    # get source code of module forward
    forward_fn = get_unwrapped_forward(module)
    source = inspect.getsource(forward_fn)
    source = textwrap.dedent(source)
    tree = ast.parse(source)

    # construct namespace for our new code
    namespace = getattr(forward_fn, "__globals__", None)
    if namespace is None:
        defining_module = sys.modules[module.__class__.__module__]
        namespace = defining_module.__dict__
    namespace = namespace.copy()
    namespace.update({"torch.fx.wrap": torch.fx.wrap})
    namespace.update({"self": module})

    closure_cells = {}
    freevars = forward_fn.__code__.co_freevars
    if "__class__" in freevars:
        closure_cells = dict(zip(freevars, forward_fn.__closure__, strict=True))

    # autowrap untraceable code
    lexical_names = {*closure_cells, "super"} if closure_cells else None
    auto_wrapper = AutoWrapper(namespace, ignore, lexical_names=lexical_names)
    tree = auto_wrapper.auto_wrap(tree)
    if closure_cells:
        # Compile forward in a lexical scope so the compiler emits free-variable
        # lookups. Keep FX helper definitions at module level for torch.fx.wrap.
        # Synthetic bindings must not capture names from the original method.
        referenced_names = {
            node.id for node in ast.walk(tree) if isinstance(node, ast.Name)
        }
        used_names = set(namespace) | closure_cells.keys() | referenced_names
        scope_name = "_autowrap_scope"
        factory_name = "make_forward"
        forward_def = tree.body[-1]
        method_name = forward_def.name
        if method_name in referenced_names or method_name in closure_cells:
            method_name = "_autowrapped_forward"
        while {scope_name, factory_name} & used_names or (
            method_name != forward_def.name and method_name in used_names
        ):
            scope_name += "_"
            factory_name += "_"
            if method_name != forward_def.name:
                method_name += "_"
        forward_def.name = method_name
        helpers = ast.unparse(ast.Module(body=tree.body[:-1], type_ignores=[]))
        forward = textwrap.indent(ast.unparse(forward_def), "        ")
        bindings = "".join(f"    {name} = None\n" for name in closure_cells)
        source = (
            f"{helpers}\ndef {scope_name}():\n{bindings}"
            f"    def {factory_name}():\n{forward}\n"
            f"        return {method_name}\n"
            f"    return {factory_name}"
        )
    else:
        source = ast.unparse(tree)

    # compile new forward function from autowrapped code
    filename = f"<Autowrapped {module.__class__.__name__} {id(module)}>"
    # `inspect.getsource` only returns the `def` block, not the module-level
    # `from __future__ import annotations`. Without that flag, annotations which
    # reference names imported only under `TYPE_CHECKING` (e.g. `MtpCache` in
    # transformers' `MtpModel.forward`) are evaluated eagerly at compile time and
    # raise `NameError`. The source function records the future import in its code
    # object, so carry the flag over from there. The recompiled forward then keeps
    # the annotation behaviour of its module: functions from modules without the
    # future import still evaluate their annotations eagerly.
    flags = forward_fn.__code__.co_flags & __future__.annotations.compiler_flag
    code = compile(
        source,
        filename=filename,
        mode="exec",
        flags=flags,
        dont_inherit=True,
    )
    with append_autowrap_source_on_fail():
        exec(code, namespace)  # ensure ns of functions is the same ns as torch.fx.wrap
        if closure_cells:
            factory_code = namespace.pop(scope_name)().__code__
            # Use the original cells, including the class where forward was defined.
            factory = FunctionType(
                factory_code,
                namespace,
                closure=tuple(closure_cells[name] for name in factory_code.co_freevars),
            )
            compiled_forward = factory()
            if method_name != forward_fn.__name__:
                compiled_forward.__name__ = forward_fn.__name__
                inspect.unwrap(compiled_forward).__name__ = forward_fn.__name__
        else:
            compiled_forward = namespace["forward"]

    # enable better tracebacks if autowrapped code fails
    linecache.cache[filename] = (
        len(source),
        None,
        [line + "\n" for line in source.splitlines()],
        filename,
    )

    # patch forward with autowrapped forward
    new_forward = compiled_forward.__get__(module)
    with patch_attr(module, "forward", new_forward):
        yield


@contextlib.contextmanager
def append_autowrap_source_on_fail():
    try:
        yield
    except Exception as exception:
        _exc_type, _exc_value, exc_tb = sys.exc_info()
        tb_list = traceback.extract_tb(exc_tb)

        for frame in reversed(tb_list):
            if "Autowrapped" in frame.filename:
                source_lines = linecache.getlines(frame.filename)
                lineno = frame.lineno

                # annotate failing line
                source_lines = [
                    ("> " if i + 1 == lineno else "  ") + line
                    for i, line in enumerate(source_lines)
                ]

                message = f"--- {frame.filename}:{lineno} ---\n"
                message += "".join(source_lines)
                message += f"\n\n{exception}"
                raise RuntimeError(message) from exception

        raise exception
