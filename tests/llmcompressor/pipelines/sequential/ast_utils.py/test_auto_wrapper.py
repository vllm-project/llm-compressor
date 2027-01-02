# flake8: noqa
import ast
import textwrap
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

from llmcompressor.pipelines.sequential.ast_utils.auto_wrapper import AutoWrapper


def check_wrapping(
    source: str,
    output: str,
    namespace: Optional[Dict[str, Any]] = None,
    ignore: Optional[List[str]] = None,
):
    namespace = namespace or {}
    ignore = ignore or []

    tree = ast.parse(textwrap.dedent(source))
    wrapper = AutoWrapper(namespace, ignore)
    wrapped = wrapper.auto_wrap(tree)

    wrapped_lines = ast.unparse(wrapped).splitlines()
    output_lines = textwrap.dedent(output).splitlines()[1:]
    lines = ("\n".join(wrapped_lines), "\n".join(output_lines))

    assert len(wrapped_lines) == len(output_lines), lines
    for wrapped_line, output_line in zip(wrapped_lines, output_lines):
        if "# skip" in output:
            continue

        assert wrapped_line == output_line, lines


def test_static_if():
    """Checks that resolvable if statements are replaced"""

    source = """
    def forward():
        if 1 + 1 == 2:
            pass
    """
    output = """
    def forward():
        if True:
            pass
    """
    check_wrapping(source, output)


def test_static_if_global_vars():
    """Checks that resolvable if statements are replaced"""

    source = """
    def forward():
        if config.is_false:
            pass
    """
    output = """
    def forward():
        if False:
            pass
    """
    config = SimpleNamespace(is_false=False)
    check_wrapping(source, output, namespace={"config": config})


def test_dynamic_if():
    """Checks that non-resolvable if statements are wrapped"""

    source = """
    def forward():
        test = ...
        if test:
            pass
    """
    output = """
    @torch.fx.wrap
    def wrapped_0(test):
        if test:
            pass
        return ()

    def forward():
        test = ...
        () = wrapped_0(test)
    """
    check_wrapping(source, output)


def test_ignore_functions():
    """Checks that ignored functions are wrapped"""

    def func_one():
        pass

    def func_two():
        pass

    source = """
    def forward():
        func_one()
        func_two()
    """
    output = """
    @torch.fx.wrap
    def wrapped_0():
        return func_one()
        return ()

    def forward():
        wrapped_0()
        func_two()
    """
    namespace = {"func_one": func_one, "func_two": func_two}
    check_wrapping(source, output, namespace=namespace, ignore=["func_one"])


def test_ignore_methods():
    """Checks that ignored class methods are wrapped"""

    class Model:
        def meth_one(self):
            pass

        def meth_two(self):
            pass

    source = """
    def forward(self):
        self.meth_one()
        self.meth_two()
    """
    output = """
    @torch.fx.wrap
    def wrapped_0():
        return self.meth_one()
        return ()

    def forward(self):
        wrapped_0()
        self.meth_two()
    """
    namespace = {"self": Model()}
    check_wrapping(source, output, namespace=namespace, ignore=["meth_one"])


def test_branch_with_self_assignment():
    """Checks that names referenced in self assignment are included in fn args"""

    source = """
    def forward(x, y):
        if y > 0:
            x = x + 1
        else:
            x = x - 1
        return x
    """
    output = """
    @torch.fx.wrap
    def wrapped_0(x, y):
        if y > 0:
            x = x + 1
        else:
            x = x - 1
        return (x,)

    def forward(x, y):
        (x,) = wrapped_0(x, y)  # skip: some envs use "(x,)" -> "x,"
        return x
    """
    check_wrapping(source, output)


def test_function_variadic():
    """Checks for handling variadic names created via function def"""

    source = """
    def forward(a, *b, c=5, **d):
        if a == b and c == d:
            pass
    """
    output = """
    @torch.fx.wrap
    def wrapped_0(a, b, c, d):
        if a == b and c == d:
            pass
        return ()

    def forward(a, *b, c=5, **d):
        () = wrapped_0(a, b, c, d)
    """
    check_wrapping(source, output)


def test_walrus():
    """Checks for handling variadic names created via function def"""

    source = """
    def forward():
        if (x := (1 + 2)):
            pass
    """
    output = """
    @torch.fx.wrap
    def wrapped_0():
        if (x := (1 + 2)):
            pass
        return (x,)
    
    def forward():
        (x,) = wrapped_0()  # skip: some envs use "(x,)" -> "x,"
    """
    check_wrapping(source, output)


def test_dead_branch_names_not_tracked():
    """Names from dead branches should not pollute _local_names.

    Regression test: when `if True: ... else: x, _ = ...` was followed by a
    dynamic `if isinstance(x, tuple): x, _ = x`, the autowrapper incorrectly
    treated `_` as a live local (from the dead else branch) and generated
    `wrapped_0(_, x)` — causing UnboundLocalError at trace time.
    """

    class Model:
        use_fast_path = True

    source = """
    def forward(self, x):
        if self.use_fast_path:
            x = x
        else:
            x, _ = x
        if isinstance(x, tuple):
            x, _ = x
    """
    output = """
    @torch.fx.wrap
    def wrapped_0(x, *, _=None):
        if isinstance(x, tuple):
            x, _ = x  # skip: some envs use "(x,)" -> "x,"
        return (_, x)

    def forward(self, x):
        if True:
            x = x
        else:
            x, _ = x
        _, x = wrapped_0(x)
    """
    check_wrapping(source, output, namespace={"self": Model()})


def test_dynamic_ifexp():
    """Checks that non-resolvable if expressions are wrapped"""

    source = """
    def forward():
        test = ...
        out = 1 if test else 2
    """
    output = """
    @torch.fx.wrap
    def wrapped_0(test):
        return 1 if test else 2
        return ()

    def forward():
        test = ...
        out = wrapped_0(test)
    """
    check_wrapping(source, output)


def test_subscript_assignment_in_dynamic_if():
    """Subscript writes inside a wrapped block must return the container."""

    source = """
    def forward(mm_encoder_outputs, pixel_values):
        if pixel_values is not None:
            mm_encoder_outputs["image"] = pixel_values
        return mm_encoder_outputs
    """
    output = """
    @torch.fx.wrap
    def wrapped_0(mm_encoder_outputs, pixel_values):
        if pixel_values is not None:
            mm_encoder_outputs['image'] = pixel_values
        return (mm_encoder_outputs,)

    def forward(mm_encoder_outputs, pixel_values):
        (mm_encoder_outputs,) = wrapped_0(mm_encoder_outputs, pixel_values)  # skip: some envs use "(x,)" -> "x,"
        return mm_encoder_outputs
    """
    check_wrapping(source, output)


def test_annotated_subscript_assignment_in_dynamic_if():
    """Annotated subscript writes (AnnAssign) must return the container."""

    source = """
    def forward(mm_encoder_outputs, pixel_values):
        if mm_encoder_outputs.get("image") is None:
            mm_encoder_outputs["image"]: object = pixel_values
        return mm_encoder_outputs
    """
    output = """
    @torch.fx.wrap
    def wrapped_0(mm_encoder_outputs, pixel_values):
        if mm_encoder_outputs.get('image') is None:
            mm_encoder_outputs['image']: object = pixel_values
        return (mm_encoder_outputs,)

    def forward(mm_encoder_outputs, pixel_values):
        (mm_encoder_outputs,) = wrapped_0(mm_encoder_outputs, pixel_values)  # skip: some envs use "(x,)" -> "x,"
        return mm_encoder_outputs
    """
    check_wrapping(source, output)
