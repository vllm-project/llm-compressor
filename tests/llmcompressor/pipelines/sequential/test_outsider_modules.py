"""
Tests for how `_partition_graph` handles "outsider" modules: modules which no node of
the traced graph calls (e.g. a final norm or lm_head that is not on any sequential
target's hotpath). Such modules are owned by no subgraph, so `_partition_graph` appends
them to subgraph 0 to ensure their state is materialized during the calibration loop.

`_find_modules_outside_subgraphs` returns only modules which are both unowned and not an
ancestor of an owned module: an ancestor's forward is traced through (its state is
referenced in-place by the owning subgraph), and appending it would recurse into and
re-own the owned descendants beneath it.
"""

import torch
import torch.fx

from llmcompressor.pipelines.sequential.helpers import (
    _find_modules_outside_subgraphs,
    _partition_graph,
)


class _TwoLayerModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lin1 = torch.nn.Linear(4, 4)
        self.lin2 = torch.nn.Linear(4, 4)

    def forward(self, x):
        return self.lin2(self.lin1(x))


class _ModelWithOutsider(_TwoLayerModel):
    def __init__(self):
        super().__init__()
        # never referenced in forward, so no graph node calls it
        self.extra = torch.nn.Linear(4, 4)


class _ParentWithParam(torch.nn.Module):
    """A parent that carries its own parameter and is an ancestor of an owned child."""

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(4))
        self.child = torch.nn.Linear(4, 4)

    def forward(self, x):
        return self.child(x * self.weight)


class _RootWithParentParam(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.parent = _ParentWithParam()
        self.extra = torch.nn.Linear(4, 4)  # genuinely unowned leaf

    def forward(self, x):
        return self.parent(x)


def _partition_into_subgraphs(model):
    """Trace `model` and split it into one subgraph per linear layer."""
    graph_module = torch.fx.symbolic_trace(model)
    # nodes are [placeholder x, call_module lin1, call_module lin2, output]
    nodes = list(graph_module.graph.nodes)
    partitions = [[nodes[0], nodes[1]], [nodes[2], nodes[3]]]
    return graph_module, _partition_graph(model, graph_module, partitions)


def _run_subgraphs(model, subgraphs, inputs):
    """Execute subgraphs in order, threading intermediates through a namespace."""
    namespace = dict(inputs)
    for subgraph in subgraphs:
        inputs = {name: namespace[name] for name in subgraph.input_names}
        output = subgraph.forward(model, **inputs)
        if isinstance(output, dict):
            namespace.update(output)
        else:
            output_node = next(
                node for node in subgraph.graph.nodes if node.op == "output"
            )
            namespace[output_node.args[0].name] = output
    return namespace


def test_find_modules_outside_subgraphs_excludes_owned_modules():
    # regression: `owned_modules` is a set of modules, so membership must be tested
    # against the module objects, not their names. Otherwise every module is wrongly
    # reported as an outsider
    model = _TwoLayerModel()
    _, subgraphs = _partition_into_subgraphs(model)

    outside = _find_modules_outside_subgraphs(model, subgraphs)

    assert model.lin1 not in outside.values()
    assert model.lin2 not in outside.values()
    # the root is an ancestor of the owned layers, so it is excluded too
    assert model not in outside.values()


def test_ancestors_and_root_are_not_injected():
    # when every leaf is already owned, subgraph 0 gains no extra ownership: the root
    # and any container ancestors are excluded from the unowned set
    model = _TwoLayerModel()
    _, subgraphs = _partition_into_subgraphs(model)

    owned_by_first = set(subgraphs[0].submodule_dict(model).values())

    assert owned_by_first == {model.lin1}


def test_ancestor_with_parameters_is_not_injected():
    # a parent that carries its own parameter but is an ancestor of an owned child must
    # NOT be appended (appending it would recurse into and re-own the child). This is
    # why ancestor exclusion is used instead of a "has no parameters" proxy
    model = _RootWithParentParam()
    graph_module = torch.fx.symbolic_trace(model)
    nodes = list(graph_module.graph.nodes)
    # [placeholder, get_attr parent.weight, mul, call_module parent.child, output]
    child_index = next(i for i, node in enumerate(nodes) if node.op == "call_module")
    partitions = [nodes[: child_index + 1], nodes[child_index + 1 :]]
    subgraphs = _partition_graph(model, graph_module, partitions)

    owned = set().union(
        *(subgraph.submodule_dict(model).values() for subgraph in subgraphs)
    )

    assert model.parent not in owned  # ancestor with a parameter -> excluded
    assert model not in owned  # root -> excluded
    assert model.parent.child in owned  # owned target
    assert model.extra in owned  # genuinely unowned leaf -> appended


def test_outsider_module_is_owned_by_first_subgraph():
    model = _ModelWithOutsider()
    _, subgraphs = _partition_into_subgraphs(model)

    owned_by_first = subgraphs[0].submodule_dict(model)

    assert "extra" in owned_by_first
    assert owned_by_first["extra"] is model.extra


def test_outsider_injection_keeps_subgraphs_disjoint():
    # appending the outsider must not recurse into or claim modules owned by other
    # subgraphs, and must never append the whole-model root
    model = _ModelWithOutsider()
    _, subgraphs = _partition_into_subgraphs(model)

    owned = [set(subgraph.submodule_dict(model).values()) for subgraph in subgraphs]

    assert model.lin2 not in owned[0]
    assert model not in owned[0]
    for i in range(len(owned)):
        for j in range(i + 1, len(owned)):
            assert not (owned[i] & owned[j]), "subgraphs must own disjoint modules"


def test_outsider_injection_preserves_forward():
    # the appended node is placed after the output node, so it confers ownership
    # without executing; running the subgraphs must still reproduce the model output
    torch.manual_seed(0)
    model = _ModelWithOutsider()
    _, subgraphs = _partition_into_subgraphs(model)

    x = torch.randn(2, 4)
    namespace = _run_subgraphs(model, subgraphs, {"x": x})

    output_node = next(
        node for node in subgraphs[-1].graph.nodes if node.op == "output"
    )
    result = namespace[output_node.args[0].name]
    assert torch.allclose(result, model(x))
