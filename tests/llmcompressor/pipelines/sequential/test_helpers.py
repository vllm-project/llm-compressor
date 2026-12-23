import copy
import math
import sys
from types import SimpleNamespace

import pytest
import torch
import torch.fx
from compressed_tensors.offload.utils import module_size
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, WhisperForConditionalGeneration
from transformers.modeling_outputs import MoeModelOutputWithPast

import llmcompressor.pipelines.sequential.memory as memory
from llmcompressor.args.dataset_arguments import DatasetArguments
from llmcompressor.pipelines.sequential.ast_helpers import autowrap_forward
from llmcompressor.pipelines.sequential.helpers import (
    INVOKED_SUBMODULES_META_KEY,
    Subgraph,
    _find_modules_outside_subgraphs,
    _get_node_roots,
    _partition_graph,
    _partition_subgraphs,
    _resolve_sequential_targets,
    _topological_partition,
    _trace_consumed_names,
    _trace_graph,
    find_target_nodes,
    get_sequential_ancestors,
    handle_sequential_oom,
    trace_subgraphs,
)
from llmcompressor.utils.dev import skip_weights_download, skip_weights_initialize

# memory estimates read `model.config`, which pre-trained models carry; mirror it
# for plain test modules built directly by tests
_DUMMY_CONFIG = SimpleNamespace(dtype=torch.float32, hidden_size=10)


def _attach_config(model):
    model.config = _DUMMY_CONFIG


def run_subgraphs(model, subgraphs, inputs):
    namespace = dict(inputs)
    for subgraph in subgraphs:
        subgraph_inputs = {name: namespace[name] for name in subgraph.input_names}
        output = subgraph.forward(model, **subgraph_inputs)
        if isinstance(output, dict):
            namespace.update(output)
        else:
            output_node = next(
                node for node in subgraph.graph.nodes if node.op == "output"
            )
            namespace[output_node.args[0].name] = output
    return namespace


class DummyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.seq = torch.nn.Sequential(torch.nn.Linear(10, 20), torch.nn.ReLU())
        self.fc = torch.nn.Linear(20, 5)

    def forward(self, x):
        x = self.seq(x)
        return self.fc(x)


class DummyModelMultipleSequentialLayers(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layer1 = torch.nn.Linear(10, 10)
        self.layer2 = torch.nn.Linear(10, 10)
        self.layer3 = torch.nn.Linear(10, 10)
        self.layer4 = torch.nn.Linear(10, 10)
        self.layer5 = torch.nn.Linear(10, 10)
        self.layer6 = torch.nn.Linear(10, 10)

    def forward(self, x):
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.layer5(x)
        return self.layer6(x)


def test_autowrap_forward_uses_unwrapped_function_globals(monkeypatch):
    def forward(self, x):
        return torch.relu(x)

    MainModule = type(
        "MainModule", (torch.nn.Module,), {"__module__": "__main__", "forward": forward}
    )
    model = MainModule()
    monkeypatch.delitem(sys.modules["__main__"].__dict__, "torch", raising=False)

    with autowrap_forward(model, ignore=[]):
        output = model(torch.ones(2))

    assert torch.equal(output, torch.ones(2))


@pytest.mark.parametrize("output_router_logits", [False, True])
def test_traced_wrappers_preserve_model_output_attributes(output_router_logits):
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = {}
            self.device = torch.device("cpu")
            self.linear = torch.nn.Linear(10, 10)
            self.output_router_logits = output_router_logits

        def forward(self, x):
            outputs = MoeModelOutputWithPast(
                last_hidden_state=self.linear(x),
                router_logits=(x,) if self.output_router_logits else None,
            )
            hidden_states = outputs.last_hidden_state
            if outputs.router_logits is not None:
                hidden_states = hidden_states + outputs.router_logits[0]
            return hidden_states

    model = Model().eval()
    inputs = {"x": torch.randn(2, 10)}
    expected = model(**inputs)
    graph = _trace_graph(
        model, inputs, _resolve_sequential_targets(model, ["Linear"]), ignore=[]
    )

    torch.testing.assert_close(graph(**inputs), expected)


def test_trace_graph_keeps_variadic_kwargs():
    # inputs such as `cu_seq_lens_q` are only accepted through `**kwargs`
    class Layer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(10, 10)

        def forward(self, x, offset=None, **kwargs):
            x = self.linear(x)
            return x if offset is None else x + offset

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = {}
            self.device = torch.device("cpu")
            self.layer = Layer()

        def forward(self, x, scale=2.0, **kwargs):
            return self.layer(x * scale, **kwargs)

    model = Model().eval()
    inputs = {"x": torch.randn(2, 10), "offset": torch.randn(2, 10)}
    expected = model(**inputs)
    graph = _trace_graph(
        model, inputs, _resolve_sequential_targets(model, ["Layer"]), ignore=[]
    )

    placeholders = {n.name for n in graph.graph.nodes if n.op == "placeholder"}
    assert "offset" in placeholders
    torch.testing.assert_close(graph(**inputs), expected)


class DummyModelWithBranch(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layer1 = torch.nn.Linear(10, 10)
        self.layer2 = torch.nn.Linear(10, 10)
        self.layer3 = torch.nn.Linear(10, 10)
        self.merge = torch.nn.Linear(20, 10)

    def forward(self, x):
        left = self.layer1(x)
        right = self.layer2(x)
        merged = torch.cat([left, right], dim=-1)
        merged = self.merge(merged)
        return self.layer3(merged)


class DummyModelWithParameters(torch.nn.Module):
    """Reads parameters directly in forward, which produces `get_attr` nodes"""

    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList(torch.nn.Linear(10, 10) for _ in range(6))
        self.scales = torch.nn.ParameterList(
            torch.nn.Parameter(torch.ones(10)) for _ in range(6)
        )

    def forward(self, x):
        for layer, scale in zip(self.layers, self.scales):
            x = layer(x * scale)
        return x


def _multiple_layer_targets(model: DummyModelMultipleSequentialLayers):
    return {
        model.layer1,
        model.layer2,
        model.layer3,
        model.layer4,
        model.layer5,
        model.layer6,
    }


def _assert_partition_coverage(graph_module, partitions, targets):
    all_partition_nodes = [node for partition in partitions for node in partition]
    graph_nodes = list(graph_module.graph.nodes)

    assert len(all_partition_nodes) == len(graph_nodes)
    assert len(all_partition_nodes) == len(set(all_partition_nodes))

    target_nodes = find_target_nodes(graph_module, targets)
    assert len(target_nodes) == len(targets)
    for target_node in target_nodes:
        assert sum(1 for partition in partitions if target_node in partition) == 1


def _assert_get_attr_precedes_consumers(partitions):
    for partition in partitions:
        node_index = {node: index for index, node in enumerate(partition)}
        for node in partition:
            if node.op != "get_attr":
                continue
            for user in node.users:
                if user in node_index:
                    assert node_index[node] < node_index[user]


def _partition_without_memory(
    model, graph_module, targets, targets_per_subgraph=1
) -> list[list[torch.fx.Node]]:
    """Partition with an unlimited memory budget, ignoring memory estimates"""
    _attach_config(model)
    return _topological_partition(
        model,
        graph_module,
        find_target_nodes(graph_module, targets),
        targets_per_subgraph,
        token_budget=0,
        max_memory=sys.maxsize,
        modifiers=[],
    )


def test_topological_partition_coverage():
    with skip_weights_initialize():
        model = DummyModelMultipleSequentialLayers()

    targets = _multiple_layer_targets(model)
    graph_module = torch.fx.symbolic_trace(model)
    partitions = _partition_without_memory(model, graph_module, targets)

    _assert_partition_coverage(graph_module, partitions, targets)
    _assert_get_attr_precedes_consumers(partitions)


def test_partition_graph_forward_equivalence():
    model = DummyModelMultipleSequentialLayers()

    targets = _multiple_layer_targets(model)
    graph_module = torch.fx.symbolic_trace(model)
    partitions = _partition_without_memory(model, graph_module, targets)
    subgraphs = _partition_graph(model, partitions)

    sample_input = torch.randn(2, 10)
    expected = model(sample_input)
    namespace = run_subgraphs(model, subgraphs, {"x": sample_input})
    assert torch.allclose(namespace["layer6"], expected)


def test_partition_graph_branch_forward_equivalence():
    model = DummyModelWithBranch()

    targets = {model.layer1, model.layer2, model.layer3}
    graph_module = torch.fx.symbolic_trace(model)
    partitions = _partition_without_memory(model, graph_module, targets)
    subgraphs = _partition_graph(model, partitions)

    sample_input = torch.randn(2, 10)
    expected = model(sample_input)
    namespace = run_subgraphs(model, subgraphs, {"x": sample_input})
    assert torch.allclose(namespace["layer3"], expected)


def test_trace_consumed_names_last_use():
    with skip_weights_initialize():
        model = DummyModelMultipleSequentialLayers()

    targets = _multiple_layer_targets(model)
    graph_module = torch.fx.symbolic_trace(model)
    partitions = _partition_without_memory(model, graph_module, targets)
    subgraphs = _partition_graph(model, partitions)

    all_input_names = set().union(*(subgraph.input_names for subgraph in subgraphs))
    for input_name in all_input_names:
        consumers = [
            subgraph for subgraph in subgraphs if input_name in subgraph.consumed_names
        ]
        assert len(consumers) == 1

        last_subgraph = next(
            subgraph
            for subgraph in reversed(subgraphs)
            if input_name in subgraph.input_names
        )
        assert input_name in last_subgraph.consumed_names


def test_submodules_order_is_stable():
    with skip_weights_initialize():
        model = DummyModelMultipleSequentialLayers()

    targets = _multiple_layer_targets(model)
    graph_module = torch.fx.symbolic_trace(model)
    partitions = _partition_without_memory(model, graph_module, targets)
    subgraphs = _partition_graph(model, partitions)

    for subgraph in subgraphs:
        first = subgraph.submodules(model)
        second = subgraph.submodules(model)
        assert first == second


def test_get_sequential_ancestors():
    with skip_weights_initialize():
        model = DummyModel()

    assert get_sequential_ancestors(model, set()) == set()
    assert get_sequential_ancestors(model, {model}) == set()
    assert get_sequential_ancestors(model, {model.fc}) == {model}
    assert get_sequential_ancestors(model, {model.seq[0]}) == {model, model.seq}
    assert get_sequential_ancestors(model, {model.seq[1]}) == {model, model.seq}


def test_topological_partition_default():
    with skip_weights_initialize():
        model = DummyModelMultipleSequentialLayers()

    targets = _multiple_layer_targets(model)
    gm = torch.fx.symbolic_trace(model)

    assert len(_partition_without_memory(model, gm, targets)) == 7


def test_topological_partition_multiple_targets():
    with skip_weights_initialize():
        model = DummyModelMultipleSequentialLayers()

    gm = torch.fx.symbolic_trace(model)
    targets = _multiple_layer_targets(model)

    assert len(_partition_without_memory(model, gm, targets, 2)) == 4


class _ConstantMemoryModifier:
    """Holds the same number of bytes for every module it estimates"""

    def __init__(self, held: int = 0, scratch: int = 0):
        self.held = held
        self.scratch = scratch

    def estimate_sequential_memory(self, module, num_tokens):
        return self.held, self.scratch


@pytest.mark.parametrize("targets_per_subgraph", [1, 2, 3, 4, 6])
def test_topological_partition_memory_matches_targets_per_subgraph(
    targets_per_subgraph,
):
    with skip_weights_initialize():
        model = DummyModelWithParameters()

    targets = set(model.layers)
    graph_module = torch.fx.symbolic_trace(model)
    _attach_config(model)
    assert len(graph_module.graph.find_nodes(op="get_attr")) > 0
    target_nodes = find_target_nodes(graph_module, targets)

    # when only targets hold memory and each holds the same bytes, room for N
    # targets partitions exactly like the integer setting
    target_cost = module_size(model.layers[0]) + 1
    assert _topological_partition(
        model,
        graph_module,
        target_nodes,
        targets_per_subgraph="auto",
        token_budget=0,
        max_memory=targets_per_subgraph * target_cost,
        modifiers=[_ConstantMemoryModifier(held=1)],
    ) == _partition_without_memory(model, graph_module, targets, targets_per_subgraph)


def test_topological_partition_memory_cuts_before_costly_non_targets():
    model = DummyModelWithBranch()

    targets = {model.layer1, model.layer2, model.layer3}
    graph_module = torch.fx.symbolic_trace(model)
    _attach_config(model)

    # every module holds its size plus a constant, so the cut lands before the
    # wider `merge`, which then shares its partition with the next target
    layer = module_size(model.layer1) + 1
    merge = module_size(model.merge) + 1
    partitions = _topological_partition(
        model,
        graph_module,
        find_target_nodes(graph_module, targets),
        targets_per_subgraph="auto",
        token_budget=0,
        max_memory=merge + layer,
        modifiers=[_ConstantMemoryModifier(held=1)],
    )
    assert [[node.name for node in partition] for partition in partitions] == [
        ["x"],
        ["layer1", "layer2", "cat"],
        ["merge", "layer3", "output"],
    ]

    subgraphs = _partition_graph(model, partitions)
    sample_input = torch.randn(2, 10)
    namespace = run_subgraphs(model, subgraphs, {"x": sample_input})
    assert torch.allclose(namespace["layer3"], model(sample_input))


def test_partition_subgraphs_auto_groups_whole_targets(monkeypatch):
    with skip_weights_download():
        model = AutoModelForCausalLM.from_pretrained(
            "Qwen/Qwen3-0.6B", device_map="meta"
        )

    targets = _resolve_sequential_targets(model, ["Qwen3DecoderLayer"])
    graph = _trace_graph(
        model, model.dummy_inputs, targets, DatasetArguments().tracing_ignore
    )
    num_layers = len(model.model.layers)
    target_nodes = find_target_nodes(graph, targets)

    # a plan in which only targets hold memory, with room for seven decoder
    # layers per subgraph
    monkeypatch.setattr(
        memory,
        "_estimate_node_held_memory",
        lambda model, node, modifiers, num_tokens, required=False: int(
            node in target_nodes
        ),
    )

    def partition(targets_per_subgraph):
        subgraphs, _ = _partition_subgraphs(
            model,
            graph,
            targets,
            targets_per_subgraph,
            token_budget=0,
            modifiers=[],
            max_memory=7,
        )
        return subgraphs

    single = partition(1)
    grouped = partition("auto")

    # a group's modules are the union of its targets' modules, so per-target costs
    # add up to the cost of a group
    assert len(single) == num_layers + 1
    assert len(grouped) == num_layers // 7 + 1
    for index, subgraph in enumerate(grouped[1:]):
        expected = set().union(
            *(s.submodule_dict(model) for s in single[1 + 7 * index : 8 + 7 * index])
        )
        assert set(subgraph.submodule_dict(model)) == expected


@pytest.mark.parametrize("targets_per_subgraph", [1, 2, 3, 4, 5])
def test_trace_subgraphs(targets_per_subgraph):
    target = "Qwen3DecoderLayer"

    with skip_weights_download():
        model = AutoModelForCausalLM.from_pretrained(
            "Qwen/Qwen3-0.6B", device_map="meta"
        )

    subgraphs, _ = trace_subgraphs(
        model,
        DataLoader([model.dummy_inputs], batch_size=None),
        [target],
        ignore=DatasetArguments().tracing_ignore,
        targets_per_subgraph=targets_per_subgraph,
        batch_size=1,
        modifiers=[],
        gpu_memory_utilization=1,
    )

    # +1 refers to preamble before first target
    min_num_subgraphs = len(model.model.layers) // targets_per_subgraph + 1
    max_num_subgraphs = math.ceil(len(model.model.layers) / targets_per_subgraph) + 1
    assert min_num_subgraphs <= len(subgraphs) <= max_num_subgraphs
    for subgraph in subgraphs[1:-1]:  # only check middle, ends can can be non-divisible
        subgraph_modules = subgraph.submodules(model)
        num_targets_present = len(
            [
                module
                for module in subgraph_modules
                if module.__class__.__name__ == target
            ]
        )
        assert num_targets_present == targets_per_subgraph


def test_trace_subgraphs_rejects_both_auto():
    model = DummyModel()

    with pytest.raises(ValueError, match="fix at least one"):
        trace_subgraphs(
            model,
            DataLoader([{"x": torch.randn(2, 10)}], batch_size=None),
            ["Linear"],
            ignore=[],
            targets_per_subgraph="auto",
            batch_size="auto",
            modifiers=[],
            gpu_memory_utilization=1,
        )


@pytest.mark.parametrize(
    "input_names,expected_consumed_names",
    [
        ([], []),
        ([{"input"}], [{"input"}]),
        (
            [
                {"tokens", "mask"},
                {"hidden_0", "mask"},
                {"hidden_1", "mask"},
            ],
            [{"tokens"}, {"hidden_0"}, {"hidden_1", "mask"}],
        ),
        (
            [
                {"input", "skip"},
                {"hidden_0"},
                {"hidden_1", "skip"},
            ],
            [{"input"}, {"hidden_0"}, {"hidden_1", "skip"}],
        ),
    ],
)
def test_trace_consumed_names(input_names, expected_consumed_names):
    subgraphs = [
        Subgraph(
            graph=torch.fx.Graph(),
            input_names=names,
            consumed_names=set(),
        )
        for names in input_names
    ]
    original_input_names = [subgraph.input_names.copy() for subgraph in subgraphs]

    _trace_consumed_names(subgraphs)

    assert [
        subgraph.consumed_names for subgraph in subgraphs
    ] == expected_consumed_names
    assert [subgraph.input_names for subgraph in subgraphs] == original_input_names


def test_handle_sequential_oom_mentions_calibration_levers():
    @handle_sequential_oom
    def pipeline():
        raise torch.OutOfMemoryError("CUDA out of memory")

    with pytest.raises(torch.OutOfMemoryError) as excinfo:
        pipeline()

    message = str(excinfo.value)
    assert "Sequential pipeline ran out of memory" in message
    assert "`max_seq_length`" in message
    assert "`num_calibration_samples`" in message


@pytest.mark.parametrize("targets_per_subgraph,suggests_auto", [(1, False), (4, True)])
def test_handle_sequential_oom_suggests_auto_only_with_several_targets(
    targets_per_subgraph, suggests_auto
):
    @handle_sequential_oom
    def pipeline(model, dataloader, dataset_args):
        raise torch.OutOfMemoryError("CUDA out of memory")

    dataset_args = DatasetArguments(
        sequential_targets_per_subgraph=targets_per_subgraph
    )
    with pytest.raises(torch.OutOfMemoryError) as excinfo:
        pipeline(None, None, dataset_args)

    # "auto" never puts fewer than one target in a subgraph, so it cannot help at 1
    message = str(excinfo.value)
    assert ("sequential_targets_per_subgraph='auto' chooses" in message) == (
        suggests_auto
    )


def test_handle_sequential_oom_with_auto_suggests_more_headroom():
    @handle_sequential_oom
    def pipeline(model, dataloader, dataset_args):
        raise torch.OutOfMemoryError("CUDA out of memory")

    dataset_args = DatasetArguments(sequential_targets_per_subgraph="auto")
    with pytest.raises(torch.OutOfMemoryError) as excinfo:
        pipeline(None, None, dataset_args)

    # a run which already uses "auto" is told how to leave more headroom instead
    message = str(excinfo.value)
    assert "`gpu_memory_utilization`" in message
    assert "'auto' chooses" not in message


# --- modules invoked inside wrapped functions (#3261) ---


def _subgraph_with_invoked_meta(model, invoked_names):
    """Build a one-node subgraph whose `call_function` node records `invoked_names`."""
    graph = torch.fx.Graph(model)
    x = graph.placeholder("x")
    wrapped = graph.call_function(lambda t: t, (x,))
    wrapped.meta[INVOKED_SUBMODULES_META_KEY] = list(invoked_names)
    graph.output(wrapped)
    return Subgraph(graph=graph, input_names={"x"}, consumed_names=set())


def _trace_meta_model(model, sample_input, sequential_targets, **kwargs):
    """Trace `model` on meta tensors with the default tracing ignore list."""
    kwargs.setdefault("targets_per_subgraph", 1)
    return trace_subgraphs(
        model,
        DataLoader([sample_input], batch_size=None),
        sequential_targets,
        ignore=DatasetArguments().tracing_ignore,
        batch_size=1,
        modifiers=[],
        gpu_memory_utilization=1,
        **kwargs,
    )


@pytest.fixture(scope="module")
def llama_meta_model():
    """Llama on the meta device, shared by the wrap-hidden ownership tests."""
    with skip_weights_download():
        model = AutoModelForCausalLM.from_pretrained(
            "inference-optimization/Llama-3.2-0.5B-Instruct", device_map="meta"
        )
    sample_input = {
        "input_ids": torch.zeros(1, 8, dtype=torch.long, device="meta"),
        "attention_mask": torch.ones(1, 8, dtype=torch.long, device="meta"),
    }
    return model, sample_input


def test_submodules_includes_modules_invoked_inside_wrapped_nodes():
    with skip_weights_initialize():
        model = DummyModel()

    model.alias = model.seq
    subgraph = _subgraph_with_invoked_meta(model, ["seq", "alias"])

    assert subgraph.submodules(model) == [model.seq, model.seq[0], model.seq[1]]
    assert subgraph.submodules(model, recurse=False) == [model.seq]
    assert model.fc not in subgraph.submodules(model)
    assert list(subgraph.submodule_dict(model)) == ["seq", "seq.0", "seq.1"]

    # Restoration can replace a module after tracing; discovery must see it.
    replacement = torch.nn.Identity()
    model.seq[0] = replacement
    assert subgraph.submodule_dict(model)["seq.0"] is replacement


def test_subgraph_module_names_fail_loud_on_unknown_name():
    with skip_weights_initialize():
        model = DummyModel()

    subgraph = _subgraph_with_invoked_meta(model, ["does.not.exist"])

    with pytest.raises(AttributeError):
        subgraph.submodules(model)


@pytest.mark.parametrize("targets_per_subgraph", [1, 2])
def test_trace_subgraphs_wrap_hidden_ownership(llama_meta_model, targets_per_subgraph):
    # `embed_tokens` runs inside the autowrapped `LlamaModel.forward`, so it is never a
    # `call_module` node and must be attributed to the preamble subgraph instead
    model, sample_input = llama_meta_model
    embed_tokens = model.model.embed_tokens
    root_children = list(model._modules)

    subgraphs, _ = _trace_meta_model(
        model,
        sample_input,
        ["LlamaDecoderLayer"],
        targets_per_subgraph=targets_per_subgraph,
    )

    owners = [
        index
        for index, subgraph in enumerate(subgraphs)
        if embed_tokens in subgraph.submodules(model)
    ]
    assert owners == [0]
    assert "model.embed_tokens" not in _find_modules_outside_subgraphs(model, subgraphs)
    # recording must not insert modules constructed in `forward` into the model
    assert list(model._modules) == root_children


def test_call_module_nodes_carry_no_invoked_meta(llama_meta_model):
    # `call_module` nodes already own their descendants through `recurse`, so the
    # tracer must only annotate nodes whose module calls are otherwise invisible.
    # `get_attr` nodes may also carry the key for the module owning the parameter
    # they read, which is redundant with `_get_node_roots` but harmless
    model, sample_input = llama_meta_model
    subgraphs, _ = _trace_meta_model(model, sample_input, ["LlamaDecoderLayer"])

    annotated = [
        node
        for subgraph in subgraphs
        for node in subgraph.graph.nodes
        if INVOKED_SUBMODULES_META_KEY in node.meta
    ]
    assert annotated, "expected at least one wrap-hidden module to be recorded"
    assert all(node.op != "call_module" for node in annotated)
    assert ["model.embed_tokens"] in [
        node.meta[INVOKED_SUBMODULES_META_KEY] for node in annotated
    ]


def test_whisper_encoder_covered():
    # The entire Whisper encoder runs inside a wrapped function. Every module which
    # is not an ancestor of a sequential target must still belong to some subgraph:
    # wrap-hidden modules are recorded by the tracer, and anything else is appended
    # to subgraph 0 so that its state is materialized
    with skip_weights_download(WhisperForConditionalGeneration):
        model = WhisperForConditionalGeneration.from_pretrained(
            "openai/whisper-tiny", device_map="meta"
        )
    sample_input = {
        "input_features": torch.zeros(1, 80, 3000, device="meta", dtype=model.dtype),
        "decoder_input_ids": torch.zeros(1, 4, dtype=torch.long, device="meta"),
    }
    sequential_targets = ["WhisperDecoderLayer"]

    subgraphs, _ = _trace_meta_model(model, sample_input, sequential_targets)

    targets = _resolve_sequential_targets(model, sequential_targets)
    ancestors = get_sequential_ancestors(model, targets)
    owned = {
        module
        for subgraph in subgraphs
        for module in subgraph.submodule_dict(model).values()
    }
    assert not [
        name
        for name, module in model.named_modules()
        if module not in ancestors and module not in owned
    ]

    encoder_names = {
        f"model.encoder.{name}"
        for name, _ in model.model.encoder.named_modules()
        if name
    }
    owned_names = set().union(*(set(s.submodule_dict(model)) for s in subgraphs))
    assert encoder_names <= owned_names
    assert encoder_names <= set(subgraphs[0].submodule_dict(model))


@pytest.mark.parametrize("targets_per_subgraph", [1, "auto"])
def test_whole_model_target_is_one_untraced_subgraph(targets_per_subgraph):
    """The root as the only target, as in the basic pipeline, runs untraced"""
    model = torch.nn.Sequential(
        torch.nn.Linear(4, 4), torch.nn.ReLU(), torch.nn.Linear(4, 2)
    )
    # trace on the meta device, execute against the real weights
    meta_model = copy.deepcopy(model).to_empty(device="meta")
    sample_input = {"input": torch.ones(1, 4)}

    subgraphs, _ = trace_subgraphs(
        meta_model,
        DataLoader([sample_input], batch_size=None),
        [""],
        ignore=[],
        targets_per_subgraph=targets_per_subgraph,
        batch_size=1,
        modifiers=[],
        gpu_memory_utilization=1,
    )
    assert len(subgraphs) == 1
    assert subgraphs[0].input_names == {"input"}
    assert {"0", "1", "2"} <= set(subgraphs[0].submodule_dict(model))
    assert torch.equal(
        subgraphs[0].forward(model, **sample_input), model(**sample_input)
    )


def test_invoked_modules_and_parameters():
    """
    Parameters which are read inside wrapped functions are recorded in
    INVOKED_SUBMODULES_META_KEY, since they never produce `get_attr` nodes
    """

    class ModelWithInvokedModulesParameters(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = {}
            self.device = torch.device("cpu")
            self.linear = torch.nn.Linear(10, 10)

        def forward(self, x):
            # the condition is not statically evaluable, so the autowrapper hides
            # the parameter read inside a wrapped leaf function, which executes on
            # meta tensors while its `call_function` node is created
            if x.shape[-1] > 0:
                x = x @ self.linear.weight.T
            return x

    model = ModelWithInvokedModulesParameters().eval()
    graph = _trace_graph(
        model,
        {"x": torch.randn(2, 10)},
        _resolve_sequential_targets(model, ["Linear"]),
        ignore=[],
    )

    # the parameter read is invisible to the tracer, so it produces no `get_attr`
    # node and must instead be recorded on the wrapped call which reads it
    assert not [node for node in graph.graph.nodes if node.op == "get_attr"]
    wrapped_node = next(
        node
        for node in graph.graph.nodes
        if node.op == "call_function" and node.target.__name__.startswith("wrapped_")
    )
    assert wrapped_node.meta[INVOKED_SUBMODULES_META_KEY] == ["linear"]


def test_invoked_modules_and_directly_read_parameters():
    """
    A parameter which is read directly in a traced forward produces a `get_attr`
    node, which records the module owning the parameter it reads. This matches the
    ownership which `_get_node_roots` already infers from the node target
    """

    class ModelWithReadParameters(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = {}
            self.device = torch.device("cpu")
            self.linear = torch.nn.Linear(10, 10)

        def forward(self, x):
            return x @ self.linear.weight.T

    model = ModelWithReadParameters().eval()
    graph = _trace_graph(
        model,
        {"x": torch.randn(2, 10)},
        _resolve_sequential_targets(model, ["Linear"]),
        ignore=[],
    )
    getattr_node = next(node for node in graph.graph.nodes if node.op == "get_attr")
    assert getattr_node.target == "linear.weight"
    assert getattr_node.meta[INVOKED_SUBMODULES_META_KEY] == ["linear"]
    assert _get_node_roots(model, getattr_node) == {"linear": model.linear}


def test_root_level_parameters_record_no_module():
    """
    Root-level parameters are not recorded in INVOKED_SUBMODULES_META_KEY: naming
    their module would record `""`, which claims the whole model (see
    `_create_whole_model_graph`) and would count every module's weights against
    the node which reads the parameter
    """

    class ModelWithRootParameter(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = {}
            self.device = torch.device("cpu")
            self.scale = torch.nn.Parameter(torch.ones(10))
            self.layer = torch.nn.Linear(10, 10)

        def forward(self, x):
            return self.layer(x * self.scale)

    model = ModelWithRootParameter().eval()
    graph = _trace_graph(
        model,
        {"x": torch.randn(2, 10)},
        _resolve_sequential_targets(model, ["Linear"]),
        ignore=[],
    )
    scale_node = next(node for node in graph.graph.nodes if node.op == "get_attr")
    assert scale_node.target == "scale"
    assert INVOKED_SUBMODULES_META_KEY not in scale_node.meta
    assert _get_node_roots(model, scale_node) == {}
