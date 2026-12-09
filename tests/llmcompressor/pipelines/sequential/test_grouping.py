from types import SimpleNamespace
from unittest.mock import ANY, MagicMock, patch

import pytest
import torch
import torch.fx
from compressed_tensors.offload import offload_module
from datasets import Dataset
from loguru import logger
from tokenizers import Tokenizer, models
from torch.utils.data import DataLoader, IterableDataset, RandomSampler
from transformers import (
    AutoModelForCausalLM,
    LlamaConfig,
    PreTrainedModel,
    PreTrainedTokenizerFast,
)

from llmcompressor import oneshot
from llmcompressor.args.dataset_arguments import DatasetArguments
from llmcompressor.core import active_session
from llmcompressor.modifiers import Modifier
from llmcompressor.modifiers.gptq import GPTQModifier
from llmcompressor.modifiers.quantization import QuantizationModifier
from llmcompressor.modifiers.transform.awq import AWQModifier
from llmcompressor.modifiers.transform.smoothquant import SmoothQuantModifier
from llmcompressor.pipelines.sequential import grouping, helpers
from llmcompressor.pipelines.sequential.grouping import (
    ACTIVATION_BYTES,
    MemoryEstimateUnavailable,
    estimate_activation_memory,
    get_activation_width,
    get_input_shapes,
    get_memory_budget,
    get_module_costs,
    get_onload_bytes,
    plan_batch_tokens,
    plan_subgraph_memory,
)
from llmcompressor.pipelines.sequential.helpers import (
    INVOKED_SUBMODULES_META_KEY,
    find_target_nodes,
    get_node_modules,
    plan_subgraphs,
    topological_partition,
)
from llmcompressor.pipelines.sequential.pipeline import SequentialPipeline
from llmcompressor.pipelines.sequential.restructure import RestructureHandler
from llmcompressor.utils.dev import get_main_device
from tests.testing_utils import requires_gpu

_PIPELINE = "llmcompressor.pipelines.sequential.pipeline"


class FourLayers(torch.nn.Module):
    """Four target layers, then a head after the last target (like an lm_head)"""

    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList(torch.nn.Linear(4, 4) for _ in range(4))
        self.head = torch.nn.Linear(4, 4)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return self.head(x)


def _group_sizes(module_memory: dict[str, int], max_memory: int) -> list[int]:
    """
    Partition FourLayers by memory, where each node costs the memory of the modules
    it calls, and count the targets in each partition after the first
    """
    model = FourLayers()
    targets = set(model.layers)
    graph_module = torch.fx.symbolic_trace(model)
    node_memory = {
        node: sum(module_memory.get(name, 0) for name in get_node_modules(model, node))
        for node in graph_module.graph.nodes
    }
    partitions = topological_partition(
        graph_module, targets, "auto", node_memory, max_memory
    )
    target_nodes = find_target_nodes(graph_module, targets)
    return [len(target_nodes.intersection(p)) for p in partitions][1:]


LAYERS = {f"layers.{index}": 10 for index in range(4)}


def test_partition_by_memory_fits_all():
    assert _group_sizes(LAYERS | {"head": 10}, max_memory=100) == [4]


def test_partition_by_memory_splits_at_budget():
    # three layers fit in 30; the last layer starts a new partition with the head
    assert _group_sizes(LAYERS | {"head": 10}, max_memory=30) == [3, 1]


def test_partition_by_memory_cuts_before_costly_nodes_after_targets():
    # the head does not fit with the last two layers, so it gets its own partition
    assert _group_sizes(LAYERS | {"head": 10}, max_memory=25) == [2, 2, 0]


def test_partition_by_memory_oversized_target_gets_its_own_partition():
    assert _group_sizes(LAYERS | {"layers.1": 100}, max_memory=50) == [1, 1, 2]


def test_partition_by_memory_keeps_free_nodes_with_the_node_before_them():
    # the head onloads nothing, so it stays with the oversized last layer rather
    # than starting a partition of its own
    assert _group_sizes(LAYERS | {"layers.3": 100}, max_memory=50) == [3, 1]


def test_partition_by_memory_requires_node_memory():
    model = FourLayers()
    with pytest.raises(ValueError, match="node_memory"):
        topological_partition(torch.fx.symbolic_trace(model), set(model.layers), "auto")


class NormsBetweenLayers(torch.nn.Module):
    """A norm which onloads weights before every target layer"""

    def __init__(self):
        super().__init__()
        self.norms = torch.nn.ModuleList(torch.nn.LayerNorm(4) for _ in range(4))
        self.layers = torch.nn.ModuleList(torch.nn.Linear(4, 4) for _ in range(4))

    def forward(self, x):
        for norm, layer in zip(self.norms, self.layers):
            x = layer(norm(x))
        return x


def test_partition_by_memory_never_splits_more_than_one_target_each():
    model = NormsBetweenLayers()
    targets = set(model.layers)
    graph_module = torch.fx.symbolic_trace(model)
    target_nodes = find_target_nodes(graph_module, targets)
    node_memory = {
        node: 10 if node in target_nodes else 1
        for node in graph_module.graph.find_nodes(op="call_module")
    }

    # each target fills the budget, so every norm would otherwise get its own
    # partition. Instead, each norm joins the partition of the target after it
    partitions = topological_partition(
        graph_module, targets, "auto", node_memory, max_memory=10
    )
    assert len(partitions) == len(topological_partition(graph_module, targets, 1))
    assert all(len(target_nodes.intersection(p)) == 1 for p in partitions[1:])


class NormAfterFirstLayer(torch.nn.Module):
    """A costly non-target node between the first two target layers"""

    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList(torch.nn.Linear(4, 4) for _ in range(3))
        self.norm = torch.nn.Linear(4, 4)

    def forward(self, x):
        x = self.norm(self.layers[0](x))
        return self.layers[2](self.layers[1](x))


def test_log_partitions_warns_about_subgraphs_over_budget():
    model = NormAfterFirstLayer()
    targets = set(model.layers)
    graph_module = torch.fx.symbolic_trace(model)
    costs = {"layers.0": 6, "norm": 5, "layers.1": 6, "layers.2": 6}
    node_memory = {node: costs.get(node.target, 0) for node in graph_module.graph.nodes}

    # the cut lands on the norm, and the next target always joins it: 5 + 6 > 10
    partitions = topological_partition(graph_module, targets, "auto", node_memory, 10)
    totals = [sum(node_memory[node] for node in partition) for partition in partitions]
    assert totals == [0, 6, 11, 6]

    messages = []
    sink = logger.add(messages.append, level="WARNING", format="{message}")
    try:
        target_nodes = find_target_nodes(graph_module, targets)
        grouping.log_partitions(partitions, target_nodes, node_memory, 10)
    finally:
        logger.remove(sink)

    # subgraphs are numbered from 1, like the calibration progress bars
    assert len(messages) == 1
    assert "1 subgraphs need more than" in messages[0]
    assert ": 3 (" in messages[0]


def test_get_node_modules():
    model = FourLayers()
    graph_module = torch.fx.symbolic_trace(model)
    node = next(n for n in graph_module.graph.nodes if n.target == "layers.0")
    assert get_node_modules(model, node) == ["layers.0"]

    # modules run inside wrapped code are recorded on the node by the tracer (#3264)
    node.meta[INVOKED_SUBMODULES_META_KEY] = ["layers"]
    assert get_node_modules(model, node) == [
        "layers.0",
        "layers",
        "layers.0",
        "layers.1",
        "layers.2",
        "layers.3",
    ]


class _KnownModifier:
    """Holds a byte per calibration token for every module, and 20 bytes of scratch"""

    def estimate_sequential_memory(self, module, num_tokens):
        return num_tokens, 20


class _UnknownModifier:
    def estimate_sequential_memory(self, module, num_tokens):
        return None


def test_get_module_costs_reports_unknown_modifiers():
    model = FourLayers()
    modifiers = [_KnownModifier(), _UnknownModifier()]
    costs, unknown = get_module_costs(model, {"head"}, modifiers, num_tokens=7)
    assert costs == {"head": (7, 20)}  # not offloaded, so onloading adds nothing
    assert unknown == {"_UnknownModifier"}

    _, unknown = get_module_costs(model, {"head"}, [_KnownModifier()], num_tokens=7)
    assert unknown == set()


def test_get_onload_bytes():
    linear = torch.nn.Linear(16, 8)
    assert get_onload_bytes(linear) == 0  # not offloaded

    offload_module(linear, onload_device="cpu", offload_device="cpu")
    assert get_onload_bytes(linear) == 0  # onloading does not add memory


@requires_gpu
def test_get_onload_bytes_offloaded():
    linear = torch.nn.Linear(16, 8, dtype=torch.bfloat16)
    linear.register_buffer("scale", torch.ones(8))
    offload_module(linear, onload_device=get_main_device(), offload_device="cpu")

    allocated = torch.accelerator.memory_allocated()
    assert get_onload_bytes(linear) == (16 * 8 + 8) * 2 + 8 * 4
    assert torch.accelerator.memory_allocated() == allocated  # nothing was onloaded


def _batches(*shapes):
    return [{"input_ids": torch.zeros(shape, dtype=torch.long)} for shape in shapes]


def test_get_input_shapes():
    # largest batch, longest sequence, and every token including padding
    assert get_input_shapes(_batches((2, 7), (3, 5))) == (3, 7, 2 * 7 + 3 * 5)

    assert get_input_shapes([{"inputs_embeds": torch.zeros(1, 4, 16)}]) is None
    assert get_input_shapes(_batches((7,))) is None
    assert get_input_shapes([(torch.zeros(1, 4),)]) is None


def test_get_input_shapes_reads_the_batches_calibrated_on():
    samples = [
        {"input_ids": torch.zeros(1, length, dtype=torch.long)}
        for length in range(1, 9)
    ]
    sampler = RandomSampler(samples, num_samples=4)
    dataloader = DataLoader(samples, sampler=sampler, collate_fn=lambda b: b[0])

    # a shuffling sampler picks the same random batches on the pass after counting
    torch.manual_seed(0)
    shapes = get_input_shapes(dataloader)
    lengths = [batch["input_ids"].shape[1] for batch in dataloader]
    assert shapes == (1, max(lengths), sum(lengths))


def test_get_input_shapes_keeps_a_dataloaders_own_shuffle():
    samples = _batches(*[(1, length) for length in range(1, 9)])

    def shuffled():
        generator = torch.Generator().manual_seed(0)
        return DataLoader(samples, batch_size=None, shuffle=True, generator=generator)

    # the dataloader's own generator is restored, not only the global one
    expected = [batch["input_ids"].shape[1] for batch in shuffled()]
    dataloader = shuffled()
    get_input_shapes(dataloader)
    assert [batch["input_ids"].shape[1] for batch in dataloader] == expected


class OnePassDataset(IterableDataset):
    """Yields its samples once, like a stream"""

    def __init__(self, samples):
        self.samples = iter(samples)

    def __iter__(self):
        return self.samples


def test_get_input_shapes_skips_streamed_datasets():
    dataloader = DataLoader(OnePassDataset(_batches((1, 8), (1, 8))), batch_size=None)

    # a second pass over a stream may yield other batches, or none, so it is not read
    assert get_input_shapes(dataloader) is None
    assert len(list(dataloader)) == 2


class Block(torch.nn.Module):
    """A decoder layer, as named by its model's `_no_split_modules`"""

    def __init__(self):
        super().__init__()
        self.mlp = torch.nn.Linear(4, 4)


def test_get_activation_width():
    model = torch.nn.Sequential(Block(), Block())
    model._no_split_modules = ["Block"]
    model.config = SimpleNamespace(
        hidden_size=16, intermediate_size=48, moe_intermediate_size=[8, 64]
    )

    # decoder layers start and end their subgraphs on the hidden states
    assert get_activation_width(model, set(model)) == 16
    model._no_split_modules = {"Block"}  # some transformers versions return a set
    assert get_activation_width(model, set(model)) == 16
    # smaller targets can cut through the widest intermediate in the config
    assert get_activation_width(model, {model[0].mlp}) == 64
    assert get_activation_width(model, None) == 64
    expected = 3 * 7 * 64 * ACTIVATION_BYTES
    assert estimate_activation_memory(model, (3, 7, 29), {model[0].mlp}) == expected

    model.config = SimpleNamespace()
    assert get_activation_width(model, set(model)) is None


def _tiny_llama():
    config = LlamaConfig(
        vocab_size=128,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    return AutoModelForCausalLM.from_config(config)


def test_get_activation_width_of_a_transformers_model():
    model = _tiny_llama()

    assert get_activation_width(model, set(model.model.layers)) == 128
    assert get_activation_width(model, {model.model.layers[0].mlp.down_proj}) == 256


def test_get_activation_width_without_no_split_modules():
    model = _tiny_llama()
    for module in model.modules():
        if isinstance(module, PreTrainedModel):
            module._no_split_modules = None  # the transformers default

    # without named decoder layers, targets are treated as smaller ones
    assert get_activation_width(model, set(model.model.layers)) == 256


def test_estimate_activation_memory():
    model = torch.nn.Linear(4, 4)
    model.config = SimpleNamespace(hidden_size=16)

    expected = 3 * 7 * 16 * ACTIVATION_BYTES
    assert estimate_activation_memory(model, (3, 7, 29)) == expected
    assert estimate_activation_memory(model, None) is None

    model.config = SimpleNamespace()
    assert estimate_activation_memory(model, (3, 7, 29)) is None


def test_get_memory_budget(monkeypatch):
    GiB = 1024**3
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: None)
    monkeypatch.setattr(
        torch.accelerator, "get_memory_info", lambda device: (30 * GiB, 40 * GiB)
    )
    # 90% of 40 GiB may be used, of which 10 GiB already is
    assert get_memory_budget(torch.device("cuda"), 0.9) == pytest.approx(26 * GiB)
    assert get_memory_budget(torch.device("cuda"), 1.0) == pytest.approx(30 * GiB)

    def unsupported(device):
        raise RuntimeError("not supported")

    monkeypatch.setattr(torch.accelerator, "get_memory_info", unsupported)
    assert get_memory_budget(torch.device("cuda"), 0.9) is None


@pytest.mark.parametrize(
    "kwargs",
    [
        {"sequential_targets_per_subgraph": "max"},
        {"sequential_targets_per_subgraph": 0},
        {"gpu_memory_utilization": 0},
        {"gpu_memory_utilization": 90},
    ],
)
def test_dataset_arguments_reject_invalid_grouping(kwargs):
    with pytest.raises(ValueError):
        DatasetArguments(**kwargs)


def test_dataset_arguments_accept_grouping():
    DatasetArguments(sequential_targets_per_subgraph="auto", gpu_memory_utilization=1)
    DatasetArguments(sequential_targets_per_subgraph=4)


def _plan(
    monkeypatch, budget, modifiers=(), batches=None, dataset_args=None, device="cuda:0"
):
    """Plan FourLayers on a simulated accelerator with the given budget"""
    monkeypatch.setattr(grouping, "get_main_device", lambda: torch.device(device))
    monkeypatch.setattr(grouping, "get_memory_budget", lambda *args: budget)

    model = FourLayers()
    model.config = SimpleNamespace(hidden_size=4)
    graph_module = torch.fx.symbolic_trace(model)
    node_modules = {
        node: get_node_modules(model, node) for node in graph_module.graph.nodes
    }
    plan = plan_subgraph_memory(
        model=model,
        node_modules=node_modules,
        dataloader=_batches((1, 8)) if batches is None else batches,
        modifiers=list(modifiers),
        dataset_args=DatasetArguments() if dataset_args is None else dataset_args,
    )
    return plan, {node.target: node for node in graph_module.graph.nodes}


@pytest.mark.parametrize("layerwise_decompression", [False, True])
def test_plan_subgraph_memory(monkeypatch, layerwise_decompression):
    activation_memory = 1 * 8 * 4 * ACTIVATION_BYTES
    plan, nodes = _plan(
        monkeypatch,
        budget=10_000,
        modifiers=[_KnownModifier()],
        dataset_args=DatasetArguments(layerwise_decompression=layerwise_decompression),
    )
    node_memory, max_memory = plan

    # every module holds a byte per token (8), and the scratch is smaller than the
    # activations, which are reserved from the budget
    assert node_memory[nodes["layers.0"]] == 8
    assert node_memory[nodes["head"]] == 8
    assert max_memory == 10_000 - activation_memory


def test_plan_subgraph_memory_without_accelerator(monkeypatch):
    monkeypatch.setattr(grouping, "get_main_device", lambda: torch.device("cpu"))
    with pytest.raises(MemoryEstimateUnavailable):
        plan_subgraph_memory(FourLayers(), {}, [], [], DatasetArguments())


@pytest.mark.parametrize(
    "offload_device,log_sequential_error,copies",
    [("cpu", False, 0), ("cuda", False, 1), ("cuda:0", True, 2), ("cuda:1", False, 0)],
)
def test_plan_subgraph_memory_reserves_activations_cached_on_device(
    monkeypatch, offload_device, log_sequential_error, copies
):
    dataset_args = DatasetArguments(
        sequential_offload_device=offload_device,
        log_sequential_error=log_sequential_error,
    )
    plan, _ = _plan(monkeypatch, budget=10_000, dataset_args=dataset_args)
    _, max_memory = plan

    # hidden states of every token (1 * 8) at 4 float32 hidden units, per copy
    activation_memory = 1 * 8 * 4 * ACTIVATION_BYTES
    assert max_memory == 10_000 - activation_memory - copies * 8 * 4 * 4


@pytest.mark.parametrize("budget", [None, 0, 1 * 8 * 4 * ACTIVATION_BYTES])
def test_plan_subgraph_memory_falls_back_without_budget(monkeypatch, budget):
    with pytest.raises(MemoryEstimateUnavailable):
        _plan(monkeypatch, budget=budget)


def test_plan_subgraph_memory_falls_back_for_unknown_memory(monkeypatch):
    with pytest.raises(MemoryEstimateUnavailable):
        _plan(monkeypatch, budget=10_000, modifiers=[_UnknownModifier()])

    with pytest.raises(MemoryEstimateUnavailable):
        _plan(monkeypatch, budget=10_000, batches=[{"inputs_embeds": None}])


def test_ranks_agree_when_activations_are_cached_on_one_rank(monkeypatch):
    """Activations cached on one rank's GPU must not make the ranks plan differently"""
    dataset_args = DatasetArguments(sequential_offload_device="cuda:1")
    monkeypatch.setattr(grouping, "is_distributed", lambda: True)
    devices = ("cuda:0", "cuda:1")

    # the cache leaves only the budget of the rank whose GPU holds it, before ranks
    # agree on the smallest budget
    budgets = []

    def contribute(budget, shapes, device):
        budgets.append(budget)
        return budget, shapes

    monkeypatch.setattr(grouping, "reduce_across_ranks", contribute)
    for device in devices:
        _plan(monkeypatch, 10_000, dataset_args=dataset_args, device=device)
    assert budgets == [10_000, 10_000 - 8 * 4 * 4]

    # so every rank plans with the same budget, and chooses the same groups
    def agree(budget, shapes, device):
        return min(budgets), shapes

    monkeypatch.setattr(grouping, "reduce_across_ranks", agree)
    plans = []
    for device in devices:
        (node_memory, max_memory), _ = _plan(
            monkeypatch, 10_000, dataset_args=dataset_args, device=device
        )
        plans.append(({n.name: m for n, m in node_memory.items()}, max_memory))
    assert plans[0] == plans[1]


def _reduce(monkeypatch, local, other):
    """Reduce (budget, shapes) across this rank and one other rank"""

    def encode(budget, shapes):
        values = [budget is not None, shapes is not None, budget or 0]
        return torch.tensor(values + [-value for value in shapes or (0, 0, 0)])

    def all_reduce(values, op):
        assert op == grouping.dist.ReduceOp.MIN
        values.copy_(torch.minimum(values, encode(*other)))

    monkeypatch.setattr(grouping.dist, "all_reduce", all_reduce)
    return grouping.reduce_across_ranks(*local, torch.device("cpu"))


def test_reduce_across_ranks(monkeypatch):
    # the smallest budget, and the largest batch, sequence and number of tokens
    reduced = _reduce(monkeypatch, (1000, (2, 16, 64)), (900, (4, 8, 32)))
    assert reduced == (900, (4, 16, 64))


def test_reduce_across_ranks_falls_back_together(monkeypatch):
    # a value which one rank could not measure is unknown on every rank
    assert _reduce(monkeypatch, (1000, (2, 16, 64)), (None, (2, 16, 64))) == (
        None,
        (2, 16, 64),
    )
    assert _reduce(monkeypatch, (1000, (2, 16, 64)), (900, None)) == (900, None)


@pytest.fixture()
def fake_pipeline_inputs():
    model = torch.nn.Linear(4, 4)
    session = active_session()
    session.reset()
    session.initialize(model=model, start=-1)

    samples = [{"h": torch.ones(1, 4)} for _ in range(2)]
    dataloader = DataLoader(samples, batch_size=1, collate_fn=lambda b: b[0])

    yield model, dataloader

    session.finalize()


class _FakeSubgraph:
    """Passes its input through, and owns no modules"""

    input_names = {"h"}
    consumed_names = set()

    def forward(self, model, **kwargs):
        return {"h": kwargs["h"]}

    def submodules(self, model, recurse=True):
        return []

    def submodule_dict(self, model, recurse=True):
        return {}


@patch(f"{_PIPELINE}.infer_sequential_targets", return_value=["Linear"])
@patch(f"{_PIPELINE}.plan_subgraphs")
@patch(f"{_PIPELINE}.find_modules_outside_graph", return_value={})
@patch(f"{_PIPELINE}.trace_graph")
def test_pipeline_traces_then_partitions(
    mock_trace, mock_outside, mock_plan, mock_targets, fake_pipeline_inputs
):
    graph, targets = MagicMock(), {MagicMock()}
    mock_trace.return_value = (graph, targets)
    mock_plan.return_value = ([_FakeSubgraph()], None)
    model, dataloader = fake_pipeline_inputs

    dataset_args = DatasetArguments(sequential_targets_per_subgraph="auto")
    SequentialPipeline()(model, dataloader, dataset_args, RestructureHandler(model))

    # the graph is traced once and partitioned once, with what "auto" needs
    mock_trace.assert_called_once()
    mock_plan.assert_called_once_with(
        model, graph, targets, "auto", dataloader, ANY, dataset_args
    )


def _run_oneshot(tmp_path, recipe, targets_per_subgraph="auto"):
    """
    Run oneshot on a tiny seeded model without network access, and return the logged
    messages and the calibrated weights
    """
    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size=128,
        hidden_size=128,  # multiples of the W4A16 group size
        intermediate_size=256,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    AutoModelForCausalLM.from_config(config).save_pretrained(tmp_path)
    model = AutoModelForCausalLM.from_pretrained(tmp_path)
    num_samples, seq_len = 4, 16
    dataset = Dataset.from_dict(
        {
            "input_ids": torch.randint(0, 128, (num_samples, seq_len)).tolist(),
            "attention_mask": [[1] * seq_len] * num_samples,
        }
    )
    # only needed to satisfy oneshot, the dataset is already tokenized
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.WordLevel({"<unk>": 0}, unk_token="<unk>")),
        unk_token="<unk>",
    )

    messages = []
    sink = logger.add(messages.append, level="INFO", format="{message}")
    try:
        oneshot(
            model=model,
            processor=tokenizer,
            dataset=dataset,
            recipe=recipe,
            num_calibration_samples=num_samples,
            sequential_targets_per_subgraph=targets_per_subgraph,
        )
    finally:
        logger.remove(sink)

    weights = {name: value.clone() for name, value in model.state_dict().items()}
    return messages, weights


parametrize_auto_recipes = pytest.mark.parametrize(
    "recipe",
    [
        lambda: GPTQModifier(targets="Linear", scheme="W4A16", ignore=["lm_head"]),
        pytest.param(
            lambda: [
                AWQModifier(),
                QuantizationModifier(
                    targets="Linear", scheme="W4A16_ASYM", ignore=["lm_head"]
                ),
            ],
            marks=requires_gpu(1),
        ),
        lambda: [
            SmoothQuantModifier(smoothing_strength=0.8),
            GPTQModifier(targets="Linear", scheme="W8A8", ignore=["lm_head"]),
        ],
    ],
    ids=["gptq", "awq", "smoothquant"],
)


@requires_gpu
@parametrize_auto_recipes
def test_oneshot_auto_group_sizes(tmp_path, recipe):
    messages, _ = _run_oneshot(tmp_path, recipe())

    # a tiny model fits in a single subgraph
    assert any("subgraphs of sizes [4]" in message for message in messages)


@parametrize_auto_recipes
def test_oneshot_auto_matches_fixed_grouping(tmp_path, monkeypatch, recipe):
    """
    "auto" end to end on any device: with the real memory estimates and room for two
    decoder layers per subgraph, it calibrates exactly like two targets per subgraph
    """
    monkeypatch.setattr(grouping, "get_main_device", lambda: torch.device("cuda"))
    monkeypatch.setattr(grouping, "get_memory_budget", lambda *args: 1024**3)
    plan = helpers.plan_subgraph_memory

    def room_for_two_layers(*args):
        node_memory, _ = plan(*args)
        layer = max(
            memory
            for node, memory in node_memory.items()
            if node.op == "call_module" and node.target.startswith("model.layers.")
        )
        return node_memory, 2 * layer + layer // 2

    monkeypatch.setattr(helpers, "plan_subgraph_memory", room_for_two_layers)
    messages, auto_weights = _run_oneshot(tmp_path / "auto", recipe())
    _, fixed_weights = _run_oneshot(tmp_path / "fixed", recipe(), 2)

    assert any("subgraphs of sizes [2, 2]" in message for message in messages)
    assert auto_weights.keys() == fixed_weights.keys()
    for name, weight in auto_weights.items():
        assert torch.equal(weight, fixed_weights[name]), name


class UnestimatedModifier(Modifier):
    """Needs calibration data, but does not estimate its memory"""

    requires_calibration_data: bool = True

    def on_initialize(self, state, **kwargs):
        return True


@requires_gpu
def test_oneshot_auto_falls_back_for_unknown_memory(tmp_path):
    recipe = [
        UnestimatedModifier(),
        QuantizationModifier(targets="Linear", scheme="W8A8", ignore=["lm_head"]),
    ]
    messages, _ = _run_oneshot(tmp_path, recipe)

    # memory which is not estimated may grow with the number of targets per subgraph
    assert any(
        "UnestimatedModifier" in message and "Falling back" in message
        for message in messages
    )
    assert not any("subgraphs of sizes" in message for message in messages)


class _HeldModifier:
    """Holds 4000 bytes for every module, and 20 bytes of scratch"""

    def estimate_sequential_memory(self, module, num_tokens):
        return 4000, 20


def _plan_batch(
    monkeypatch,
    budget,
    modifiers=(_HeldModifier(),),
    dataset_args=None,
    device="cuda:0",
    targets_per_subgraph=1,
):
    """Size batches for FourLayers on a simulated accelerator with the given budget"""
    monkeypatch.setattr(grouping, "get_main_device", lambda: torch.device(device))
    monkeypatch.setattr(grouping, "get_memory_budget", lambda *args: budget)

    model = FourLayers()
    model.config = SimpleNamespace(hidden_size=4)
    targets = set(model.layers)
    graph_module = torch.fx.symbolic_trace(model)
    node_modules = {
        node: get_node_modules(model, node) for node in graph_module.graph.nodes
    }
    partitions = topological_partition(graph_module, targets, targets_per_subgraph)
    return plan_batch_tokens(
        model=model,
        node_modules=node_modules,
        partitions=partitions,
        dataloader=_batches((1, 8)),
        modifiers=list(modifiers),
        dataset_args=DatasetArguments() if dataset_args is None else dataset_args,
        targets=targets,
    )


@pytest.mark.parametrize(
    "targets_per_subgraph,subgraph_memory", [(1, 8000), (2, 12000)]
)
def test_plan_batch_tokens(monkeypatch, targets_per_subgraph, subgraph_memory):
    # the largest subgraph holds the last layer(s) and the head, at 4000 bytes each,
    # and each token costs 4 hidden units of ACTIVATION_BYTES
    max_tokens = _plan_batch(
        monkeypatch, budget=100_000, targets_per_subgraph=targets_per_subgraph
    )
    assert max_tokens == (100_000 - subgraph_memory) // (4 * ACTIVATION_BYTES)


def test_plan_batch_tokens_without_accelerator(monkeypatch):
    with pytest.raises(MemoryEstimateUnavailable):
        _plan_batch(monkeypatch, budget=100_000, device="cpu")


@pytest.mark.parametrize(
    "budget",
    [None, 8000 + 7 * 4 * ACTIVATION_BYTES],  # unmeasured, or under one 8-token sample
)
def test_plan_batch_tokens_falls_back_without_budget(monkeypatch, budget):
    with pytest.raises(MemoryEstimateUnavailable):
        _plan_batch(monkeypatch, budget=budget)


def test_plan_batch_tokens_falls_back_with_layerwise_decompression(monkeypatch):
    dataset_args = DatasetArguments(layerwise_decompression=True)
    with pytest.raises(MemoryEstimateUnavailable):
        _plan_batch(monkeypatch, budget=100_000, dataset_args=dataset_args)


def test_plan_batch_tokens_falls_back_for_unknown_memory(monkeypatch):
    modifiers = [_HeldModifier(), _UnknownModifier()]
    with pytest.raises(MemoryEstimateUnavailable):
        _plan_batch(monkeypatch, budget=100_000, modifiers=modifiers)


def test_plan_subgraphs_sets_token_budget(monkeypatch):
    from llmcompressor.datasets.utils import format_calibration_data

    monkeypatch.setattr(helpers, "plan_batch_tokens", lambda *args, **kwargs: 8)
    model = FourLayers()
    graph = torch.fx.symbolic_trace(model)
    targets = set(model.layers)
    args = DatasetArguments(batch_size="auto", shuffle_calibration_samples=False)
    dataset = Dataset.from_dict({"input_ids": [[1] * n for n in (6, 3, 3, 2)]})
    loader = format_calibration_data(args, dataset, processor=None)

    _, token_budget = plan_subgraphs(model, graph, targets, 1, loader, [], args)
    assert token_budget == 8

    # the pipeline applies the budget to the sampler
    loader.batch_sampler.set_token_budget(token_budget)
    # lengths 6, 3, 3, 2: a padded budget of 8 gives [6], [3, 3], [2]
    assert [tuple(b["input_ids"].shape) for b in loader] == [(1, 6), (2, 3), (1, 2)]


def test_plan_subgraphs_keeps_custom_dataloaders(monkeypatch):
    def plan(*args, **kwargs):
        raise AssertionError("batches should not be planned")

    monkeypatch.setattr(helpers, "plan_batch_tokens", plan)
    model = FourLayers()
    graph = torch.fx.symbolic_trace(model)
    targets = set(model.layers)
    loader = DataLoader([{"input_ids": torch.ones(1, 4)}], batch_size=1)
    args = DatasetArguments(batch_size="auto")
    _, token_budget = plan_subgraphs(model, graph, targets, 1, loader, [], args)
    assert token_budget is None


@pytest.mark.parametrize("token_budget", [None, 8])
@patch(f"{_PIPELINE}.infer_sequential_targets", return_value=["Linear"])
@patch(f"{_PIPELINE}.plan_subgraphs")
@patch(f"{_PIPELINE}.find_modules_outside_graph", return_value={})
@patch(f"{_PIPELINE}.trace_graph")
def test_pipeline_applies_token_budget(
    mock_trace,
    mock_outside,
    mock_plan,
    mock_targets,
    token_budget,
    fake_pipeline_inputs,
):
    graph, targets = MagicMock(), {MagicMock()}
    mock_trace.return_value = (graph, targets)
    mock_plan.return_value = ([_FakeSubgraph()], token_budget)
    model, dataloader = fake_pipeline_inputs
    dataloader.batch_sampler.set_token_budget = MagicMock()

    SequentialPipeline()(
        model, dataloader, DatasetArguments(), RestructureHandler(model)
    )

    # the budget is applied to the sampler only when plan_subgraphs returns one
    if token_budget is None:
        dataloader.batch_sampler.set_token_budget.assert_not_called()
    else:
        dataloader.batch_sampler.set_token_budget.assert_called_once_with(8)
