"""
Tests for the sequential pipeline's memory estimates and automatic grouping.

`sequential_targets_per_subgraph="auto"` groups consecutive sequential targets by
directly estimating the memory each traced node holds and scratches, and
`batch_size="auto"` (exposed to `trace_subgraphs`, wired up in a future PR) solves the
dual problem: it holds the partitions fixed and solves for the token budget which
fits in memory.
"""

import sys
from types import SimpleNamespace
from unittest.mock import ANY, patch

import psutil
import pytest
import torch
import torch.fx
from compressed_tensors.offload.utils import module_size
from datasets import Dataset
from loguru import logger
from pydantic import PrivateAttr
from tokenizers import Tokenizer, models
from torch.utils.data import DataLoader, IterableDataset
from transformers import (
    AutoModelForCausalLM,
    LlamaConfig,
    PreTrainedConfig,
    PreTrainedTokenizerFast,
)

import llmcompressor.pipelines.sequential.helpers as helpers
import llmcompressor.pipelines.sequential.memory as memory
from llmcompressor import oneshot
from llmcompressor.args.dataset_arguments import DatasetArguments
from llmcompressor.core import active_session
from llmcompressor.modeling.restructures import RestructureHandler
from llmcompressor.modifiers import Modifier
from llmcompressor.modifiers.gptq import GPTQModifier
from llmcompressor.modifiers.quantization import QuantizationModifier
from llmcompressor.modifiers.transform.awq import AWQModifier
from llmcompressor.modifiers.transform.smoothquant import SmoothQuantModifier
from llmcompressor.pipelines.sequential.helpers import (
    _get_max_tokens,
    _sync_dataloader_info,
    _topological_partition,
    find_target_nodes,
)
from llmcompressor.pipelines.sequential.memory import (
    _estimate_module_act_memory,
    _estimate_node_held_memory,
    _estimate_node_scratch_memory,
    _estimate_residual_stream_memory,
    _get_max_memory,
    _get_token_budget,
)
from llmcompressor.pipelines.sequential.pipeline import SequentialPipeline
from tests.testing_utils import requires_gpu

_PIPELINE = "llmcompressor.pipelines.sequential.pipeline"

# memory estimates read `model.config`, which pre-trained models carry; mirror it
# for plain test modules built directly by tests
_DUMMY_CONFIG = SimpleNamespace(dtype=torch.float32, hidden_size=4)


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


def _traced(model: torch.nn.Module) -> torch.fx.GraphModule:
    # memory estimates read `model.config`, which pre-trained models carry; mirror
    # it for plain test modules
    model.config = _DUMMY_CONFIG
    return torch.fx.symbolic_trace(model)


def _partition_by_memory(
    monkeypatch, model: torch.nn.Module, node_memory: dict[str, int], max_memory: int
):
    """
    Partition the model with `"auto"`, where each node holds the given number of
    bytes (keyed by node name) and nothing scratches
    """
    graph_module = _traced(model)
    targets = set(model.layers)
    target_nodes = find_target_nodes(graph_module, targets)

    monkeypatch.setattr(
        memory,
        "_estimate_node_held_memory",
        lambda model, node, modifiers, num_tokens, required=False: node_memory.get(
            node.name, 0
        ),
    )
    monkeypatch.setattr(
        memory,
        "_estimate_node_scratch_memory",
        lambda model, node, modifiers, num_tokens, required=False: 0,
    )
    partitions = _topological_partition(
        model,
        graph_module,
        target_nodes,
        targets_per_subgraph="auto",
        token_budget=0,
        max_memory=max_memory,
        modifiers=[],
    )
    return partitions, target_nodes


def _group_sizes(
    monkeypatch, node_memory: dict[str, int], max_memory: int
) -> list[int]:
    """
    Partition FourLayers by memory, where each node holds the given number of bytes,
    and count the targets in each partition after the first
    """
    partitions, target_nodes = _partition_by_memory(
        monkeypatch, FourLayers(), node_memory, max_memory
    )
    return [len(target_nodes.intersection(p)) for p in partitions][1:]


LAYERS = {f"layers_{index}": 10 for index in range(4)}


def test_partition_by_memory_fits_all(monkeypatch):
    assert _group_sizes(monkeypatch, LAYERS | {"head": 10}, max_memory=100) == [4]


def test_partition_by_memory_splits_at_budget(monkeypatch):
    # three layers fit in 30; the last layer starts a new partition with the head
    assert _group_sizes(monkeypatch, LAYERS | {"head": 10}, max_memory=30) == [3, 1]


def test_partition_by_memory_cuts_before_costly_nodes_after_targets(monkeypatch):
    # the head does not fit with the last two layers, so it gets its own partition
    assert _group_sizes(monkeypatch, LAYERS | {"head": 10}, max_memory=25) == [2, 2, 0]


def test_partition_by_memory_oversized_target_gets_its_own_partition(monkeypatch):
    assert _group_sizes(monkeypatch, LAYERS | {"layers_1": 100}, max_memory=50) == [
        1,
        1,
        2,
    ]


def test_partition_by_memory_keeps_free_nodes_with_the_node_before_them(monkeypatch):
    # the head onloads nothing, so it stays with the partition before it while that
    # partition fits; the oversized layer is over budget on its own, so the head
    # starts a fresh partition after it
    assert _group_sizes(monkeypatch, LAYERS | {"layers_3": 100}, max_memory=50) == [
        3,
        1,
        0,
    ]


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


def test_partition_by_memory_never_splits_more_than_one_target_each(monkeypatch):
    model = NormsBetweenLayers()
    graph_module = _traced(model)
    target_nodes = find_target_nodes(graph_module, set(model.layers))
    node_memory = {
        node.name: 10 if node.name.startswith("layers_") else 1
        for node in graph_module.graph.nodes
        if node.op == "call_module"
    }

    # each target fills the budget except for just enough room for the norm after
    # it, so each norm joins the partition of the target before it rather than
    # starting a partition of its own
    monkeypatch.setattr(
        memory,
        "_estimate_node_held_memory",
        lambda model, node, modifiers, num_tokens, required=False: node_memory.get(
            node.name, 0
        ),
    )
    monkeypatch.setattr(
        memory,
        "_estimate_node_scratch_memory",
        lambda model, node, modifiers, num_tokens, required=False: 0,
    )
    partitions = _topological_partition(
        model,
        graph_module,
        target_nodes,
        targets_per_subgraph="auto",
        token_budget=0,
        max_memory=11,
        modifiers=[],
    )
    single = _topological_partition(
        model,
        graph_module,
        target_nodes,
        targets_per_subgraph=1,
        token_budget=0,
        max_memory=sys.maxsize,
        modifiers=[],
    )
    assert len(partitions) == len(single)
    assert all(len(target_nodes.intersection(p)) == 1 for p in partitions[1:])


def test_fixed_grouping_warns_when_estimated_to_oom():
    model = FourLayers()
    graph_module = _traced(model)
    target_nodes = find_target_nodes(graph_module, set(model.layers))

    # a budget without room for even one layer warns that the fixed grouping is
    # estimated to run out of memory; the estimate is ignored when partitioning
    messages = []
    sink = logger.add(messages.append, level="WARNING", format="{message}")
    try:
        _topological_partition(
            model,
            graph_module,
            target_nodes,
            targets_per_subgraph=4,
            token_budget=0,
            max_memory=0,
            modifiers=[],
        )
    finally:
        logger.remove(sink)

    assert any("estimated to result in OOM" in message for message in messages)


# --- node memory estimates ---


class _KnownModifier:
    """Holds a byte per calibration token for every module, and 20 bytes of scratch"""

    def estimate_sequential_memory(self, module, num_tokens):
        return num_tokens, 20


def test_estimate_node_held_memory_sums_modules_and_modifiers():
    model = FourLayers()
    graph_module = _traced(model)
    node = next(n for n in graph_module.graph.nodes if n.target == "layers.0")

    held = _estimate_node_held_memory(model, node, [_KnownModifier()], num_tokens=7)
    # the module's weights, plus a byte per token held by the modifier
    assert held == module_size(model.layers[0]) + 7

    # nodes which call nothing hold nothing
    placeholder = next(n for n in graph_module.graph.nodes if n.op == "placeholder")
    assert _estimate_node_held_memory(model, placeholder, [], num_tokens=7) == 0


def test_estimate_node_held_memory_counts_ancestor_module_parameters():
    class ModelWithParentParameter(torch.nn.Module):
        """Reads an ancestor module's parameter directly in forward"""

        def __init__(self):
            super().__init__()
            self.parent = torch.nn.Module()
            self.parent.weight = torch.nn.Parameter(torch.ones(4))
            self.parent.child = torch.nn.Linear(4, 4)

        def forward(self, x):
            return self.parent.child(x * self.parent.weight)

    model = ModelWithParentParameter()
    graph_module = _traced(model)
    node = next(n for n in graph_module.graph.nodes if n.op == "get_attr")
    assert node.target == "parent.weight"

    # reading a parameter of an ancestor module onloads that whole module,
    # descendants included, so its entire size counts against the partition
    assert _estimate_node_held_memory(model, node, [], num_tokens=0) == (
        module_size(model.parent)
    )


def test_estimate_node_held_memory_skips_root_parameters():
    class ModelWithRootParameter(torch.nn.Module):
        """Reads a root-level parameter directly in forward"""

        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.ones(4))
            self.layer = torch.nn.Linear(4, 4)

        def forward(self, x):
            return self.layer(x * self.scale)

    model = ModelWithRootParameter()
    graph_module = _traced(model)
    node = next(n for n in graph_module.graph.nodes if n.op == "get_attr")
    assert node.target == "scale"

    # claiming the root would claim every module, so root-level parameters (whose
    # `get_attr` targets carry no module path) are never attributed to a subgraph
    assert _estimate_node_held_memory(model, node, [], num_tokens=0) == 0


def test_estimate_node_scratch_memory_sums_activations_and_modifiers():
    model = FourLayers()
    graph_module = _traced(model)
    node = next(n for n in graph_module.graph.nodes if n.target == "layers.0")

    scratch = _estimate_node_scratch_memory(
        model, node, [_KnownModifier()], num_tokens=7
    )
    # activations of a Linear(4, 4) for 7 tokens, plus modifier scratch
    expected = 7 * 4 * torch.float32.itemsize + 20
    assert scratch == expected


def test_estimate_module_act_memory():
    config = LlamaConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
    )
    model = AutoModelForCausalLM.from_config(config)
    attention = model.model.layers[0].self_attn
    num_tokens = 3

    # projections are sized by their out_features, each counted individually
    projections = sum(
        _estimate_module_act_memory(child, num_tokens, config)
        for child in attention.children()
        if isinstance(child, torch.nn.Linear)
    )
    assert projections > 0

    # q, k, and v activations are all materialized and held at once
    head_dim = config.head_dim or config.hidden_size // config.num_attention_heads
    qkv = (
        num_tokens
        * head_dim
        * (config.num_attention_heads + 2 * config.num_key_value_heads)
        * torch.float32.itemsize
    )

    # only eager attention materializes the full score matrix (in fp32)
    config._attn_implementation = "eager"
    assert _estimate_module_act_memory(attention, num_tokens, config) == (
        qkv + 2 * num_tokens * num_tokens * torch.float32.itemsize
    )

    config._attn_implementation = "sdpa"
    assert _estimate_module_act_memory(attention, num_tokens, config) == qkv

    # containers materialize no activations of their own; their descendants are
    # counted individually
    sequential = torch.nn.Sequential(torch.nn.Linear(4, 8))
    assert _estimate_module_act_memory(sequential, num_tokens, config) == 0
    assert _estimate_module_act_memory(sequential[0], num_tokens, config) == (
        num_tokens * 8 * torch.float32.itemsize
    )


def test_estimate_residual_stream_memory():
    tokens, itemsize = 7, torch.float32.itemsize
    vision = PreTrainedConfig()
    vision.hidden_size = 8

    # the residual stream is one value per token per hidden unit
    config = SimpleNamespace(dtype=torch.float32, hidden_size=4, sub_configs={})
    model = SimpleNamespace(config=config)
    assert _estimate_residual_stream_memory(model, tokens) == 7 * 4 * itemsize

    # the widest hidden size across the config and its sub configs is used
    config.sub_configs = {"vision": vision}
    config.vision = vision
    assert _estimate_residual_stream_memory(model, tokens) == 7 * 8 * itemsize


# --- token budgets ---


def _batches(*shapes):
    return [{"input_ids": torch.zeros(shape, dtype=torch.long)} for shape in shapes]


def test_get_max_tokens():
    # the largest number of tokens in any batch, including padding
    assert _get_max_tokens(DataLoader(_batches((2, 7), (3, 5)), batch_size=None)) == 15
    assert _get_max_tokens(DataLoader(_batches((1, 8)), batch_size=None)) == 8


def test_get_max_tokens_skips_streamed_datasets():
    class OnePassDataset(IterableDataset):
        """Yields its samples once, like a stream"""

        def __init__(self, samples):
            self.samples = iter(samples)

        def __iter__(self):
            return self.samples

    dataloader = DataLoader(OnePassDataset(_batches((1, 8), (1, 8))), batch_size=None)

    # a second pass over a stream may yield other batches, or none, so it is not read
    assert _get_max_tokens(dataloader) == sys.maxsize
    assert len(list(dataloader)) == 2


@pytest.mark.parametrize(
    "batch",
    [{"inputs_embeds": torch.zeros(1, 4, 16)}, (torch.zeros(1, 4),)],
    ids=["no_input_ids", "not_a_dict"],
)
def test_get_max_tokens_falls_back_for_unknown_batches(batch):
    assert _get_max_tokens(DataLoader([batch], batch_size=None)) == sys.maxsize


def test_get_max_memory_on_accelerator(monkeypatch):
    GiB = 1024**3
    monkeypatch.setattr(memory, "get_main_device", lambda: torch.device("cuda"))
    monkeypatch.setattr(
        torch.accelerator, "get_memory_info", lambda device: (30 * GiB, 40 * GiB)
    )

    assert _get_max_memory(0.9) == int(40 * GiB * 0.9)
    assert _get_max_memory(1.0) == 40 * GiB


def test_get_max_memory_on_cpu(monkeypatch):
    GiB = 1024**3
    monkeypatch.setattr(memory, "get_main_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(
        psutil, "virtual_memory", lambda: SimpleNamespace(total=20 * GiB)
    )

    assert _get_max_memory(0.5) == 10 * GiB


def test_get_token_budget_fits_memory_left_after_weights(monkeypatch):
    model = FourLayers()
    graph_module = _traced(model)
    target_nodes = find_target_nodes(graph_module, set(model.layers))
    partitions = _topological_partition(
        model,
        graph_module,
        target_nodes,
        targets_per_subgraph=1,
        token_budget=0,
        max_memory=sys.maxsize,
        modifiers=[],
    )

    # every partition holds 10 bytes per node plus a byte per token, and the
    # residual stream costs 2 bytes per token
    monkeypatch.setattr(
        memory,
        "_estimate_node_held_memory",
        lambda model, node, m, t, required=False: 10 + t,
    )
    monkeypatch.setattr(
        memory,
        "_estimate_node_scratch_memory",
        lambda model, node, m, t, required=False: 0,
    )
    monkeypatch.setattr(
        memory, "_estimate_residual_stream_memory", lambda model, t: 2 * t
    )

    def budget(max_memory: int) -> int:
        return _get_token_budget(model, partitions, [], max_memory)

    # the largest partition holds three nodes: 30 bytes plus 3 bytes per token,
    # carried by a residual stream of 2 bytes per token
    assert budget(80) == 9
    assert budget(10_000) > budget(80)

    # weights which no token budget can fit raise like the pipeline would
    with pytest.raises(torch.OutOfMemoryError, match="targets_per_subgraph"):
        budget(10)


def test_sync_dataloader_info_agrees_on_smallest_token_budget(monkeypatch):
    sample_input = {"input_ids": torch.zeros(1, 4, dtype=torch.long)}
    ops = []

    def all_reduce(tensor, op):
        ops.append(op)
        if op == helpers.dist.ReduceOp.MIN:
            tensor.fill_(900)  # the other rank has less free memory
        else:
            tensor.fill_(1200)  # the other rank counted more tokens

    monkeypatch.setattr(helpers, "is_distributed", lambda: True)
    monkeypatch.setattr(helpers, "get_source_rank", lambda: 0)
    monkeypatch.setattr(helpers.dist, "all_reduce", all_reduce)
    monkeypatch.setattr(
        helpers.dist,
        "broadcast_object_list",
        lambda obj_list, src: obj_list.__setitem__(0, sample_input),
    )

    max_memory, token_budget, synced_sample = _sync_dataloader_info(
        1000, 800, {"other": 1}
    )
    # the smallest max memory is used, and the sample used for tracing comes from
    # the source rank
    assert max_memory == 900
    assert token_budget == 1200
    assert synced_sample is sample_input
    assert ops == [
        helpers.dist.ReduceOp.MIN,
        helpers.dist.ReduceOp.MAX,
    ]


def test_sync_dataloader_info_skips_auto_token_budget(monkeypatch):
    calls = []
    monkeypatch.setattr(helpers, "is_distributed", lambda: True)
    monkeypatch.setattr(helpers, "get_source_rank", lambda: 0)
    monkeypatch.setattr(helpers.dist, "all_reduce", lambda *args: calls.append("min"))
    monkeypatch.setattr(
        helpers.dist,
        "broadcast_object_list",
        lambda obj_list, src: calls.append("broadcast"),
    )

    # with token_budget="auto" only the sample is shared; the budget is chosen after
    max_memory, token_budget, _ = _sync_dataloader_info(
        1000, "auto", {"input_ids": None}
    )
    assert token_budget == "auto"
    assert calls == ["min", "broadcast"]


# --- dataset arguments ---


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


# --- the pipeline call ---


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


@patch(f"{_PIPELINE}.trace_subgraphs")
def test_pipeline_traces_and_partitions_in_one_call(mock_trace, fake_pipeline_inputs):
    mock_trace.return_value = ([_FakeSubgraph()], 0)
    model, dataloader = fake_pipeline_inputs

    dataset_args = DatasetArguments(sequential_targets_per_subgraph="auto")
    SequentialPipeline()(model, dataloader, dataset_args, RestructureHandler(model))

    # tracing, memory planning, and partitioning happen in a single call, which
    # receives everything "auto" needs to estimate memory
    mock_trace.assert_called_once_with(
        model,
        dataloader=dataloader,
        sequential_targets=dataset_args.sequential_targets,
        ignore=dataset_args.tracing_ignore,
        targets_per_subgraph="auto",
        batch_size=dataset_args.batch_size,
        modifiers=ANY,
        gpu_memory_utilization=dataset_args.gpu_memory_utilization,
    )


# --- end to end ---


class _RecordCalibration(Modifier):
    """Records the modules calibrated per sequential epoch"""

    requires_calibration_data: bool = True
    _epochs: list[set[torch.nn.Module]] = PrivateAttr(default_factory=list)

    def on_initialize(self, state, **kwargs):
        return True

    def on_sequential_epoch_end(self, state, event, modules, **kwargs):
        self._epochs.append(set(modules.values()))

    def estimate_sequential_memory(self, module, num_tokens):
        return 0, 0


def _run_oneshot(tmp_path, recipe, targets_per_subgraph="auto"):
    """
    Run oneshot on a tiny seeded model without network access, and return the
    calibrated weights and the number of decoder layers per subgraph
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

    recorder = _RecordCalibration()
    modifiers = recipe if isinstance(recipe, list) else [recipe]
    oneshot(
        model=model,
        processor=tokenizer,
        dataset=dataset,
        recipe=[recorder, *modifiers],
        num_calibration_samples=num_samples,
        sequential_targets_per_subgraph=targets_per_subgraph,
        stage_weights_in_pinned_memory=False,
    )

    weights = {name: value.clone() for name, value in model.state_dict().items()}
    groups = [
        sum(type(module).__name__ == "LlamaDecoderLayer" for module in modules)
        for modules in recorder._epochs
    ]
    return weights, groups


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
    _, groups = _run_oneshot(tmp_path, recipe())

    # a tiny model fits in a single subgraph
    assert groups == [0, 4]


@parametrize_auto_recipes
def test_oneshot_auto_matches_fixed_grouping(tmp_path, monkeypatch, recipe):
    """
    "auto" end to end on any device: with the real memory estimates but room for two
    decoder layers per subgraph, it calibrates exactly like two targets per subgraph
    """
    # only decoder layers hold memory, one byte each, with no scratch or residual
    monkeypatch.setattr(
        memory,
        "_estimate_node_held_memory",
        lambda model, node, modifiers, num_tokens, required=False: int(
            node.op == "call_module" and node.target.startswith("model.layers.")
        ),
    )
    monkeypatch.setattr(
        memory,
        "_estimate_node_scratch_memory",
        lambda model, node, m, t, required=False: 0,
    )
    monkeypatch.setattr(memory, "_estimate_residual_stream_memory", lambda model, t: 0)
    monkeypatch.setattr(memory, "_get_max_memory", lambda utilization: 2)

    auto_weights, auto_groups = _run_oneshot(tmp_path / "auto", recipe())
    fixed_weights, fixed_groups = _run_oneshot(tmp_path / "fixed", recipe(), 2)

    assert auto_groups == fixed_groups == [0, 2, 2]
    assert auto_weights.keys() == fixed_weights.keys()
    for name, weight in auto_weights.items():
        assert torch.equal(weight, fixed_weights[name]), name
