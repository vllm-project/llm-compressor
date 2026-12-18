import contextlib
import enum
import inspect
from collections import UserDict, deque
from dataclasses import dataclass
from functools import wraps
from types import FunctionType, MethodType
from typing import TYPE_CHECKING, Any, Callable

import torch
from compressed_tensors.compressors import compress_module
from compressed_tensors.distributed import is_distributed, replace_module_parallel
from compressed_tensors.offload import disable_onloading
from compressed_tensors.quantization import QuantizationStatus
from compressed_tensors.quantization.lifecycle.initialize import _is_attention_module
from compressed_tensors.quantization.utils import is_module_quantized
from compressed_tensors.utils import patch_attr
from compressed_tensors.utils.match import match_named_modules
from loguru import logger
from torch.fx import Graph, GraphModule, Node
from torch.fx.graph import PythonCode
from torch.fx.proxy import Argument
from torch.nn import Module
from tqdm import tqdm
from transformers import PreTrainedModel
from transformers.configuration_utils import PretrainedConfig
from transformers.utils import ModelOutput

from llmcompressor.datasets.utils import (
    DataCollatorWithFlattening,
    DataCollatorWithPadding,
    DataCollatorWithTruncation,
    batch_by_tokens,
    get_attention_implementation,
    supports_packed_attention,
)
from llmcompressor.modeling.restructures.moe.linearize import (
    MoELinearizationRestructure,
)
from llmcompressor.modifiers.utils.hooks import HooksMixin
from llmcompressor.pipelines.sequential.grouping import (
    log_partitions,
    plan_batch_tokens,
    plan_subgraph_memory,
)
from llmcompressor.pipelines.sequential.transformers_helpers import HFTracer
from llmcompressor.utils.helpers import calibration_forward_context

from .ast_helpers import append_autowrap_source_on_fail, autowrap_forwards

if TYPE_CHECKING:
    from torch.utils.data import DataLoader

    from llmcompressor.args.dataset_arguments import DatasetArguments
    from llmcompressor.modeling.restructures import RestructureHandler
    from llmcompressor.modifiers import Modifier

__all__ = ["trace_subgraphs", "Subgraph", "handle_sequential_oom"]

# Node.meta key listing modules which ran while HFTracer executed a node on meta
# tensors. Modules called inside wrapped functions (e.g. `embed_tokens` inside an
# autowrapped `forward`) never appear as `call_module` nodes, so this is the only
# record of which subgraph owns them (#3261)
INVOKED_SUBMODULES_META_KEY = "llmcompressor.invoked_submodules"


@dataclass
class Subgraph:
    """
    Dataclass specifying an executable subgraph of a model graph

    :param graph: subgraph of model graph
    :param input_names: argument names of the compiled forward function
    :param consumed_names: argument names which are not used by any subsequent subgraphs
        and can therefore be deleted from the intermediates cache
    """

    graph: Graph
    input_names: set[str]
    consumed_names: set[str]
    _code: PythonCode | None = None

    def _subgraph_module_dict(
        self, model: Module, recurse: bool = True
    ) -> dict[str, Module]:
        """
        Modules keyed by their qualified names, in graph order. Owned modules are
        `call_module` targets plus modules recorded by the tracer as having run inside
        a node (see `INVOKED_SUBMODULES_META_KEY`), optionally including their
        descendants. Names which do not exist in `model` raise.
        """
        modules: dict[str, Module] = {}
        seen_modules: set[Module] = set()

        targets = [root for node in self.graph.nodes for root in get_node_roots(node)]
        for target in targets:
            module = model.get_submodule(target)
            named_modules = module.named_modules() if recurse else [("", module)]

            for relative_name, submodule in named_modules:
                if submodule in seen_modules:
                    continue

                qualified_name = target
                if relative_name:
                    qualified_name = (
                        f"{target}.{relative_name}" if target else relative_name
                    )
                modules[qualified_name] = submodule
                seen_modules.add(submodule)

        return modules

    def forward(self, *args, **kwargs) -> dict[str, Any]:
        """
        Execute the operations within the subgraph

        :param \\*args: argument inputs to subgraph forward function
        :param \\**kwargs: keyword inputs to subgraph forward function
        :return keyword outputs of subgraph forward function (non-consumed variables):
        """
        if self._code is None:
            self._code = self.graph.python_code("self")
            exec(self._code.src, self._code.globals)

        forward_fn = self._code.globals.get("forward")

        with append_autowrap_source_on_fail():
            return forward_fn(*args, **kwargs)

    def _subgraph_module_names(self, model: Module, recurse: bool = True) -> list[str]:
        return list(self._subgraph_module_dict(model, recurse=recurse))

    def submodules(self, model: Module, recurse: bool = True) -> list[Module]:
        return list(self._subgraph_module_dict(model, recurse=recurse).values())

    def submodule_dict(self, model: Module, recurse: bool = True) -> dict[str, Module]:
        """Return subgraph modules keyed by their fully qualified model names."""
        return self._subgraph_module_dict(model, recurse=recurse)


def collect_subgraph_modules(
    model: Module, subgraphs: list[Subgraph], recurse: bool = True
) -> dict[str, Module]:
    """Return the union of all modules owned by the traced subgraphs."""
    modules: dict[str, Module] = {}
    for subgraph in subgraphs:
        modules.update(subgraph.submodule_dict(model, recurse=recurse))
    return modules


def find_modules_outside_subgraphs(
    model: Module, subgraphs: list[Subgraph], recurse: bool = True
) -> dict[str, Module]:
    """Return unowned modules, including the root when its forward is traced through.

    These modules need their direct state materialized outside the subgraph loop.
    """
    subgraph_modules = collect_subgraph_modules(model, subgraphs, recurse=recurse)
    return {
        name: module
        for name, module in model.named_modules()
        if name not in subgraph_modules
    }


def _create_whole_model_subgraph(input_names: set[str]) -> Subgraph:
    """Build an untraced subgraph for a model with consistent batch input names."""

    def _forward_whole_model(model: Module, inputs: dict[str, Any]):
        return model(**inputs)

    graph = Graph()
    root = graph.placeholder("self")
    inputs = graph.placeholder("**kwargs")
    output = graph.call_function(_forward_whole_model, args=(root, inputs))
    output.meta[INVOKED_SUBMODULES_META_KEY] = [""]
    graph.output(output)
    return Subgraph(graph=graph, input_names=input_names, consumed_names=set())


def compress_subgraph_modules(modules: dict[str, Module]) -> None:
    """Compress quantized modules owned by one subgraph."""
    quantized_modules = [
        module
        for module in dict.fromkeys(modules.values())
        if is_module_quantized(module)
        and module.quantization_status != QuantizationStatus.COMPRESSED
    ]
    if is_distributed():
        replace_module_parallel(
            quantized_modules, compress_module, desc="Compressing modules"
        )
    else:
        for module in tqdm(quantized_modules, desc="Compressing modules"):
            compress_module(module)


def find_modules_outside_graph(model: Module, graph: GraphModule) -> dict[str, Module]:
    """
    Return modules that no node of a traced graph calls. These are the same modules as
    `find_modules_outside_subgraphs` returns for any partition of the graph, so they
    can be found before the graph is partitioned
    """
    whole_graph = Subgraph(graph=graph.graph, input_names=set(), consumed_names=set())
    return find_modules_outside_subgraphs(model, [whole_graph])


def validate_subgraphs(
    model: Module,
    subgraphs: list[Subgraph],
    restructure_handler: "RestructureHandler",
) -> None:
    """Keep lazy MoE trees and fused observer groups within subgraph boundaries."""
    lazy_moes = [
        module
        for module, entry in restructure_handler.mapping.items()
        if any(
            isinstance(restructure, MoELinearizationRestructure)
            for restructure in entry["restructures"]
        )
    ]
    moe_owners = {
        module: experts for experts in lazy_moes for module in experts.modules()
    }
    for subgraph in subgraphs:
        modules = subgraph.submodule_dict(model)
        module_set = set(modules.values())
        for name, module in modules.items():
            experts = moe_owners.get(module)
            if experts is not None and experts not in module_set:
                raise ValueError(
                    "Sequential subgraphs split a lazily linearized experts block. "
                    "Set lazy_linearization=False to linearize upfront, or select "
                    "the entire experts block or an enclosing layer."
                )
            observer = getattr(module, "weight_observer", None)
            if observer is not None:
                observer.fusion_handler.validate_subgraph(module_set, name)


def _resolve_sequential_targets(
    model: PreTrainedModel, sequential_targets: list[str]
) -> set[Module]:
    """Combine requested targets with attention boundaries and remove nested ones."""
    orig_targets = {m for _, m in list(match_named_modules(model, sequential_targets))}

    # The root owns every module, including attention boundaries.
    if model in orig_targets:
        return {model}

    # Add attention modules as targets (we don't want to trace inside attention)
    attention_targets = {
        module for _, module in model.named_modules() if _is_attention_module(module)
    }
    targets = orig_targets | attention_targets

    target_names = {name: mod for name, mod in model.named_modules() if mod in targets}

    # Keep only the outermost target. The tracer treats it as a leaf, so nested
    # targets cannot appear as independent call_module nodes in the graph.
    outer_targets = {
        target
        for name, target in target_names.items()
        if not any(
            name.startswith(f"{other_name}.")  # if not a child of another
            for other_name in target_names.keys()
        )
    }

    if any(
        isinstance(module, torch.nn.Linear) for module in orig_targets - outer_targets
    ):  # detect linear being ignored in favor of another target
        logger.warning(
            "Some requested Linear targets are nested inside an outer sequential "
            "target and will not form separate subgraphs. This commonly happens due to"
            "attention blocks being added as targets to avoid tracing into them.  "
            "such Nested Linear modules are still calibrated and quantized as normal.",
            log_once=True,
        )

    return outer_targets


def trace_subgraphs(
    model: PreTrainedModel,
    sample_input: dict[str, Any],
    sequential_targets: list[str],
    ignore: list[str],
    targets_per_subgraph: int = 1,
    eager_attention: bool = False,
) -> list[Subgraph]:
    """
    Trace a model to produce subgraphs, where each sequential target belongs to exactly
    one subgraph and where executing each subgraph in order is equivalent to executing
    the original model

    :param model: model being traced
    :param sample_input: inputs whose values will change during execution but whose
        __len__, __bool__, and __contains__ values are assumed constant across batches
    :param sequential_targets: list of patterns matching sequential targets. Detected
        attention modules are also used as targets when not contained by a requested
        target.
    :param ignore: function and method names to skip during tracing
    :param targets_per_subgraph: number of targets to include per subgraph
    :param eager_attention: whether to force eager attention while tracing
    :return: a list of Subgraphs in order of execution
    """
    graph, targets = trace_graph(
        model, sample_input, sequential_targets, ignore, eager_attention
    )
    return partition_subgraphs(model, graph, targets, targets_per_subgraph)


def trace_graph(
    model: PreTrainedModel,
    sample_input: dict[str, Any],
    sequential_targets: list[str],
    ignore: list[str],
    eager_attention: bool = False,
) -> tuple[GraphModule, set[Module]]:
    """
    Trace a model into a graph in which each sequential target is a leaf node.
    Tracing is the expensive step, so the returned graph can be partitioned more than
    once, for example with different numbers of targets per subgraph

    :param model: model being traced
    :param sample_input: inputs whose values will change during execution but whose
        __len__, __bool__, and __contains__ values are assumed constant across batches
    :param sequential_targets: list of patterns matching sequential targets. Detected
        attention modules are also used as targets when not contained by a requested
        target.
    :param ignore: function and method names to skip during tracing
    :param eager_attention: whether to force eager attention while tracing
    :return: the traced graph and the set of sequential target modules
    """
    targets = _resolve_sequential_targets(model, sequential_targets)

    if targets == {model}:
        # FX traces the root's forward directly, without consulting is_leaf_module, so
        # the root is left untraced and `partition_subgraphs` keeps it as one subgraph
        whole_model = _create_whole_model_subgraph(set(sample_input))
        graph = GraphModule(model, whole_model.graph)
        graph.input_names = whole_model.input_names
        return graph, targets

    ancestors = get_sequential_ancestors(model, targets)

    # initialize arguments
    tracer = SequentialTracer(ancestors)
    concrete_args = populate_concrete_args(model, sample_input)

    with contextlib.ExitStack() as stack:
        # calibration context
        stack.enter_context(calibration_forward_context(model, eager_attention))
        stack.enter_context(HooksMixin.disable_hooks())

        # flags useful for tracing
        # Attention uses the model's configured implementation unless
        # `eager_attention` is enabled.
        stack.enter_context(patch_attr(torch.compiler, "_is_compiling_flag", True))
        stack.enter_context(patch_attr(torch.compiler, "_is_exporting_flag", True))

        # autowrap forwards
        stack.enter_context(autowrap_forwards(ancestors, ignore))

        # avoid bug where pytorch cannot handle wrapped root functions
        unwrapped = inspect.unwrap(model.forward).__get__(model)
        stack.enter_context(patch_attr(model, "forward", unwrapped))
        stack.enter_context(patch_attr(type(model), "forward", unwrapped.__func__))
        assert isinstance(model.forward, MethodType)
        assert isinstance(type(model).forward, FunctionType)

        # avoid device movement during tracing
        stack.enter_context(disable_onloading())

        with append_autowrap_source_on_fail():
            graph = GraphModule(
                model,
                tracer.trace(
                    model,
                    dummy_inputs=sample_input,
                    concrete_args=concrete_args,
                    complete_concrete_args_with_inputs_not_in_dummy_inputs=False,
                    # bug in trace throws an error for variadic
                    # args and kwargs in function signature
                ),
            )

    # copy metadata
    graph.config = model.config
    graph.class_for_deserialization = model.__class__
    graph.device = model.device

    # Modules with parameters which are neither ancestors nor owned by a subgraph were
    # not seen during tracing (e.g. a wrapped function failed to execute on meta).
    # Every partition of the graph owns the same modules, so this is checked here
    unowned = [
        name
        for name, module in find_modules_outside_graph(model, graph).items()
        if module not in ancestors and module._parameters
    ]
    if unowned:
        logger.warning(
            f"Modules {unowned} do not belong to any subgraph and will be kept "
            "onloaded for the whole calibration",
            log_once=True,
        )

    return graph, targets


def partition_subgraphs(
    model: Module,
    graph: GraphModule,
    targets: set[Module],
    targets_per_subgraph: int | str = 1,
    dataloader: "DataLoader | None" = None,
    modifiers: list["Modifier"] | None = None,
    dataset_args: "DatasetArguments | None" = None,
) -> list[Subgraph]:
    """
    Partition a traced graph into subgraphs, where each sequential target belongs to
    exactly one subgraph and where executing each subgraph in order is equivalent to
    executing the original model

    :param model: model which owns the produced Subgraphs
    :param graph: graph produced by `trace_graph`
    :param targets: sequential target modules produced by `trace_graph`
    :param targets_per_subgraph: number of targets to include per subgraph, or "auto"
        to group as many consecutive targets as fit in device memory
    :param dataloader: with "auto", the calibration data
    :param modifiers: with "auto", the modifiers which will calibrate the subgraphs
    :param dataset_args: with "auto", the arguments which set the memory budget
    :return: a list of Subgraphs in order of execution
    """
    if targets == {model}:
        # the root owns every module, see `trace_graph`
        return [
            Subgraph(
                graph=graph.graph, input_names=graph.input_names, consumed_names=set()
            )
        ]

    target_nodes = find_target_nodes(graph, targets)
    num_target_nodes = len(target_nodes)
    if num_target_nodes != len(targets):
        logger.warning(
            f"Expected {len(targets)} sequential targets in the traced graph, but "
            f"found {num_target_nodes}. This is likely due to having wrapped code "
            "which calls sequential targets"
        )

    node_memory, max_memory = None, None
    if targets_per_subgraph == "auto":
        if dataloader is None or modifiers is None or dataset_args is None:
            raise ValueError(
                'sequential_targets_per_subgraph="auto" requires the dataloader, '
                "modifiers and dataset arguments to estimate memory"
            )

        node_modules = {
            node: get_node_modules(model, node) for node in graph.graph.nodes
        }
        plan = plan_subgraph_memory(
            model, node_modules, dataloader, modifiers, dataset_args, targets
        )
        if plan is None:
            targets_per_subgraph = 1
        else:
            node_memory, max_memory = plan

    # As currently implemented, `topological_partition` generates an extra subgraph at
    # the beginning which does not contain a target. This adds a little more runtime,
    # and could be folded into the first subgraph in the future
    partitions = topological_partition(
        graph, targets, targets_per_subgraph, node_memory, max_memory
    )
    if node_memory is not None:
        log_partitions(partitions, target_nodes, node_memory, max_memory)

    subgraphs = partition_graph(model, partitions)
    trace_consumed_names(subgraphs)

    return subgraphs


def resize_batches(
    model: Module,
    graph: GraphModule,
    targets: set[Module],
    dataloader: "DataLoader",
    modifiers: list["Modifier"],
    dataset_args: "DatasetArguments",
) -> "DataLoader":
    """
    For `batch_size="auto"`, rebuild the calibration dataloader with batches of as
    many tokens as fit in device memory next to the largest subgraph (see
    `plan_batch_tokens`). Memory goes to the batch first: with
    `sequential_targets_per_subgraph="auto"`, subgraphs are planned afterwards from
    the resized batches, so the batch is sized for one target per subgraph

    :param model: model being calibrated
    :param graph: graph produced by `trace_graph`
    :param targets: sequential target modules produced by `trace_graph`
    :param dataloader: calibration data with batch size 1
    :param modifiers: modifiers which will calibrate the subgraphs
    :param dataset_args: arguments which set the memory budget
    :return: the rebuilt dataloader, or `dataloader` if batches cannot be sized
    """
    # a packed row costs attention memory quadratic in its length unless the
    # attention implementation skips the full mask, which the estimate assumes
    collator = getattr(dataloader, "collate_fn", None)
    if type(collator) not in (
        DataCollatorWithFlattening,
        DataCollatorWithPadding,
        DataCollatorWithTruncation,
    ):
        logger.warning(
            "Custom collator: keeping the original dataloader for automatic batching."
        )
        return dataloader
    packing = isinstance(collator, DataCollatorWithFlattening)
    implementation = get_attention_implementation(model)
    if packing and not supports_packed_attention(implementation):
        logger.warning(
            f'batch_size="auto" with data_collator="flatten" needs flex or flash '
            f"attention, since {implementation} attention builds the full attention "
            "mask of every packed row. Calibrating with batch_size=1"
        )
        return dataloader

    targets_per_subgraph = dataset_args.sequential_targets_per_subgraph
    if targets == {model}:
        partitions = [list(graph.graph.nodes)]
    else:
        partitions = topological_partition(
            graph,
            targets,
            1 if targets_per_subgraph == "auto" else targets_per_subgraph,
        )

    node_modules = {node: get_node_modules(model, node) for node in graph.graph.nodes}
    max_tokens = plan_batch_tokens(
        model, node_modules, partitions, dataloader, modifiers, dataset_args, targets
    )
    if max_tokens is None:
        return dataloader

    return batch_by_tokens(dataloader, max_tokens)


def get_node_roots(node: Node) -> list[str]:
    """
    :param node: node of a traced graph
    :return: names of the module a node calls and of the modules recorded as run
        inside it (see `INVOKED_SUBMODULES_META_KEY`), not including their descendants
    """
    roots = [node.target] if node.op == "call_module" else []
    return roots + list(node.meta.get(INVOKED_SUBMODULES_META_KEY, ()))


def get_node_modules(model: Module, node: Node) -> list[str]:
    """
    Get the modules a node onloads when its subgraph runs: its roots (see
    `get_node_roots`) and their submodules

    :param model: model which owns the graph
    :param node: node of the traced graph
    :return: module names
    """
    names = []
    for root in get_node_roots(node):
        for relative_name, _ in model.get_submodule(root).named_modules():
            names.append(f"{root}.{relative_name}" if relative_name else root)

    return names


class SequentialTracer(HFTracer):
    """
    Get a tracer specialized for the given model. The resulting tracer will not trace
    inside of sequential targets, nor any modules which are not call graph ancestors of
    sequential targets

    Modules which run while a node is executed on meta tensors (e.g. inside wrapped
    functions) are recorded on `node.meta[INVOKED_SUBMODULES_META_KEY]` so that
    `Subgraph.submodules` can attribute them to a subgraph

    :param ancestors: modules which are ancestors of sequential targets
    """

    def __init__(self, ancestors: set[Module]):
        self.ancestors = ancestors
        self._invoked: list[str] | None = None
        # nodes creating the `UserDict`s seen while tracing, keyed by id
        self._user_dict_nodes: dict[int, Node] = {}

        # skip any mask creation functions not already caught by the autowrapper
        super().__init__(autowrap_functions=_get_autowrap_functions())

    def create_proxy(self, kind, target, args, kwargs, *extra_args, **extra_kwargs):
        """
        Create a node and record the modules which run while HFTracer executes it on
        meta tensors, so `Subgraph.submodules` can see modules called inside wrapped
        functions. `call_module` nodes are skipped because they already own their
        descendants via `recurse`
        """
        outer, self._invoked = self._invoked, []
        try:
            proxy = super().create_proxy(
                kind, target, args, kwargs, *extra_args, **extra_kwargs
            )
            if self._invoked and kind != "call_module":
                proxy.node.meta[INVOKED_SUBMODULES_META_KEY] = list(
                    dict.fromkeys(self._invoked)
                )
            return proxy
        finally:
            self._invoked = outer

    def call_module(self, module: Module, forward, args, kwargs):
        """
        Record `module` if it is being executed on meta tensors by `create_proxy`
        (`_disable_call_module` is only set in that window). Names come from
        `submodule_paths` rather than `path_of_module`, which would insert modules
        constructed inside `forward` (e.g. `nn.Softmax`) as new root submodules
        """
        if getattr(self, "_disable_call_module", False):
            name = self.submodule_paths.get(module)
            if name is not None:
                self._invoked.append(name)
        return super().call_module(module, forward, args, kwargs)

    def create_arg(self, a: Any) -> Argument:
        # special extension allows models which depend on config values to be traced
        if isinstance(a, PretrainedConfig):
            kwargs = {k: self.create_arg(v) for k, v in a.to_dict().items()}
            return self.create_node("call_function", a.__class__, (), kwargs)

        # FX otherwise lowers ModelOutput to a plain dict, breaking attribute access
        # inside wrapped functions, including fields whose value defaults to None.
        elif isinstance(a, ModelOutput):
            kwargs = {k: self.create_arg(v) for k, v in a.items()}
            return self.create_node("call_function", a.__class__, (), kwargs)

        # special extension allows enums in the config values to be traced, such as
        # `quantization_status: <QuantizationStatus.COMPRESSED: 'compressed'>`
        elif isinstance(a, enum.Enum):
            return self.create_node("call_function", getattr, (a.__class__, a.name))

        # special extension for supporting `UserDict`s. Gemma4 creates one per forward
        # and passes it to every decoder layer, which share kv states through it
        # in place. Create it once with a node so that every layer gets the same
        # dict, rather than each layer getting its own empty literal
        elif isinstance(a, UserDict):
            if id(a) not in self._user_dict_nodes:
                node = self.create_node(
                    "call_function", a.__class__, (self.create_arg(dict(a)),), {}
                )
                self._user_dict_nodes[id(a)] = node
            return self._user_dict_nodes[id(a)]

        else:
            return super().create_arg(a)

    def is_leaf_module(self, module: Module, module_qualified_name: str) -> bool:
        # do not trace non-ancestors; trace sequential ancestors only
        return module not in self.ancestors


def populate_concrete_args(model: Module, sample_input: dict) -> dict:
    """
    Creates concrete args which, unlike the equivalent function provided by
    transformers.utils.fx, creates default values for variadic arguments, which are
    needed by some models.

    :param model: model being traced
    :param sample_input: values used to symbolically trace the model. All arguments
        to the model.forward function which are not in the sample_input are considered
        concrete args
    :return: dictionary mapping concrete argument names to their default values
    """
    sig = inspect.signature(model.forward)

    concrete_args = {}
    for parameter in sig.parameters.values():
        if parameter.name in sample_input:
            continue
        if parameter.kind == inspect._ParameterKind.VAR_POSITIONAL:
            value = list()
        elif parameter.kind == inspect._ParameterKind.VAR_KEYWORD:
            value = dict()
        elif parameter.name == "use_cache":
            value = False
        else:
            value = parameter.default

        concrete_args[parameter.name] = value

    return concrete_args


def find_target_nodes(graph: GraphModule, targets: set[Module]) -> set[Node]:
    """
    Find all nodes whose execution is equivalent to executing the target modules.
    Note that these nodes are guaranteed to be treated as leaf nodes by SequentialTracer

    :param graph: graph containing target nodes
    :param targets: modules whose nodes are being searched for
    :return: set of all nodes which call the target modules
    """
    return set(
        node
        for node in graph.graph.nodes
        if node.op == "call_module" and graph.get_submodule(node.target) in targets
    )


def topological_partition(
    graph: GraphModule,
    targets: set[Module],
    targets_per_subgraph: int | str = 1,
    node_memory: dict[Node, int] | None = None,
    max_memory: int | None = None,
) -> list[list[Node]]:
    """
    Partition the graph into partitions such that each `target` belongs to exactly one
    partition and executing each partition depends only on intermediate values produced
    by executing the partitions before it.

    :param graph: graph being partitioned
    :param targets: target modules which will be assigned to disjoint partitions
    :param targets_per_subgraph: number of targets to include per subgraph, or "auto"
        to fill each partition until its nodes' memory would exceed `max_memory`. A
        partition is only cut once it holds a target, so only the nodes before the
        first target or after the last one can end up in a partition without one
    :param node_memory: with "auto", the memory each node onloads and holds
    :param max_memory: with "auto", the memory available to each partition
    :return: list of partitions, where each partition is a list of nodes belonging to
        that partition
    """
    assert graph_is_well_formed(graph.graph)
    target_nodes = find_target_nodes(graph, targets)

    use_memory = targets_per_subgraph == "auto"
    if use_memory and (node_memory is None or max_memory is None):
        raise ValueError(
            'targets_per_subgraph="auto" requires node_memory and max_memory'
        )
    if not use_memory and targets_per_subgraph <= 0:
        raise ValueError(
            "targets_per_subgraph is required to be greater than or equal to one"
        )

    partitions: list[list[Node]] = [[]]
    node_to_partition: dict[Node, int] = {}
    remaining_indegrees = {
        node: sum(1 for inp in node.all_input_nodes if inp.op != "get_attr")
        for node in graph.graph.nodes
    }
    partition_index = 0  # global counter
    targets_seen = 0  # number of targets encountered so far
    partition_memory = 0  # memory of the partition being filled, with "auto"

    # start with graph input nodes,
    # but delay the `get_attr` nodes as long as possible
    queue = deque(
        node
        for node in graph.graph.nodes
        if remaining_indegrees[node] == 0 and node.op != "get_attr"
    )
    while len(queue) > 0:
        node = queue.popleft()

        is_target = node in target_nodes
        cost = node_memory.get(node, 0) if use_memory else 0

        # put all nodes prior to first target into separate subgraph
        is_head = is_target and partition_index == 0 and len(partitions[0]) > 0

        if use_memory:
            # finish creating subgraph when this node would not fit in memory, once
            # the subgraph holds a target. Nodes which onload nothing stay in the
            # subgraph of the node before them
            is_complete = (
                cost > 0 and targets_seen > 0 and partition_memory + cost > max_memory
            )
        else:
            # finish creating subgraph when number of targets has been seen
            is_complete = is_target and targets_seen >= targets_per_subgraph

        if is_head or is_complete:
            partition_index += 1
            partitions.append([])
            targets_seen = 0
            partition_memory = 0

        # assign to partition
        partitions[partition_index].append(node)
        node_to_partition[node] = partition_index
        partition_memory += cost

        # increment after assignment so is_complete fires after the target is placed
        if is_target:
            targets_seen += 1

        # recurse on last indegree only in order to guarantee that
        # the node is assigned to maximal partition
        for user in node.users:
            remaining_indegrees[user] -= 1
            if remaining_indegrees[user] == 0:
                queue.append(user)

    # an ideal implementation would involve implicitly consolidating partition indices
    # so that each node is assigned to the maximum partition possible (in order to delay
    # execution as long as possible), but saving these nodes for last covers the most
    # common and costly case (get_attr)
    for node in graph.graph.find_nodes(op="get_attr"):
        user_partitions = []
        for user in node.users:
            if user in node_to_partition:
                user_partitions.append(node_to_partition[user])

        # workaround
        if len(user_partitions):
            partition_index = min(user_partitions)
            partitions[partition_index].insert(0, node)
            node_to_partition[node] = partition_index

    return partitions


def partition_graph(model: Module, partitions: list[list[Node]]) -> list[Subgraph]:
    """
    Convert each partition into a Subgraph. Each Subgraph returns a dictionary mapping
    of output node names to their computed values. Note that the `consumed_names`
    attribute of each Subgraph remains empty, to be later populated by
    `trace_consumed_names`

    :param model: model which owns the produced Subgraphs
    :param partitions: list of partitions, where each partition is a list of nodes
        belonging to that partition
    :return: list of subgraphs in order of execution
    """
    subgraphs = []

    # create subgraphs
    for partition_nodes in partitions:
        partition_set = set(partition_nodes)

        # create a new graph for the partition
        graph = Graph(model)
        node_map = {}

        # add placeholders for inputs not in this subgraph. use set to deduplicate
        new_input_nodes = {
            input_node
            for node in partition_nodes
            for input_node in node.all_input_nodes
            if input_node not in partition_set and input_node.op
        }
        for input_node in new_input_nodes:
            node_map[input_node] = graph.placeholder(input_node.name)

        # add the nodes to subgraph
        for node in partition_nodes:
            node_map[node] = graph.node_copy(node, lambda n: node_map[n])

        # add an output node to collect all subgraph outputs into a dictionary
        if len(graph.find_nodes(op="output")) <= 0:
            output_dict = {
                node.name: node_map[node]
                for node in partition_nodes
                if any(user not in partition_set for user in node.users.keys())
            }
            graph.output(output_dict)

        # save the subgraph for this partition
        graph.lint()
        input_names = set(node.name for node in graph.nodes if node.op == "placeholder")
        subgraphs.append(
            Subgraph(
                graph=graph,
                input_names=input_names,
                consumed_names=set(),  # populated later
            )
        )

        assert graph_is_well_formed(graph)

    return subgraphs


def trace_consumed_names(subgraphs: list[Subgraph]):
    """
    Populate the `consumed_names` attribute of each Subgraph according to when inputs
    are last used in order to vacate the `intermediates` cache and save memory

    :param subgraphs: list of subgraphs with empty `consumed_names` attributes
    """
    # The first occurrence in reverse order is the final use in execution order.
    seen_names: set[str] = set()
    for subgraph in reversed(subgraphs):
        subgraph.consumed_names.update(subgraph.input_names - seen_names)
        seen_names.update(subgraph.input_names)


def graph_is_well_formed(graph: Graph) -> bool:
    """
    A graph is well formed if and only if
    `nodeA in NodeB.users <=> nodeB in Node.A.all_input_nodes`

    :param graph: graph being checked
    :return: True if the graph is well formed, False otherwise
    """
    for node in graph.nodes:
        for user in node.users:
            if node not in user.all_input_nodes:
                return False

        for input_node in node.all_input_nodes:
            if node not in input_node.users:
                return False

        if len(node.users) != len(set(node.users)) or len(node.all_input_nodes) != len(
            set(node.all_input_nodes)
        ):
            return False

    return True


def add_line_numbers(text: str) -> str:
    lines = text.splitlines()
    numbered_lines = [f"{i + 1} {line}" for i, line in enumerate(lines)]
    return "\n".join(numbered_lines)


def get_sequential_ancestors(model: Module, targets: set[Module]) -> set[Module]:
    """
    Find modules which are call graph ancestors of the given sequential targets

    :param model: model containing sequential targets
    :param targets: sequential targets to find ancestors of
    :return: call graph ancestors of sequential targets
    """
    ancestors = set()

    def is_ancestor(module: Module) -> bool:
        if module in ancestors or module in targets:
            return True

        # eagerly compute list in order to avoid early stopping and :. missing ancestors
        _is_ancestor = any([is_ancestor(child) for child in module.children()])
        if _is_ancestor:
            ancestors.add(module)

        return _is_ancestor

    is_ancestor(model)
    return ancestors


def _get_autowrap_functions() -> tuple[Callable[[Any], Any], ...]:
    try:
        from transformers.masking_utils import LAYER_PATTERN_TO_MASK_FUNCTION_MAPPING

        return tuple(LAYER_PATTERN_TO_MASK_FUNCTION_MAPPING.values())
    except ImportError:
        return tuple()


def handle_sequential_oom(func):
    """Catch ooms and suggest changing sequential targets"""

    @wraps(func)
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except torch.OutOfMemoryError as e:
            dataset_args = kwargs.get(
                "dataset_args", args[2] if len(args) > 2 else None
            )
            targets_per_subgraph = getattr(
                dataset_args, "sequential_targets_per_subgraph", None
            )
            if targets_per_subgraph == "auto":
                grouping_hint = (
                    "sequential_targets_per_subgraph='auto' estimates how many targets "
                    "fit in free memory; lowering `gpu_memory_utilization` leaves more "
                    "headroom for what the estimate misses. "
                )
            elif isinstance(targets_per_subgraph, int) and targets_per_subgraph > 1:
                grouping_hint = (
                    "sequential_targets_per_subgraph='auto' chooses as many targets "
                    "per subgraph as fit in free memory. "
                )
            else:
                # "auto" never puts fewer than one target in a subgraph, so it cannot
                # use less memory than one target per subgraph
                grouping_hint = ""

            if getattr(dataset_args, "batch_size", None) == "auto":
                grouping_hint += (
                    "batch_size='auto' estimates how many tokens per batch fit in "
                    "free memory; lowering `gpu_memory_utilization` makes batches "
                    "smaller. "
                )

            raise torch.OutOfMemoryError(
                "Sequential pipeline ran out of memory. "
                "Please consider choosing a smaller module for `sequential_targets`, "
                "ex. 'Linear' for dense models. "
                "For MoE models with untraceable attention, "
                "use the attention module and individual expert class instead, "
                "ex. sequential_targets=['AttentionClass', 'ExpertClass'] with "
                "sequential_targets_per_subgraph set to batch multiple experts per "
                "subgraph and reduce memory overhead. "
                f"{grouping_hint}Choosing a smaller "
                "calibration dataset can also help: reduce `max_seq_length` "
                "(when unset, calibration samples are not truncated, so a few "
                "long samples can dominate memory) or `num_calibration_samples` "
                "(memory scales with sample count for modifiers that cache "
                "activations, such as AWQ)."
            ) from e

    return wrapper
