import contextlib
import enum
import inspect
import sys
from collections import UserDict, deque
from collections.abc import Mapping
from dataclasses import dataclass
from functools import wraps
from types import FunctionType, MethodType
from typing import TYPE_CHECKING, Any, Callable, Literal

import torch
import torch.distributed as dist
from compressed_tensors.compressors import compress_module
from compressed_tensors.distributed import (
    get_source_rank,
    is_distributed,
    replace_module_parallel,
)
from compressed_tensors.offload import disable_onloading
from compressed_tensors.quantization import QuantizationStatus
from compressed_tensors.quantization.lifecycle.initialize import _is_attention_module
from compressed_tensors.quantization.utils import is_module_quantized
from compressed_tensors.utils import patch_attr
from compressed_tensors.utils.match import match_named_modules
from datasets import IterableDataset as _HfIterableDataset
from loguru import logger
from torch.fx import Graph, GraphModule, Node
from torch.fx.graph import PythonCode
from torch.fx.proxy import Argument
from torch.nn import Module
from torch.utils.data import DataLoader, IterableDataset
from tqdm import tqdm
from transformers import PreTrainedModel
from transformers.configuration_utils import PretrainedConfig
from transformers.utils import ModelOutput

from llmcompressor.modeling.restructures.moe.linearize import (
    MoELinearizationRestructure,
)
from llmcompressor.modifiers.utils.hooks import HooksMixin
from llmcompressor.pipelines.sequential.transformers_helpers import HFTracer
from llmcompressor.utils.dev import get_main_device
from llmcompressor.utils.helpers import (
    DisableQuantization,
    calibration_forward_context,
)

from . import memory
from .ast_helpers import append_autowrap_source_on_fail, autowrap_forwards
from .memory import INVOKED_SUBMODULES_META_KEY, _get_node_roots

if TYPE_CHECKING:
    from llmcompressor.modeling.restructures import RestructureHandler
    from llmcompressor.modifiers import Modifier

__all__ = ["trace_subgraphs", "Subgraph", "handle_sequential_oom"]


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
        `call_module` targets, modules recorded by the tracer as having run inside
        a node (see `INVOKED_SUBMODULES_META_KEY`), and modules whose parameters a
        node reads directly (see `_get_node_roots`), optionally including their
        descendants. Names which do not exist in `model` raise.
        """
        modules: dict[str, Module] = {}
        seen_modules: set[Module] = set()

        for node in self.graph.nodes:
            for name, module in _get_node_roots(model, node, recurse=recurse).items():
                if module in seen_modules:
                    continue
                modules[name] = module
                seen_modules.add(module)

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


def _find_modules_outside_subgraphs(
    model: Module, subgraphs: list[Subgraph]
) -> dict[str, Module]:
    """Return modules which are unowned and not an ancestor of an owned module.

    These modules are called by no subgraph node, so their direct state would never be
    materialized during the calibration loop. Ancestors of owned modules (the root, a
    `ModuleList`, ...) are excluded even when they carry parameters of their own: their
    forward is traced through, so their state is referenced in-place by the owning
    subgraph, and appending them would recurse into and re-own their owned descendants.
    """
    owned_modules = {
        module
        for subgraph in subgraphs
        for module in subgraph.submodule_dict(model, recurse=True).values()
    }
    owned_modules |= get_sequential_ancestors(model, owned_modules)

    return {
        name: module
        for name, module in model.named_modules()
        if module not in owned_modules
    }


def _create_whole_model_graph(model: Module) -> Subgraph:
    def _forward_whole_model(model: Module, inputs: dict[str, Any]):
        return model(**inputs)

    # TODO: resolve real names for placeholders
    graph = Graph()
    root = graph.placeholder("self")
    inputs = graph.placeholder("**kwargs")
    output = graph.call_function(_forward_whole_model, args=(root, inputs))
    output.meta[INVOKED_SUBMODULES_META_KEY] = [""]
    graph.output(output)

    return GraphModule(model, graph)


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
    # resolve as `list[str]`
    match sequential_targets:
        case None:
            sequential_targets = model._no_split_modules
            if not sequential_targets:
                logger.warning(
                    "No `_no_split_modules` attribute was found on model. This will "
                    "result in the entire model being onloaded. Please specify "
                    "`sequential_targets`."
                )
                sequential_targets = [""]

        case str():
            sequential_targets = [sequential_targets]

    # resolve as `list[Module]`
    return {m for _, m in list(match_named_modules(model, sequential_targets))}


def trace_subgraphs(
    model: PreTrainedModel,
    dataloader: DataLoader,
    sequential_targets: list[str],
    ignore: list[str],
    targets_per_subgraph: int | Literal["auto"],
    batch_size: int | Literal["auto"],
    modifiers: list["Modifier"],
    gpu_memory_utilization: float,
) -> tuple[list[Subgraph], int]:
    """
    Trace a model to produce subgraphs, where each sequential target belongs to exactly
    one subgraph and where executing each subgraph in order is equivalent to executing
    the original model

    :param model: model being traced
    :param dataloader: dataloader used for batch token counts and tracing
    :param sequential_targets: list of patterns matching sequential targets. Detected
        attention modules are also used as targets when not contained by a requested
        target.
    :param ignore: function and method names to skip during tracing
    :param targets_per_subgraph: number of targets to include per subgraph
    :return: a list of Subgraphs in order of execution
    """
    if targets_per_subgraph == "auto" and batch_size == "auto":
        raise ValueError(
            'Cannot compute both `targets_per_subgraph="auto"` and '
            '`batch_size="auto"`. Please fix at least one argument'
        )

    # memory planning profiles module forwards on meta tensors, which requires
    # the weights to be on the meta device as well. the sequential pipeline
    # guarantees this by converting the model before planning
    with disable_onloading():
        assert all(
            tensor.device.type == "meta"
            for tensor in model.state_dict().values()
            if isinstance(tensor, torch.Tensor)
        ), "Models must be traced and memory profiled on the meta device"

    # module storages change when the model is converted to meta again
    memory._clear_caches()
    max_memory = memory._get_max_memory(gpu_memory_utilization)
    token_budget = _get_max_tokens(dataloader) if batch_size != "auto" else "auto"
    sample_input = next(iter(dataloader))
    if is_distributed():
        max_memory, token_budget, sample_input = _sync_dataloader_info(
            max_memory, token_budget, sample_input
        )

    targets = _resolve_sequential_targets(model, sequential_targets)
    graph = _trace_graph(model, sample_input, targets, ignore)
    return _partition_subgraphs(
        model,
        graph,
        targets,
        targets_per_subgraph,
        token_budget,
        modifiers,
        max_memory,
    )


def _trace_graph(
    model: PreTrainedModel,
    sample_input: dict[str, Any],
    module_targets: set[Module],
    ignore: list[str],
) -> GraphModule:
    """
    Trace a model into a graph in which each sequential target is a leaf node.
    Tracing is the expensive step, so the returned graph can be partitioned more than
    once, for example with different numbers of targets per subgraph

    :param model: model being traced
    :param sample_input: inputs whose values will change during execution but whose
        __len__, __bool__, and __contains__ values are assumed constant across batches
    :param module_targets: list of modules to treat as targets when tracing. Any module
        which calls a target will be traced, any module not called by a target or not
        on a target's hotpath (ex. token embeddings) will not be traced
    :param ignore: function and method names to skip during tracing
    :return: the traced graph and the set of sequential target modules
    """
    if module_targets == {model}:
        # shortcut: used by basic pipeline; bypass tracing logic
        graph = _create_whole_model_graph(model)

        # subgraph inputs are the dataloader batch keys, not the graph's placeholders
        graph.input_names = set(sample_input)

        return graph

    ancestors = get_sequential_ancestors(model, module_targets)

    # initialize arguments
    tracer = SequentialTracer(ancestors)

    with contextlib.ExitStack() as stack:
        # calibration context
        stack.enter_context(calibration_forward_context(model))
        stack.enter_context(HooksMixin.disable_hooks())
        # trace the plain forwards, matching how subgraphs are executed
        stack.enter_context(DisableQuantization(model))

        # flags useful for tracing
        stack.enter_context(patch_attr(torch.compiler, "_is_compiling_flag", True))
        stack.enter_context(patch_attr(torch.compiler, "_is_exporting_flag", True))

        # autowrap forwards
        stack.enter_context(autowrap_forwards(ancestors, ignore))

        # avoid bug where pytorch cannot handle wrapped root functions. Inputs
        # which are passed through variadic kwargs (ex. `cu_seq_lens_q`) are given
        # explicit parameters, otherwise tracing would drop them
        unwrapped = inspect.unwrap(model.forward)
        unwrapped = getattr(unwrapped, "__func__", unwrapped)
        root_forward = _expose_variadic_kwargs(unwrapped, sample_input)
        stack.enter_context(patch_attr(model, "forward", root_forward.__get__(model)))
        stack.enter_context(patch_attr(type(model), "forward", root_forward))
        assert isinstance(model.forward, MethodType)
        assert isinstance(type(model).forward, FunctionType)
        concrete_args = populate_concrete_args(model, sample_input)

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

    return graph


def _partition_subgraphs(
    model: PreTrainedModel,
    graph: GraphModule,
    targets: set[Module],
    targets_per_subgraph: int | Literal["auto"],
    token_budget: int | Literal["auto"],
    modifiers: list["Modifier"],
    max_memory: int,
) -> tuple[list[Subgraph], int]:
    """
    Partition a traced graph into subgraphs, where each sequential target belongs to
    exactly one subgraph and where executing each subgraph in order is equivalent to
    executing the original model

    :param model: model which owns the produced Subgraphs
    :param graph: graph produced by `_trace_graph`
    :param targets: sequential target modules produced by `trace_graph`
    :param targets_per_subgraph: number of targets to include per subgraph, or "auto"
        to group as many consecutive targets as fit in device memory
    :param token_budget: number of tokens a subgraph processes, or "auto" to choose a
        batch size which fits in memory
    :param modifiers: modifiers which will calibrate the subgraphs
    :param gpu_memory_utilization: bytes of device memory available to use for subgraphs
    :return: a list of Subgraphs in order of execution and the token budget used
    """
    assert not (targets_per_subgraph == "auto" and token_budget == "auto")

    target_nodes = find_target_nodes(graph, targets)

    if targets == {model}:
        # the root owns every module, see `_trace_graph`; its graph is a single
        # subgraph whose inputs are the dataloader batch keys
        partitions = [list(graph.graph.nodes)]
        subgraphs = [
            Subgraph(
                graph=graph.graph,
                input_names=graph.input_names,
                consumed_names=set(),
            )
        ]
    else:
        partitions = _topological_partition(
            model,
            graph,
            target_nodes,
            targets_per_subgraph,
            token_budget,
            max_memory,
            modifiers,
        )
        subgraphs = _partition_graph(model, partitions)

    # use memory estimates to select a token budget
    if token_budget == "auto":
        token_budget = memory._get_token_budget(
            model, partitions, modifiers, max_memory
        )

    return subgraphs, token_budget


def _sync_dataloader_info(
    max_memory: int, token_budget: int | Literal["auto"], sample_input: dict
) -> tuple[int | Literal["auto"], dict]:
    # accelerator backends (ex. nccl) require accelerator tensors; gloo works
    # with CPU tensors and a rank may not have a dedicated accelerator
    needs_accelerator = dist.is_initialized() and dist.get_backend() != "gloo"
    device = get_main_device() if needs_accelerator else torch.device("cpu")
    _max_memory = torch.tensor(max_memory, device=device)
    dist.all_reduce(_max_memory, dist.ReduceOp.MIN)
    max_memory = _max_memory.item()

    if isinstance(token_budget, int):
        _token_budget = torch.tensor(token_budget, device=device)
        dist.all_reduce(_token_budget, dist.ReduceOp.MAX)
        token_budget = _token_budget.item()

    _sample_input = [sample_input]
    dist.broadcast_object_list(_sample_input, src=get_source_rank())
    sample_input = _sample_input[0]

    return max_memory, token_budget, sample_input


def _get_max_tokens(dataloader: DataLoader) -> int:
    dataset = getattr(dataloader, "dataset", None)
    if isinstance(dataset, (IterableDataset, _HfIterableDataset)):
        logger.warning("Cannot estimate max tokens for streaming dataset")
        return sys.maxsize

    max_tokens = 0
    for batch in dataloader:
        if isinstance(batch, (dict, UserDict, Mapping)):
            input_ids = batch.get("input_ids", None)
            if isinstance(input_ids, torch.Tensor):
                max_tokens = max(max_tokens, input_ids.numel())
            else:
                logger.warning(f"Cannot estimate max tokens from keys {batch.keys()}")
                return sys.maxsize

        else:
            logger.warning(f"Cannot estimate max tokens for batch type {type(batch)}")
            return sys.maxsize

    return max_tokens


class SequentialTracer(HFTracer):
    """
    Get a tracer specialized for the given model. The resulting tracer will not trace
    inside of sequential targets, nor any modules which are not call graph ancestors of
    sequential targets

    Modules which run while a node is executed on meta tensors (e.g. inside wrapped
    functions) are recorded on `node.meta[INVOKED_SUBMODULES_META_KEY]` so that
    `Subgraph.submodules` can attribute them to a subgraph. The same applies to
    modules whose parameters are read while a node executes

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
        Record `module` if it is being invoked by `create_proxy` with meta tensors
        (`_disable_call_module` is only set in that window). Names come from
        `submodule_paths` rather than `path_of_module`, which would insert modules
        constructed inside `forward` (e.g. `nn.Softmax`) as new root submodules
        """
        if getattr(self, "_disable_call_module", False):
            name = self.submodule_paths.get(module)
            if name is not None:
                self._invoked.append(name)
        return super().call_module(module, forward, args, kwargs)

    def getattr(self, attr: str, attr_val: Any, parameter_proxy_cache: dict[str, Any]):
        """
        Record the module owning `attr_val` if it is a parameter being read by
        `create_proxy` on meta tensors (`_disable_module_getattr` is only set in that
        window). Mirrors the logic of `call_module`: parameters read inside wrapped
        functions never produce `get_attr` nodes, so this is the only record of the
        subgraph which must own their module

        `_parameter_to_name` is built on demand, since `_module_getattr` returns early
        while disabled and so never builds it itself. Root-level parameters are
        skipped: naming their module would record `""`, which claims the whole model
        (see `_create_whole_model_graph`)
        """
        ret = super().getattr(attr, attr_val, parameter_proxy_cache)
        if getattr(self, "_disable_module_getattr", False) and isinstance(
            attr_val, torch.nn.Parameter
        ):
            if self._parameter_to_name is None:
                self._parameter_to_name = {
                    parameter: name for name, parameter in self.root.named_parameters()
                }
            parameter_name = self._parameter_to_name.get(attr_val)
            if parameter_name is not None:
                module_name = parameter_name.rpartition(".")[0]
                if module_name:
                    self._invoked.append(module_name)

        return ret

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
        # do not trace attention; attention is complicated and unstable
        # do not trace non-ancestors; only trace enough to separate targets
        return _is_attention_module(module) or module not in self.ancestors


def _expose_variadic_kwargs(forward: FunctionType, sample_input: dict) -> FunctionType:
    """
    Wrap an unbound forward function so that sample inputs which would be consumed by
    its variadic keyword arguments become explicit keyword parameters. Tracing
    replaces variadic kwargs with an empty dict, which would silently drop inputs such
    as `cu_seq_lens_q`

    :param forward: unbound forward function of the root module
    :param sample_input: inputs which will be passed to the traced model
    :return: `forward` if no inputs are variadic, otherwise a wrapping function
    """
    sig = inspect.signature(forward)
    params = list(sig.parameters.values())
    if not any(param.kind == inspect.Parameter.VAR_KEYWORD for param in params):
        return forward
    extra = [name for name in sample_input if name not in sig.parameters]
    if len(extra) <= 0:
        return forward

    # fx creates placeholders from the code object, so the signature must be real
    named = [
        param
        for param in params
        if param.kind
        not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
    ]
    defaults = {f"_default_{param.name}": param.default for param in named}
    signature = ", ".join(
        [named[0].name]
        + [
            param.name
            if param.default is inspect.Parameter.empty
            else f"{param.name}=_default_{param.name}"
            for param in named[1:]
        ]
        + [f"{name}=None" for name in extra]
    )
    call = ", ".join(
        [named[0].name]
        + [f"{param.name}={param.name}" for param in named[1:]]
        + [f"{name}={name}" for name in extra]
    )
    namespace = {"_forward": forward, **defaults}
    exec(f"def forward({signature}):\n    return _forward({call})\n", namespace)
    return namespace["forward"]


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


def _topological_partition(
    model: PreTrainedModel,
    graph: GraphModule,
    target_nodes: set[Node],
    targets_per_subgraph: int | Literal["auto"],
    token_budget: int | Literal["auto"],
    max_memory: int,
    modifiers: list["Modifier"],
) -> list[list[Node]]:
    """
    Partition the graph into partitions such that each `target` belongs to exactly one
    partition and executing each partition depends only on intermediate values produced
    by executing the partitions before it.

    When accounting for memory constraints, assume that each subgraph carries a
    residual stream and that weight memory is additive, while activation memory
    is the `max` of the activation memory consumed by submodule calls.

    :param model: model which owns `graph`, used to resolve the modules nodes
        reference when estimating memory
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
    # fmt: off
    assert graph_is_well_formed(graph.graph)
    assert not (targets_per_subgraph == "auto" and token_budget == "auto")

    partitions: list[list[Node]] = [[]]
    node_to_partition: dict[Node, int] = {}
    remaining_indegrees = {
        node: sum(1 for inp in node.all_input_nodes if inp.op != "get_attr")
        for node in graph.graph.nodes
    }

    # if using targets_per_subgraph="auto", then place without considering subgraphs
    if targets_per_subgraph == "auto":
        use_memory = True
        targets_per_subgraph = sys.maxsize
    else:
        use_memory = False

    # if using batch_size="auto", then place without considering activations
    if token_budget == "auto":
        token_budget = 0

    # partition counters
    partition_index = 0  # global counter
    targets_seen = 0  # number of targets encountered so far
    partition_held_memory = 0  # weights, additive
    partition_scratch_memory = 0  # activations, maximal
    residual_stream_memory = memory._estimate_residual_stream_memory(
        model, token_budget
    )

    # start with graph input nodes,
    # but delay the `get_attr` nodes as long as possible
    queue = deque(
        node
        for node in graph.graph.nodes
        if remaining_indegrees[node] == 0 and node.op != "get_attr"
    )
    while len(queue) > 0:
        node: Node = queue.popleft()

        is_target = node in target_nodes
        node_held_memory = memory._estimate_node_held_memory(
            model, node, modifiers, token_budget, required=use_memory
        )
        node_scratch_memory = memory._estimate_node_scratch_memory(
            model, node, modifiers, token_budget, required=use_memory
        )

        # put all nodes prior to first target into separate subgraph
        is_head = is_target and partition_index == 0 and len(partitions[0]) > 0

        # finish creating subgraph when number of targets has been seen
        is_targets_full = is_target and targets_seen >= targets_per_subgraph

        # or if adding this node would cause the subgraph to not fit in memory
        _partition_held_memory = partition_held_memory + node_held_memory
        _partition_scratch_memory = max(partition_scratch_memory, node_scratch_memory)
        _partition_total_memory = (_partition_held_memory + _partition_scratch_memory + residual_stream_memory)  # noqa: E501
        is_memory_full = _partition_total_memory > max_memory

        # start new partition if conditions are met
        if is_head or is_targets_full or (use_memory and is_memory_full):
            if use_memory and is_memory_full and targets_seen <= 0:
                logger.warning(
                    f"The amount of max memory {(max_memory / 1e9):.2f} Gb"
                    f"is too small and will result in subgraph {partition_index} not "
                    "containing any sequential targets. Please consider "
                    "Increasing the amount of available vram"
                )

            partition_index += 1
            partitions.append([])
            targets_seen = 0
            partition_held_memory = 0
            partition_scratch_memory = 0
        elif not use_memory and is_memory_full:
            logger.warning(
                f"Using targets_per_subgraph={targets_per_subgraph} "
                "is estimated to result in OOM. Consider using fewer targets "
                "per subgraph or using a smaller sequential target",
                log_once=True
            )

        # assign to partition
        partitions[partition_index].append(node)
        node_to_partition[node] = partition_index
        partition_held_memory = partition_held_memory + node_held_memory
        partition_scratch_memory = max(partition_scratch_memory, node_scratch_memory)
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


def _partition_graph(model: Module, partitions: list[list[Node]]) -> list[Subgraph]:
    """
    Convert each partition into a Subgraph. Each Subgraph returns a dictionary mapping
    of output node names to their computed values. Note that the `consumed_names`
    attribute of each Subgraph remains empty, to be later populated by
    `_trace_consumed_names`

    :param model: model which owns the produced Subgraphs
    :param partitions: list of partitions, where each partition is a list of nodes
        belonging to that partition
    :return: list of subgraphs in order of execution
    """
    subgraphs: list[Subgraph] = []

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

    # populate `consumed_names` for offload memory efficiency
    _trace_consumed_names(subgraphs)

    # append unowned modules to the first subgraph
    unowned_modules = list(_find_modules_outside_subgraphs(model, subgraphs))
    if unowned_modules:
        assert len(subgraphs) > 0, "Model must have at least one subgraph"
        logger.warning(
            f"Found {len(unowned_modules)} module(s) not owned by any subgraph. "
            "Appending them to subgraph 0 so that their state is materialized"
        )
        for name in unowned_modules:
            subgraphs[0].graph.create_node("call_module", target=name)

    return subgraphs


def _trace_consumed_names(subgraphs: list[Subgraph]):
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
