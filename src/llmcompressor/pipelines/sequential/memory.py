"""
Memory planning for the sequential pipeline.

Subgraph grouping (`sequential_targets_per_subgraph="auto"`) and batch size
(`batch_size="auto"`) are planned against memory estimates:

- **held** memory (`_estimate_node_held_memory`): weights and modifier state a
  subgraph keeps alive, additive across the nodes of a partition
- **scratch** memory (`_estimate_node_scratch_memory`): transient activations,
  the max across the nodes of a partition. Measured by executing each module
  with meta tensors under a `TensorProfiler` (see `_profile_module_scratch`),
  which observes the same code with the same liveness semantics as a real
  forward pass but without allocating anything; modules which cannot execute on
  meta tensors fall back to analytic estimates (`_estimate_module_act_memory`)
- **residual stream** memory (`_estimate_residual_stream_memory`): the
  intermediates which survive from subgraph to subgraph
"""

import contextlib
import copy
import inspect
import io
import sys
import weakref
from typing import TYPE_CHECKING, Any

import psutil
import torch
import torch.nn.functional as F
from compressed_tensors.entrypoints.convert.memory import TensorProfiler
from compressed_tensors.offload import disable_onloading
from compressed_tensors.offload.utils import module_size
from compressed_tensors.quantization.lifecycle.initialize import _is_attention_module
from compressed_tensors.quantization.utils import is_module_quantized
from compressed_tensors.utils.binary_search import (
    SearchFailureError,
    max_binary_search,
)
from loguru import logger
from torch.fx import Node
from torch.nn import Module
from transformers import PreTrainedModel
from transformers.configuration_utils import PretrainedConfig

from llmcompressor.modeling.restructures.moe.linear_experts import LinearExperts2D
from llmcompressor.modifiers.utils.hooks import HooksMixin
from llmcompressor.observers.base import Observer
from llmcompressor.utils.dev import get_main_device
from llmcompressor.utils.transformers import get_embeddings

if TYPE_CHECKING:
    from llmcompressor.modifiers import Modifier


# Node.meta key listing modules which ran while HFTracer executed a node on meta
# tensors. Modules called inside wrapped functions (e.g. `embed_tokens` inside an
# autowrapped `forward`) never appear as `call_module` nodes, and parameters read
# inside wrapped functions never produce `get_attr` nodes, so this is the only
# record of which subgraph owns them (#3261)
INVOKED_SUBMODULES_META_KEY = "llmcompressor.invoked_submodules"


def _get_max_memory(gpu_memory_utilization: float) -> int:
    device = get_main_device()
    if device.type != "cpu":
        count = torch.accelerator.device_count()
        if device.index is not None and device.index >= count:
            # this rank has no dedicated device (ex. gloo-only distributed);
            # probe the default device rather than raising an invalid ordinal
            device = torch.device(device.type)
        memory = torch.accelerator.get_memory_info(device)[1]
    else:
        memory = psutil.virtual_memory().total

    return int(memory * gpu_memory_utilization)


def _estimate_node_held_memory(
    model: Module,
    node: Node,
    modifiers: list["Modifier"],
    num_tokens: int,
    required: bool = False,
) -> int:
    with disable_onloading():
        memory = 0
        for module_name, module in _get_node_roots(model, node, recurse=True).items():
            memory += module_size(module, recurse=False)
            for modifier in modifiers:
                try:
                    memory += modifier.estimate_sequential_memory(module, num_tokens)[0]
                except NotImplementedError:
                    # estimates are only required when planning subgraph sizes;
                    # without planning they only feed an advisory OOM warning
                    if required:
                        raise

        return memory


# scratch estimation by meta-device profiling
#
# analytic estimates (`_estimate_module_act_memory`) only count module *output*
# sizes, missing transient allocations which dominate real memory use (fp32
# upcasts in normalization layers, rotary-embedding promotion, SiLU
# intermediates, dtype casts back and forth). Instead, scratch is measured by
# executing each module with meta tensors under a `TensorProfiler`, which
# observes the same code with the same liveness semantics as a real forward
# pass but without allocating anything. Modules which cannot execute on meta
# tensors fall back to the analytic estimates
#
# profiles are keyed by module shape rather than module identity, so identical
# modules (ex. every decoder layer of a model) are profiled only once. Keyed
# weakly by model so the cache does not outlive it
_META_MODELS: "weakref.WeakKeyDictionary[Module, Module]" = weakref.WeakKeyDictionary()
_MODULE_NAMES: "weakref.WeakKeyDictionary[Module, dict[Module, str]]" = (
    weakref.WeakKeyDictionary()
)
_MODULE_PROFILES: "weakref.WeakKeyDictionary[Module, dict[tuple, int]]" = (
    weakref.WeakKeyDictionary()
)


def _get_meta_model(model: Module) -> Module:
    """
    A structurally identical model whose parameters and buffers live on the
    meta device, used to profile memory usage without allocating real memory.

    The sequential pipeline converts the model to meta before planning, in which
    case the model itself is returned. Otherwise a copy is created, which briefly
    doubles weight memory in exchange for leaving the real model untouched
    """
    parameters = list(model.parameters())
    if not parameters or all(
        parameter.device.type == "meta" for parameter in parameters
    ):
        return model

    if model not in _META_MODELS:
        meta_model = copy.deepcopy(model)
        meta_model.to_empty(device="meta")
        _META_MODELS[model] = meta_model

    return _META_MODELS[model]


def _get_module_names(model: Module) -> dict[Module, str]:
    """Mapping from module to its qualified name, cached per model"""
    if model not in _MODULE_NAMES:
        _MODULE_NAMES[model] = {m: name for name, m in model.named_modules()}
    return _MODULE_NAMES[model]


@contextlib.contextmanager
def _stubbed_sdpa():
    """
    While profiling on meta tensors, replace `scaled_dot_product_attention` with
    a stub returning a correctly-shaped output.

    No flash or memory-efficient kernel supports the meta device, so the op
    would otherwise fall back to the math implementation and materialize the
    full `[*, heads, tokens, tokens]` attention score matrix, overestimating
    attention memory. Real devices running sdpa use flash or memory-efficient
    kernels whose memory is O(tokens), matching the stub. Attention
    implementations which do not route through this op (ex. eager) are
    unaffected
    """
    real = F.scaled_dot_product_attention

    def stub(query, key, value, *args, **kwargs):
        return query.new_empty((*query.shape[:-1], value.shape[-1]))

    F.scaled_dot_product_attention = stub
    try:
        yield
    finally:
        F.scaled_dot_product_attention = real


def _meta_module_inputs(
    module: Module, num_tokens: int, config: PretrainedConfig
) -> dict[str, Any] | None:
    """
    Construct meta-tensor keyword arguments for a module's forward function.

    The residual stream is a `[batch, tokens, hidden]` activation in the model
    dtype; it is passed to the first parameter which can plausibly hold it (a
    positional parameter without a default, or any `hidden_state`-named
    parameter). `position_embeddings` match the dtype rotary embeddings return
    (the activation dtype; a mismatched dtype would add phantom cast
    allocations the real forward never makes), and `position_ids` are a
    `arange`. `attention_mask` is None, matching the ignorable all-ones masks
    created for full-attention calibration batches. Other parameters without
    defaults are None

    :return: keyword arguments, or None if the config does not describe a
        transformer-like model
    """
    if hasattr(config, "get_text_config"):
        text_config = config.get_text_config()
    else:
        text_config = config
    hidden_size = getattr(text_config, "hidden_size", None)
    if not isinstance(hidden_size, int) or hidden_size < 1:
        return None

    dtype: torch.dtype = config.dtype or torch.get_default_dtype()
    num_heads, _, head_dim, _ = _get_attention_config(config)
    if not isinstance(head_dim, int) or head_dim < 1:
        head_dim = max(hidden_size // max(num_heads, 1), 1)

    meta = torch.device("meta")

    def hidden() -> torch.Tensor:
        return torch.randn(1, num_tokens, hidden_size, dtype=dtype, device=meta)

    kwargs = {}
    filled_hidden = False
    for name, param in inspect.signature(module.forward).parameters.items():
        if param.kind in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        ):
            continue
        if "hidden_state" in name:
            kwargs[name] = hidden()
            filled_hidden = True
        elif "position_ids" in name:
            kwargs[name] = torch.arange(num_tokens, dtype=torch.int64, device=meta)
            kwargs[name] = kwargs[name].unsqueeze(0)
        elif "position_embeddings" in name:
            kwargs[name] = (
                torch.randn(1, num_tokens, head_dim, dtype=dtype, device=meta),
                torch.randn(1, num_tokens, head_dim, dtype=dtype, device=meta),
            )
        elif "mask" in name:
            kwargs[name] = None
        elif param.default is not inspect._empty:
            # keep the default
            continue
        elif not filled_hidden and param.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ):
            kwargs[name] = hidden()
            filled_hidden = True
        else:
            kwargs[name] = None

    return kwargs


# largest token count profiled directly; beyond this, profiles are taken at
# this reference count and scaled linearly (every allocation of a profiled
# forward is proportional to the token count). Eager attention is exempt: it
# materializes a `[*, heads, tokens, tokens]` score matrix, whose quadratic
# growth scaling cannot capture, so it falls back to analytic estimates instead
_PROFILE_TOKEN_CAP = 1 << 22


def _profile_module_scratch(
    model: Module, module: Module, num_tokens: int
) -> int | None:
    """
    Measure the peak activation memory of a single module forward pass by
    executing it with meta tensors under a `TensorProfiler`.

    Weight storages are pre-registered with the profiler, so tensors which ops
    expose from weights (ex. the `weight.t()` view feeding an `mm`) are not
    counted; module inputs are also constructed before profiling begins, so
    they are not counted either (the residual stream estimate covers them). The
    measurement is the scratch this module alone allocates

    :param model: model which owns the module
    :param module: module to profile
    :param num_tokens: number of tokens the residual stream holds
    :return: peak scratch bytes, or None if the module cannot be executed on
        meta tensors (ex. data-dependent control flow)
    """
    if not isinstance(num_tokens, int) or num_tokens < 1:
        # ex. partitioning with `batch_size="auto"` estimates zero tokens
        return 0

    attn_impl = getattr(model.config, "_attn_implementation", None)
    if num_tokens > _PROFILE_TOKEN_CAP:
        if attn_impl == "eager":
            # analytic estimates cover the quadratic score matrix
            return None
        # profile at the reference count and scale; see `_PROFILE_TOKEN_CAP`
        ref_tokens = _PROFILE_TOKEN_CAP
    else:
        ref_tokens = num_tokens

    with disable_onloading():
        signature = (
            tuple(tuple(param.shape) for param in module.parameters()),
            tuple(tuple(buffer.shape) for buffer in module.buffers()),
        )
    signature += (str(model.config.dtype), attn_impl)
    cache_key = (type(module), ref_tokens, *signature)

    profiles = _MODULE_PROFILES.setdefault(model, {})
    if cache_key in profiles:
        peak = profiles[cache_key]
    else:
        profiled = _run_module_profile(model, module, ref_tokens)
        if profiled is None:
            return None
        peak = profiled
        profiles[cache_key] = peak

    return int(peak * num_tokens / ref_tokens)


@contextlib.contextmanager
def _plain_forwards(model: Module):
    """
    Disable on-the-fly quantization/dequantization in quantized modules.

    Profiling executes real forwards of the model being planned, which may carry
    attached observers (calibration starts before subgraphs are planned). Inline
    QDQ would both accumulate statistics from meta tensors into real calibration
    state and measure fake-quant temporaries which modifier
    `estimate_sequential_memory` estimates are responsible for instead
    """
    quantized = [m for m in model.modules() if is_module_quantized(m)]
    restore = [(m, getattr(m, "quantization_enabled", True)) for m in quantized]
    try:
        for m in quantized:
            m.quantization_enabled = False
        yield
    finally:
        for m, enabled in restore:
            m.quantization_enabled = enabled


def _run_module_profile(model: Module, module: Module, num_tokens: int) -> int | None:
    """
    Execute a single module forward pass on meta tensors under a `TensorProfiler`
    and return its peak activation bytes, or None if the execution failed
    """
    name = _get_module_names(model).get(module)
    if name is None:
        return None

    meta_model = _get_meta_model(model)
    meta_module = meta_model.get_submodule(name)
    try:
        inputs = _meta_module_inputs(meta_module, num_tokens, model.config)
    except Exception:
        # ex. a [1, tokens, hidden] tensor of this size cannot be constructed
        return None
    if inputs is None:
        return None

    profiler = TensorProfiler(catch_exception=True)
    with (
        disable_onloading(),
        HooksMixin.disable_hooks(),
        _plain_forwards(meta_model),
        torch.no_grad(),
        _stubbed_sdpa(),
    ):
        # `catch_exception=True` prints caught tracebacks to stderr; the
        # warning below is the only notification we want
        with contextlib.redirect_stderr(io.StringIO()):
            with profiler:
                meta_module(**inputs)

    if profiler.exception is not None:
        logger.warning(
            f"Failed to profile {type(module).__name__} on meta tensors "
            f"({profiler.exception!r}); falling back to an analytic estimate",
            log_once=True,
        )
        return None

    return profiler.memory_peak.get(torch.device("meta"), 0)


def _get_output_embeddings(model: Module) -> set[Module]:
    """
    The output embedding module (ex. lm_head), which `disable_lm_head` replaces
    with a meta-output forward during calibration. Best effort: models without
    the transformers embedding API have none
    """
    output_embeddings = get_embeddings(model)[1]
    if isinstance(output_embeddings, Module):
        return {output_embeddings}
    return set()


def _estimate_module_scratch(
    model: Module,
    module: Module,
    num_tokens: int,
    config: PretrainedConfig,
    output_embeddings: set[Module],
    covered: set[Module],
) -> int:
    """
    Activation scratch of a single module, as part of a walk over a node's
    module tree. Modules whose subtree was already counted (ex. the projections
    inside a profiled attention module) must be excluded by the caller

    :param covered: modules whose scratch is already accounted for; updated in
        place with the modules this call accounts for
    :return: scratch bytes of this module
    """
    if module in output_embeddings:
        # `disable_lm_head` replaces the output embedding's forward with one
        # producing meta tensors during calibration, so its output (ex. the
        # `[tokens, vocab]` logits) is never materialized
        covered.update(module.modules())
        return 0

    if isinstance(module, Observer):
        # observers are attached as submodules of quantized modules, so they are
        # visited when a node's module tree is expanded; their memory is
        # estimated analytically by modifiers instead, and profiling one would
        # accumulate statistics from meta tensors into real calibration state
        covered.update(module.modules())
        return 0

    if isinstance(module, torch.nn.Embedding):
        # an embedding lookup's output size is exact analytically, and profiling
        # it would fail anyway (its forward requires integer indices)
        covered.update(module.modules())
        return _estimate_module_act_memory(module, num_tokens, config)

    # profile the module directly, containers of attention included: the sdpa
    # stub makes attention cheap to execute on meta tensors, and profiling the
    # container is more accurate than the sum of its parts, whose peaks do not
    # coincide
    profiled = _profile_module_scratch(model, module, num_tokens)
    if profiled is not None:
        covered.update(module.modules())
        return profiled

    # profiling failed; fall back to analytic estimates
    if _is_attention_module(module):
        # attention modules are atomic units: their projection descendants are
        # covered by the analytic attention estimate
        covered.update(module.modules())
        return _estimate_module_act_memory(module, num_tokens, config)

    if any(_is_attention_module(sub) for sub in module.modules()):
        # containers of attention (ex. a decoder layer) are decomposed: their
        # attention descendants are estimated as units and the remaining
        # descendants are handled individually
        return 0

    # leave descendants uncovered so each falls back to the analytic estimates
    # individually
    return _estimate_module_act_memory(module, num_tokens, config)


def _estimate_node_scratch_memory(
    model: PreTrainedModel,
    node: Node,
    modifiers: list["Modifier"],
    num_tokens: int,
    required: bool = False,
) -> int:
    # fmt: off
    config = model.config
    output_embeddings = _get_output_embeddings(model)

    with disable_onloading():
        memory = 0
        covered: set[Module] = set()

        for module_name, module in _get_node_roots(model, node, recurse=True).items():
            if module not in covered:
                memory += _estimate_module_scratch(
                    model, module, num_tokens, config, output_embeddings, covered
                )
            for modifier in modifiers:
                try:
                    memory += modifier.estimate_sequential_memory(module, num_tokens)[1]
                except NotImplementedError:
                    if required:
                        raise

        return memory


def _estimate_module_act_memory(
    module: Module, num_tokens: int, config: PretrainedConfig
) -> int:
    match module:
        case Module() if _is_attention_module(module):
            dtype: torch.dtype = config.dtype or torch.get_default_dtype()
            num_heads, num_kv_heads, head_dim, attn_impl = _get_attention_config(config)

            # q, k, v activations (ignore others for now)
            dsize = dtype.itemsize
            memory = num_tokens * head_dim * (num_heads + 2 * num_kv_heads) * dsize

            if attn_impl == "eager":
                # only eager attention materializes the score matrix (w/ fp32 upcast)
                # TODO: better estimates for padding and truncation collators
                # by passing batch_size and sequence length to this function
                memory += num_heads * num_tokens * num_tokens * torch.float32.itemsize
                logger.warning(
                    f'{config.model_type} uses "eager" attention, which will lead to '
                    "excessive memory use. Activation memory estimates are expected to "
                    'be pessimistic for data collators other than "flattening".',
                    log_once=True,
                )

            return memory

        case LinearExperts2D():
            with disable_onloading():
                itemsize = next(module.parameters()).dtype.itemsize

            width = module.intermediate_size * (2 if module.has_gate else 1)
            return num_tokens * width * itemsize

        case torch.nn.Linear():
            with disable_onloading():
                return num_tokens * module.out_features * module.weight.dtype.itemsize

        case torch.nn.Embedding():
            with disable_onloading():
                return num_tokens * module.embedding_dim * module.weight.dtype.itemsize

    return 0


def _get_attention_config(
    config: PretrainedConfig,
) -> tuple[int, int, int, str | None]:
    config = config.get_text_config()

    def _getattr(config, attr):
        # heterogeneous configs raise instead of returning a value for per-layer
        # attributes; treat those as missing and fall back to another attribute
        try:
            return getattr(config, attr, None)
        except Exception:
            return None

    num_heads = 1
    for attr in ("num_attention_heads", "num_heads"):
        if isinstance((value := _getattr(config, attr)), int):
            num_heads = value

    num_kv_heads = num_heads
    for attr in ("num_key_value_heads", "num_kv_heads"):
        if isinstance((value := _getattr(config, attr)), int):
            num_kv_heads = value

    head_dim = _getattr(config, "head_dim")
    if not isinstance(head_dim, int) or head_dim < 1:
        head_dim = _getattr(config, "hidden_size") or 0
        head_dim //= max(num_heads, 1)

    return num_heads, num_kv_heads, head_dim, config._attn_implementation


def _estimate_residual_stream_memory(model: PreTrainedModel, token_budget: int):
    max_hidden_size = 0
    dtype: torch.dtype = model.config.dtype or torch.get_default_dtype()
    configs: list[PretrainedConfig] = [model.config]

    while configs:
        config = configs.pop()

        for attr in ("hidden_size", "moe_latent_size", "hidden_dim"):
            value = getattr(config, attr, 0)
            if isinstance(value, int):
                max_hidden_size = max(max_hidden_size, value)

        for name in getattr(config, "sub_configs", {}):
            sub_config = getattr(config, name, None)
            if isinstance(sub_config, PretrainedConfig):
                configs.append(sub_config)

    return token_budget * max_hidden_size * dtype.itemsize


def _get_token_budget(
    model: PreTrainedModel,
    partitions: list[list[Node]],
    modifiers: list["Modifier"],
    max_memory: int,
):
    """
    Solves the dual problem of `_topological_partition`: holds partitions constant and
    chooses optimal batch size

    """
    # fmt: off

    def estimate_memory(token_budget: int) -> int:
        residual_stream_memory = _estimate_residual_stream_memory(model, token_budget)
        partitions_memory = 0

        for partition in partitions:
            partition_held_memory = 0
            partition_scratch_memory = 0

            for node in partition:
                node_held_memory = _estimate_node_held_memory(
                    model, node, modifiers, token_budget, required=True
                )
                node_scratch_memory = _estimate_node_scratch_memory(
                    model, node, modifiers, token_budget, required=True
                )

                partition_held_memory += node_held_memory
                partition_scratch_memory = max(partition_scratch_memory, node_scratch_memory)  # noqa: E501

            partition_memory = partition_held_memory + partition_scratch_memory
            partitions_memory = max(partitions_memory, partition_memory)

        return residual_stream_memory + partitions_memory

    def cond(memory_usage: int) -> bool:
        return memory_usage < max_memory

    try:
        token_budget = max_binary_search(estimate_memory, cond, start=1, end=sys.maxsize)[0]  # noqa: E501

    except SearchFailureError as e:
        raise torch.OutOfMemoryError(
            "Unable to fit model weights within the available memory budget "
            f"({max_memory} bytes). Consider choosing a smaller sequential target, "
            "decreasing `targets_per_subgraph`, or increasing `gpu_memory_utilization`."
        ) from e

    return token_budget


def _get_node_roots(
    model: torch.nn.Module, node: Node, recurse: bool = True
) -> dict[str, Module]:
    """Return modules called or whose parameters are used by this node."""
    # indirect calls
    roots = {
        name: model.get_submodule(name)
        for name in node.meta.get(INVOKED_SUBMODULES_META_KEY, ())
    }

    # direct calls
    if node.op == "call_module":
        roots[node.target] = model.get_submodule(node.target)

    # check if a node uses a parameter belonging to a traced (ancestor) module
    elif node.op == "get_attr" and "." in node.target:
        name, _, param = node.target.rpartition(".")
        try:
            module = model.get_submodule(name)
            if isinstance(getattr(module, param, None), torch.Tensor):
                roots[name] = module
        except AttributeError:
            return roots

    if recurse:
        # include descendants of each root, deduplicating modules shared between
        # roots; the first name encountered wins
        seen_modules: set[Module] = set()
        expanded_roots: dict[str, Module] = {}
        for root, module in roots.items():
            for name, submodule in module.named_modules(prefix=root):
                if submodule not in seen_modules:
                    expanded_roots[name] = submodule
                    seen_modules.add(submodule)
        roots = expanded_roots

    # TODO: In the future, we can potentially fold all three of these cases into
    # `INVOKED_SUBMODULES_META_KEY` only by modifying the `SequentialTracer``
    return roots
