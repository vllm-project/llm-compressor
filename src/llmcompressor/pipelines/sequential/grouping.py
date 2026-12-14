"""
Estimate the memory each node of a traced graph needs while its subgraph is calibrated,
so that `topological_partition` can group consecutive sequential targets into
subgraphs that fit in device memory
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist
from compressed_tensors.offload import disable_onloading
from compressed_tensors.offload.cache.base import OffloadCache
from compressed_tensors.offload.dist_utils import is_distributed
from loguru import logger
from torch.fx import Node
from torch.nn import Module
from torch.utils.data import IterableDataset

from llmcompressor.datasets.flattening import (
    DataCollatorWithFlattening,
    get_attention_implementation,
    supports_packed_attention,
)
from llmcompressor.utils.dev import get_main_device
from llmcompressor.utils.pytorch.module import get_no_split_params

if TYPE_CHECKING:
    from torch.utils.data import DataLoader

    from llmcompressor.args.dataset_arguments import DatasetArguments
    from llmcompressor.modifiers import Modifier

__all__ = ["plan_subgraph_memory", "plan_batch_tokens", "log_partitions"]

GiB = 1024**3

# bytes of activations per token per hidden unit of one batch, from peaks measured on
# Qwen3-8B decoder layers with SDPA at 2048 tokens: ~0.8 GiB at batch size 1
# (estimated 0.78 GiB) and 2.8-4.9 GiB at batch size 8 (estimated 6.25 GiB)
ACTIVATION_BYTES = 100

# config fields with the width of intermediates wider than the hidden states
INTERMEDIATE_SIZE_KEYS = (
    "intermediate_size",
    "moe_intermediate_size",
    "shared_expert_intermediate_size",
    "ffn_dim",
)

# module name -> (onloaded weight and held modifier bytes, modifier scratch bytes)
ModuleCosts = dict[str, tuple[int, int]]

# largest batch size, longest sequence, and number of tokens including padding
InputShapes = tuple[int, int, int]


@dataclass
class MemoryPlan:
    """
    Inputs shared by both memory estimates, measured once by `_measure_memory`

    :param device: device which subgraphs are onloaded to
    :param budget: bytes available to one subgraph, after the activations cached on the
        device are taken out and the smallest budget across ranks is chosen
    :param shapes: input shapes of the calibration data
    :param width: activation width per token (see `get_activation_width`)
    :param module_costs: map of module name to (weight and held, scratch) bytes
    :param largest_scratch: the most scratch any single module needs to compress
    """

    device: torch.device
    budget: int
    shapes: InputShapes
    width: int
    module_costs: ModuleCosts
    largest_scratch: int


def _measure_memory(
    model: Module,
    node_modules: dict[Node, list[str]],
    dataloader: "DataLoader",
    modifiers: list["Modifier"],
    dataset_args: "DatasetArguments",
    targets: set[Module] | None,
    label: str,
    fallback: str,
) -> MemoryPlan | None:
    """
    Measure the inputs both memory estimates share: the device budget (less the
    activations cached on it, reduced to the smallest across ranks), the input shapes
    and activation width, and the per-module costs. Returns None and logs `label` with
    `fallback` when any of these cannot be measured

    :param model: model being calibrated
    :param node_modules: map of each node to the names of the modules it onloads
    :param dataloader: calibration data
    :param modifiers: modifiers which will calibrate the subgraphs
    :param dataset_args: arguments which set the budget and where activations are cached
    :param targets: sequential target modules (see `get_activation_width`)
    :param label: the option being planned, named in warnings (e.g. `batch_size="auto"`)
    :param fallback: what happens when planning fails, named in warnings
    :return: the shared inputs, or None to fall back
    """
    device = get_main_device()
    if device.type == "cpu":
        logger.warning(f"{label} needs an accelerator to measure memory. {fallback}")
        return None

    # every rank must plan the same way, since modifiers communicate when each subgraph
    # is compressed, so ranks agree on the budget and shapes before estimating anything.
    # Whether activations are cached on a rank's device differs between ranks, so the
    # cache leaves each rank's budget before they agree on the smallest one
    budget = get_memory_budget(device, dataset_args.gpu_memory_utilization)
    shapes = get_input_shapes(dataloader)
    if budget is not None and shapes is not None:
        budget -= estimate_cached_activations(
            model, shapes, dataset_args, device, targets
        )
    if is_distributed():
        budget, shapes = reduce_across_ranks(budget, shapes, device)

    width = get_activation_width(model, targets)
    if budget is None or shapes is None or width is None:
        logger.warning(
            f"{label} needs to measure free memory, read `input_ids` from every batch "
            "of calibration data which can be read twice (not a streamed dataset), and "
            f"find a `hidden_size` in the model config. {fallback}"
        )
        return None

    names = {name for names in node_modules.values() for name in names}
    module_costs, unknown_modifiers = get_module_costs(
        model, names, modifiers, num_tokens=shapes[2]
    )
    if len(unknown_modifiers) > 0:
        logger.warning(
            f"{label} cannot account for the memory used by "
            f"{', '.join(sorted(unknown_modifiers))}. {fallback}"
        )
        return None

    largest_scratch = max((scratch for _, scratch in module_costs.values()), default=0)
    return MemoryPlan(device, budget, shapes, width, module_costs, largest_scratch)


def plan_subgraph_memory(
    model: Module,
    node_modules: dict[Node, list[str]],
    dataloader: "DataLoader",
    modifiers: list["Modifier"],
    dataset_args: "DatasetArguments",
    targets: set[Module] | None = None,
) -> tuple[dict[Node, int], int] | None:
    """
    Estimate the memory each node onloads and holds until its subgraph is compressed,
    and how much of it fits in a subgraph. Calibration activations cached on the
    device are taken out of the budget. Activations are freed before modules are
    compressed, so the larger of the activation estimate and the largest modifier
    scratch is reserved from the budget of every subgraph

    Called once persistent modules are onloaded, so the memory they use is already
    taken out of the budget

    :param model: model being calibrated
    :param node_modules: map of each node to the names of the modules it onloads
    :param dataloader: calibration data
    :param modifiers: modifiers which will calibrate the subgraphs
    :param dataset_args: arguments which set the budget and where activations are
        cached
    :param targets: sequential target modules, which set how wide the activations of
        a subgraph are (see `get_activation_width`)
    :return: map of node to bytes, and the bytes available to the nodes of a subgraph,
        or None to fall back to one target per subgraph
    """
    plan = _measure_memory(
        model,
        node_modules,
        dataloader,
        modifiers,
        dataset_args,
        targets,
        label='sequential_targets_per_subgraph="auto"',
        fallback="Falling back to one target per subgraph",
    )
    if plan is None:
        return None

    # activations are freed before modules are compressed, so a subgraph reserves the
    # larger of its activations and the most scratch any one module needs to compress
    activation_memory = estimate_activation_memory(model, plan.shapes, targets)
    assert activation_memory is not None  # shapes and width were measured
    reserved = max(activation_memory, plan.largest_scratch)
    max_memory = plan.budget - reserved
    if max_memory <= 0:
        logger.warning(
            f"No memory is left on {plan.device} for subgraphs within "
            f"gpu_memory_utilization={dataset_args.gpu_memory_utilization} (budget "
            f"{plan.budget / GiB:.2f} GiB, {reserved / GiB:.2f} GiB reserved for "
            "activations and compression). Falling back to one target per subgraph"
        )
        return None

    logger.info(
        f"Memory budget per subgraph {plan.budget / GiB:.2f} GiB "
        f"(gpu_memory_utilization={dataset_args.gpu_memory_utilization}), of which "
        f"{reserved / GiB:.2f} GiB is reserved for activations and compression"
    )
    node_memory = {
        node: sum(plan.module_costs[name][0] for name in set(names))
        for node, names in node_modules.items()
    }
    return node_memory, max_memory


def plan_batch_tokens(
    model: Module,
    node_modules: dict[Node, list[str]],
    partitions: list[list[Node]],
    dataloader: "DataLoader",
    modifiers: list["Modifier"],
    dataset_args: "DatasetArguments",
    targets: set[Module] | None = None,
) -> int | None:
    """
    Estimate how many tokens a calibration batch can hold, for `batch_size="auto"`. The
    largest subgraph's onloaded and held memory is taken out of the budget, and the rest
    goes to the activations of one batch, sized like `estimate_activation_memory`.
    Modules are compressed after activations are freed, so the largest modifier scratch
    only has to fit in the same space

    :param model: model being calibrated
    :param node_modules: map of each node to the names of the modules it onloads
    :param partitions: nodes of each subgraph, as calibration will group them
    :param dataloader: calibration data, read at batch size 1
    :param modifiers: modifiers which will calibrate the subgraphs
    :param dataset_args: arguments which set the budget and where activations are cached
    :param targets: sequential target modules, see `get_activation_width`
    :return: tokens per batch, counting padding, or None to calibrate with batch size 1
    """
    fallback = "Calibrating with batch_size=1"

    # a packed row costs attention memory quadratic in its length unless flex or flash
    # attention skips the full mask, which the token-linear estimate below assumes
    collator = getattr(dataloader, "collate_fn", None)
    if isinstance(collator, DataCollatorWithFlattening):
        implementation = get_attention_implementation(model)
        if not supports_packed_attention(implementation):
            logger.warning(
                'batch_size="auto" with data_collator="flatten" needs flex or flash '
                f"attention, since {implementation} attention builds the full "
                f"attention mask of every packed row. {fallback}"
            )
            return None

    if dataset_args.layerwise_decompression:
        logger.warning(
            'batch_size="auto" cannot estimate memory while weights are compressed '
            f"(layerwise_decompression=True). {fallback}"
        )
        return None

    plan = _measure_memory(
        model,
        node_modules,
        dataloader,
        modifiers,
        dataset_args,
        targets,
        label='batch_size="auto"',
        fallback=fallback,
    )
    if plan is None:
        return None

    # modules are compressed after activations are freed, so the batch's activations and
    # the most scratch any one module needs share the space left by the largest subgraph
    subgraph_memory = max(
        (
            sum(
                plan.module_costs[name][0]
                for name in {name for node in nodes for name in node_modules[node]}
            )
            for nodes in partitions
        ),
        default=0,
    )
    available = plan.budget - subgraph_memory
    max_tokens = available // (plan.width * ACTIVATION_BYTES)
    if available < plan.largest_scratch or max_tokens < plan.shapes[1]:
        logger.warning(
            f"Not enough memory on {plan.device} for a batch of the longest sample "
            f"within gpu_memory_utilization={dataset_args.gpu_memory_utilization} "
            f"(budget {plan.budget / GiB:.2f} GiB, largest subgraph "
            f"{subgraph_memory / GiB:.2f} GiB). {fallback}"
        )
        return None

    logger.info(
        f'batch_size="auto": up to {max_tokens} tokens per batch, from a budget of '
        f"{plan.budget / GiB:.2f} GiB (gpu_memory_utilization="
        f"{dataset_args.gpu_memory_utilization}) less {subgraph_memory / GiB:.2f} GiB "
        "for the largest subgraph"
    )
    return max_tokens


def reduce_across_ranks(
    budget: int | None, shapes: InputShapes | None, device: torch.device
) -> tuple[int | None, InputShapes | None]:
    """
    Agree on the inputs to the estimate across ranks, which hold different calibration
    data and may see different free memory: the smallest budget and the largest input
    shapes. Values which any rank could not measure become None on every rank

    :param budget: this rank's memory budget in bytes, or None
    :param shapes: this rank's input shapes, or None
    :param device: device used to communicate between ranks
    :return: budget and input shapes shared by all ranks
    """
    # shapes are negated so that a single MIN reduction serves every value
    values = torch.tensor(
        [budget is not None, shapes is not None, budget or 0]
        + [-value for value in shapes or (0, 0, 0)],
        dtype=torch.int64,
        device=device,
    )
    dist.all_reduce(values, op=dist.ReduceOp.MIN)

    has_budget, has_shapes, budget, *negated_shapes = values.tolist()
    return (
        budget if has_budget else None,
        tuple(-value for value in negated_shapes) if has_shapes else None,
    )


def log_partitions(
    partitions: list[list[Node]],
    target_nodes: set[Node],
    node_memory: dict[Node, int],
    max_memory: int,
):
    """
    Log the number of targets in each subgraph, and warn about subgraphs which need
    more memory than is available: a node which does not fit on its own, or a target
    which joins a costly node that started its subgraph

    :param partitions: partitions produced by `topological_partition`
    :param target_nodes: nodes which call sequential targets
    :param node_memory: map of node to bytes
    :param max_memory: bytes available to the nodes of a subgraph
    """
    sizes = [
        num_targets
        for partition in partitions
        if (num_targets := sum(node in target_nodes for node in partition)) > 0
    ]
    logger.info(
        f"Grouped {sum(sizes)} sequential targets into {len(sizes)} subgraphs of "
        f"sizes {sizes}"
    )

    # numbered from 1, like the subgraphs in the calibration progress bars
    oversized = [
        f"{index + 1} ({memory / GiB:.2f} GiB)"
        for index, partition in enumerate(partitions)
        if (memory := sum(node_memory.get(node, 0) for node in partition)) > max_memory
    ]
    if len(oversized) > 0:
        logger.warning(
            f"{len(oversized)} subgraphs need more than the {max_memory / GiB:.2f} GiB "
            "available to a subgraph, and may run out of memory: "
            f"{', '.join(oversized[:10])}"
        )


def get_module_costs(
    model: Module, names: set[str], modifiers: list["Modifier"], num_tokens: int
) -> tuple[ModuleCosts, set[str]]:
    """
    Get the memory each module onloads and holds until its subgraph is compressed, and
    the scratch memory needed to compress it, without onloading any weights

    :param model: model which owns the modules
    :param names: names of the modules to cost
    :param modifiers: modifiers which will calibrate the modules
    :param num_tokens: number of calibration tokens, including padding
    :return: map of module name to (weight and held, scratch) bytes, and the names of
        modifiers which could not estimate their memory
    """
    module_costs: ModuleCosts = {}
    unknown_modifiers: set[str] = set()
    with disable_onloading():
        for name in names:
            module = model.get_submodule(name)
            held, scratch = get_onload_bytes(module), 0
            for modifier in modifiers:
                estimate = modifier.estimate_sequential_memory(module, num_tokens)
                if estimate is None:
                    unknown_modifiers.add(type(modifier).__name__)
                    continue

                held += estimate[0]
                scratch = max(scratch, estimate[1])

            module_costs[name] = (held, scratch)

    return module_costs, unknown_modifiers


def get_onload_bytes(module: Module) -> int:
    """
    Get the device memory added by onloading a module's own parameters and buffers.
    Modules which are not offloaded, or are offloaded to their onload device, add
    nothing. Tied tensors count once per module, since each module is onloaded
    separately

    :param module: module whose tensors are counted (not including submodules)
    :return: number of bytes
    """
    parameters = module._parameters
    if not isinstance(parameters, OffloadCache):
        return 0
    if _is_same_device(parameters.offload_device, parameters.onload_device):
        return 0

    return sum(
        tensor.numel() * tensor.element_size()
        for cache in (module._parameters, module._buffers)
        for tensor in cache.offloaded_values.values()
        if tensor is not None
    )


def estimate_activation_memory(
    model: Module, shapes: InputShapes | None, targets: set[Module] | None = None
) -> int | None:
    """
    Estimate the activation memory of a subgraph as
    max_batch_size * max_seq_len * width * ACTIVATION_BYTES, since subgraphs run one
    batch at a time

    :param model: model being calibrated
    :param shapes: input shapes of the calibration data
    :param targets: sequential target modules, see `get_activation_width`
    :return: bytes, or None if there are no input shapes or the model config has no
        `hidden_size`
    """
    width = get_activation_width(model, targets)
    if shapes is None or width is None:
        return None

    max_batch_size, max_seq_len, _ = shapes
    return max_batch_size * max_seq_len * width * ACTIVATION_BYTES


def estimate_cached_activations(
    model: Module,
    shapes: InputShapes,
    dataset_args: "DatasetArguments",
    device: torch.device,
    targets: set[Module] | None = None,
) -> int:
    """
    Estimate the calibration activations which the pipeline caches on `device` between
    subgraphs: the activations of every token at the width of `get_activation_width`,
    kept twice when the sequential error is logged. Other cached values are not
    counted, such as position embeddings or attention masks

    :param model: model being calibrated
    :param shapes: input shapes of the calibration data
    :param dataset_args: arguments which set where activations are cached
    :param device: device which subgraphs are onloaded to
    :param targets: sequential target modules, see `get_activation_width`
    :return: bytes, or 0 if activations are cached on another device or the model
        config has no `hidden_size`
    """
    offload_device = torch.device(dataset_args.sequential_offload_device)
    width = get_activation_width(model, targets)
    if not _is_same_accelerator(offload_device, device) or width is None:
        return 0

    with disable_onloading():
        parameter = next(model.parameters(), None)
    value_bytes = 2 if parameter is None else parameter.element_size()
    copies = 2 if dataset_args.log_sequential_error else 1
    return copies * shapes[2] * width * value_bytes


def get_hidden_size(model: Module) -> int | None:
    """
    :param model: model being calibrated
    :return: the hidden size of the (text) model, or None if the config has none
    """
    hidden_size = getattr(_get_text_config(model), "hidden_size", None)
    return hidden_size if isinstance(hidden_size, int) else None


def get_activation_width(
    model: Module, targets: set[Module] | None = None
) -> int | None:
    """
    Get the width per token of the activations a subgraph holds. `ACTIVATION_BYTES`
    is measured for whole decoder layers, whose subgraphs start and end on the hidden
    states. Smaller targets can start or end a subgraph on a wider intermediate, so
    they are sized by the widest intermediate in the config instead

    :param model: model being calibrated
    :param targets: sequential target modules, or None if unknown
    :return: width, or None if the config has no `hidden_size`
    """
    hidden_size = get_hidden_size(model)
    if hidden_size is None:
        return None
    if targets is not None and _are_decoder_layers(model, targets):
        return hidden_size

    config = _get_text_config(model)
    widths = [hidden_size]
    for key in INTERMEDIATE_SIZE_KEYS:
        value = getattr(config, key, None)
        values = value if isinstance(value, (list, tuple)) else [value]
        widths.extend(width for width in values if isinstance(width, int))
    return max(widths)


def _are_decoder_layers(model: Module, targets: set[Module]) -> bool:
    """Whether every target is a decoder layer, as named by `_no_split_modules`"""
    # models which name no decoder layers, without `_no_split_modules` or with None
    # (the transformers default), are treated as having smaller targets
    try:
        no_split_modules = get_no_split_params(model)
    except (AttributeError, TypeError):
        return False

    # a list or set of class names, or a string when the model names none
    if isinstance(no_split_modules, str):
        return False
    return all(type(target).__name__ in no_split_modules for target in targets)


def _get_text_config(model: Module) -> Any:
    config = getattr(model, "config", None)
    if hasattr(config, "get_text_config"):
        config = config.get_text_config()
    return config


def get_input_shapes(dataloader: "DataLoader") -> InputShapes | None:
    """
    Read the shapes of the calibration batches with an extra pass over the
    dataloader, without running the model. Streamed (iterable) datasets are not read,
    since a second pass may yield other batches, or none

    :param dataloader: calibration data
    :return: largest batch size, longest sequence and number of tokens including
        padding of the batches' `input_ids`, or None if the dataset is streamed or a
        batch has no 2D `input_ids`
    """
    if isinstance(getattr(dataloader, "dataset", None), IterableDataset):
        return None

    max_batch_size, max_seq_len, num_tokens = 0, 0, 0

    # shuffling draws from the global random state, or from the dataloader's own
    # generator, on every pass. Both are restored afterwards, so that calibration
    # then reads these same batches in the same order
    generators = _get_dataloader_generators(dataloader)
    generator_states = [generator.get_state() for generator in generators]
    try:
        with torch.random.fork_rng(devices=[]):
            for batch in dataloader:
                input_ids = batch.get("input_ids") if hasattr(batch, "get") else None
                if not isinstance(input_ids, torch.Tensor) or input_ids.dim() != 2:
                    return None

                batch_size, seq_len = input_ids.shape
                max_batch_size = max(max_batch_size, batch_size)
                max_seq_len = max(max_seq_len, seq_len)
                num_tokens += batch_size * seq_len
    finally:
        for generator, state in zip(generators, generator_states):
            generator.set_state(state)

    return max_batch_size, max_seq_len, num_tokens


def _get_dataloader_generators(dataloader: "DataLoader") -> list[torch.Generator]:
    """Generators other than the global one which a dataloader draws from per pass"""
    sampler = getattr(dataloader, "sampler", None)
    batch_sampler = getattr(dataloader, "batch_sampler", None)
    candidates = [
        getattr(dataloader, "generator", None),
        getattr(sampler, "generator", None),
        getattr(getattr(batch_sampler, "sampler", None), "generator", None),
    ]
    unique = {id(g): g for g in candidates if isinstance(g, torch.Generator)}
    return list(unique.values())


def get_memory_budget(
    device: torch.device, gpu_memory_utilization: float
) -> int | None:
    """
    Get the device memory available to a subgraph: the fraction of total memory that
    calibration may use, less what is already in use by this or other processes

    :param device: device which subgraphs are onloaded to
    :param gpu_memory_utilization: fraction of the device's total memory that
        calibration may use
    :return: bytes, or None if memory cannot be measured
    """
    try:
        torch.accelerator.empty_cache()
        free_bytes, total_bytes = torch.accelerator.get_memory_info(device)
    except (RuntimeError, NotImplementedError):
        return None

    return int(free_bytes - (1 - gpu_memory_utilization) * total_bytes)


def _is_same_device(device: Any, other: Any) -> bool:
    try:
        return torch.device(device) == torch.device(other)
    except (RuntimeError, TypeError):
        return False


def _is_same_accelerator(device: torch.device, other: torch.device) -> bool:
    """Whether two devices are the same, where a device without an index (e.g.
    "cuda") is the current device of its type"""
    return device.type == other.type and (
        device.index is None or other.index is None or device.index == other.index
    )
