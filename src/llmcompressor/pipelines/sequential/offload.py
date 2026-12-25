# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Stage sources, materialize live targets, and offload calibrated modules.

These helpers operate on FQN-to-module dictionaries supplied by the pipelines.
They manage tensor residency; individual restructures manage model conversions.
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from typing import TYPE_CHECKING

import torch
from compressed_tensors.offload import (
    disable_offloading,
    get_cache_init_kwargs,
    offload_module,
)
from compressed_tensors.offload.cache import OffloadCache
from compressed_tensors.offload.cache.disk_utils import disk_load_context
from compressed_tensors.offload.module import (
    remove_module_offload,
    stage_module_offload,
)
from torch.nn import Module

from llmcompressor.modeling.restructures.base import transfer_module_state
from llmcompressor.modifiers.quantization.calibration import materialize_qparams

if TYPE_CHECKING:
    from llmcompressor.modeling.restructures import RestructureHandler
    from llmcompressor.pipelines.sequential.async_writer import AsyncWriter

__all__ = [
    "subgraph_stage_modules",
    "onload_and_restructure_modules",
    "subgraph_offload_modules",
]


def _source_modules(
    modules: dict[str, Module], restructure_handler: RestructureHandler
) -> dict[str, Module]:
    """Resolve each live module to its pending source, or itself after transfer."""
    sources = {}
    for name, module in modules.items():
        entry = restructure_handler.mapping.get(module)
        sources[name] = entry["source"] if entry is not None else module
    return sources


def subgraph_stage_modules(
    modules: dict[str, Module],
    restructure_handler: RestructureHandler,
    pin_memory: bool = False,
) -> None:
    """Stage original CT caches; completed subgraphs are never staged again."""
    with disk_load_context():
        for module in _source_modules(modules, restructure_handler).values():
            cache = module._parameters
            if isinstance(cache, OffloadCache) and not cache.is_staged:
                stage_module_offload(module, pin_memory=pin_memory)


def _submit_subgraph_staging(
    executor: ThreadPoolExecutor,
    modules: dict[str, Module],
    current_modules: dict[str, Module],
    restructure_handler: RestructureHandler,
    pin_memory: bool,
) -> tuple[dict[str, Module], Future] | None:
    """Prefetch only when both live modules and retained sources are disjoint."""
    if set(modules.values()) & set(current_modules.values()):
        return None
    sources = _source_modules(modules, restructure_handler)
    current_sources = _source_modules(current_modules, restructure_handler)
    if set(sources.values()) & set(current_sources.values()):
        return None

    future = executor.submit(
        subgraph_stage_modules,
        modules,
        restructure_handler,
        pin_memory=pin_memory,
    )
    return modules, future


def _retained_modules(
    modules_per_subgraph: list[dict[str, Module]],
) -> list[set[Module]]:
    """Modules of each subgraph that are also used by a later subgraph.

    Computed in one backward pass. Shared modules stay onloaded instead of
    being re-offloaded, so a later subgraph never reads a file the async
    writer has not written yet, and the staging worker never touches a live
    module out from under calibration. Shared modules are offloaded once,
    after their final subgraph.
    """
    retained: list[set[Module]] = [set() for _ in range(len(modules_per_subgraph))]
    later: set[Module] = set()
    for index in reversed(range(len(modules_per_subgraph))):
        own = set(modules_per_subgraph[index].values())
        retained[index] = own & later
        later |= own
    return retained


def _without_modules(
    modules: dict[str, Module], excluded: set[Module]
) -> dict[str, Module]:
    """Drop the excluded modules from the offload set."""
    if not excluded:
        return modules
    return {name: module for name, module in modules.items() if module not in excluded}


def onload_and_restructure_modules(
    modules: dict[str, Module],
    restructure_handler: RestructureHandler,
    device: torch.device,
) -> dict[str, dict]:
    """Onload sources, apply ordered conversions, and fill initialized live modules.

    ``modules`` includes the live descendants owned by the subgraph, as returned by
    ``Subgraph.submodule_dict``. Retained source trees can have a different structure.
    """
    pending = {
        module: restructure_handler.mapping[module]
        for module in modules.values()
        if module in restructure_handler.mapping
    }

    # 1. Onload the source modules, use offload cache implementation for shared tensors
    offload_kwargs = {}
    with disk_load_context(), disable_offloading():
        for name, source in _source_modules(modules, restructure_handler).items():
            if isinstance(source._parameters, OffloadCache):
                offload_kwargs[name] = get_cache_init_kwargs(source)
                # Read through the caches so shared sources reuse one onloaded tensor.
                parameters = dict(source._parameters)
                buffers = dict(source._buffers)
                remove_module_offload(source, onload_tensors=False)
                source._parameters = parameters
                source._buffers = buffers

    # 2. Apply registered restructures, which convert and transfer their weights.
    # Offset norm retains its source locally for restoration.
    for restructure in restructure_handler.restructures:
        selected = {
            target: entry
            for target, entry in pending.items()
            if restructure in entry["restructures"]
        }
        restructure.restructure_and_transfer_sources(selected, device, offload_kwargs)

    # 3. Transfer unchanged modules and remove all pending entries from the handler.
    for target, entry in pending.items():
        # Unchanged modules have no restructure hook to transfer their weights.
        if not entry["restructures"]:
            transfer_module_state(target, entry["source"])
            del entry["source"]
        del restructure_handler.mapping[target]

    # 4. qparams are initialized as meta and don't exist on source modules,
    # make these real
    for module in modules.values():
        materialize_qparams(module, device)
    return offload_kwargs


def _get_offload_kwargs(
    name: str, module: Module, offload_kwargs: dict[str, dict], default: dict | None
) -> dict:
    offload_name = name
    while offload_name not in offload_kwargs and offload_name:
        offload_name = offload_name.rpartition(".")[0]
    if offload_name in offload_kwargs:
        return offload_kwargs[offload_name].copy()
    settings = get_cache_init_kwargs(module)
    if default is not None:
        settings.update(default)
    return settings


def subgraph_offload_modules(
    modules: dict[str, Module],
    offload_kwargs: dict[str, dict],
    async_writer: AsyncWriter | None = None,
    default: dict | None = None,
) -> None:
    """Use the writer when provided; otherwise offload synchronously."""
    if async_writer is not None:
        _async_offload_modules(modules, offload_kwargs, async_writer, default)
    else:
        _sync_offload_modules(modules, offload_kwargs, default)


def _sync_offload_modules(
    modules: dict[str, Module],
    offload_kwargs: dict[str, dict],
    default: dict | None,
) -> None:
    for name, module in modules.items():
        offload_module(
            module, **_get_offload_kwargs(name, module, offload_kwargs, default)
        )


def _async_offload_modules(
    modules: dict[str, Module],
    offload_kwargs: dict[str, dict],
    async_writer: AsyncWriter,
    default: dict | None,
) -> None:
    """Hand final subgraph tensors to the pipeline's offloading or saving path."""
    for name, module in modules.items():
        if async_writer.streaming_save:
            async_writer.save(name, module)
        else:
            settings = _get_offload_kwargs(name, module, offload_kwargs, default)
            async_writer.offload(module, settings)
    if async_writer.streaming_save:
        async_writer.finish_subgraph()
