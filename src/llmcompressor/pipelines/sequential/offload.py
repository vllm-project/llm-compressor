# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Stage, onload, restructure, and offload modules owned by a calibration subgraph."""

from __future__ import annotations

import contextlib
from concurrent.futures import Future, ThreadPoolExecutor
from typing import TYPE_CHECKING

import torch
from compressed_tensors.offload import (
    disable_offloading,
    get_cache_init_kwargs,
)
from compressed_tensors.offload.cache import OffloadCache
from compressed_tensors.offload.cache.disk_utils import disk_load_context
from compressed_tensors.offload.module import (
    remove_module_offload,
    stage_module_offload,
)
from torch.nn import Module

from llmcompressor.modeling.module_restructure import transfer_module_state
from llmcompressor.modifiers.quantization.calibration import materialize_qparams
from llmcompressor.pipelines.sequential.async_cache import offload_module
from llmcompressor.pipelines.sequential.async_writer import AsyncWriter

if TYPE_CHECKING:
    from llmcompressor.pipelines.sequential.restructure import RestructureHandler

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
    async_writer: AsyncWriter | None = None,
    distributed_group=None,
) -> None:
    """Stage retained sources or previously materialized modules in CPU memory."""
    if distributed_group is not None:
        if async_writer is None:
            raise ValueError("Distributed staging requires a writer")
        async_writer.flush_distributed(distributed_group)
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
    async_writer: AsyncWriter | None = None,
    distributed_group=None,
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
        async_writer=async_writer,
        distributed_group=distributed_group,
    )
    return modules, future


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

    # 2. Apply restructures in order; the final restructure transfers the weights.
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


def subgraph_offload_modules(
    modules: dict[str, Module],
    offload_kwargs: dict[str, dict],
    default: dict | None = None,
    async_writer: AsyncWriter | None = None,
) -> None:
    """Offload exactly the supplied modules using saved or inherited settings.

    Modules without settings for themselves or an ancestor retain the device-based
    fallback, overridden by ``default`` when provided.
    """

    def get_offload_kwargs(name: str, module: Module) -> dict:
        offload_name = name
        while offload_name not in offload_kwargs and offload_name:
            offload_name = offload_name.rpartition(".")[0]

        if offload_name in offload_kwargs:
            module_kwargs = offload_kwargs[offload_name].copy()
        else:
            module_kwargs = get_cache_init_kwargs(module)
            if default is not None:
                module_kwargs.update(default)
        if async_writer is not None and async_writer.streaming_save:
            module_kwargs["offload_device"] = "disk"
            if module_kwargs.get("offload_dir") is None:
                output_dir = async_writer.output_dir
                assert output_dir is not None
                module_kwargs["offload_dir"] = output_dir.parent / (
                    f".{output_dir.name}-offload"
                )
        return module_kwargs

    batch = (
        async_writer.batch() if async_writer is not None else contextlib.nullcontext()
    )
    with batch:
        for name, module in modules.items():
            offload_module(
                module,
                async_writer=async_writer,
                module_name=name,
                **get_offload_kwargs(name, module),
            )
