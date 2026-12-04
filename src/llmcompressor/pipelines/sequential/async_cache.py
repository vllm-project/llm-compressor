# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Connect the sequential writer to compressed-tensors' existing disk caches."""

from __future__ import annotations

from functools import wraps

import torch
from compressed_tensors.distributed import is_distributed
from compressed_tensors.offload import offload_module as ct_offload_module
from compressed_tensors.offload.cache import OffloadCache
from compressed_tensors.offload.cache.disk import DiskCache
from compressed_tensors.offload.cache.disk_utils import _evict
from compressed_tensors.offload.cache.dist_disk import DistributedDiskCache
from compressed_tensors.offload.utils import send_tensors

from llmcompressor.pipelines.sequential.async_writer import AsyncWriter


def detach_async_writer(model, writer):
    """Return ordinary disk caches to synchronous writes after the run closes."""
    for module in model.modules():
        for cache in (module._parameters, module._buffers):
            if getattr(cache, "async_writer", None) is writer:
                cache.async_writer = None


class AsyncDiskCache(DiskCache):
    """Keep CT's tensor handles and reads, delegating writes to the run's writer."""

    def __init__(self, *args, async_writer: AsyncWriter, module_name: str, **kwargs):
        super().__init__(*args, **kwargs)
        self.offload_dir.mkdir(parents=True, exist_ok=True)
        self.async_writer: AsyncWriter | None = async_writer
        self.module_name = module_name
        self.nonpersistent_names: set[str] = set()
        self._local_name: str | None = None

    @classmethod
    def from_mapping(cls, mapping, *args, nonpersistent_names=(), **kwargs):
        cache = cls(*args, **kwargs)
        cache.nonpersistent_names = set(nonpersistent_names)
        for name, tensor in mapping.items():
            cache._local_name = name
            cache.offloaded_values[name] = cache.offload(tensor)
        cache._local_name = None
        return cache

    def __setitem__(self, name, tensor):
        self._local_name = name
        try:
            super().__setitem__(name, tensor)
        finally:
            self._local_name = None

    def offload(self, tensor, offloaded=None):
        if tensor is None or tensor.is_meta or self.async_writer is None:
            return super().offload(tensor, offloaded)
        if offloaded is None:
            offloaded = send_tensors(tensor, device="meta")
        name = self._local_name
        full_name = (
            f"{self.module_name}.{name}".lstrip(".") if name is not None else None
        )
        path, key = self.async_writer.write_tensor(
            full_name,
            tensor,
            cache_path=self._get_ct_file_path(self.offload_dir, offloaded),
            persistent=name is not None and name not in self.nonpersistent_names,
        )
        self.index[offloaded] = {
            "safetensors_file": path,
            "weight_name": key,
            "dtype": str(tensor.dtype).removeprefix("torch."),
        }
        return offloaded

    def _wait(self, offloaded):
        if offloaded is not None and self.async_writer is not None:
            self.async_writer.wait(self.index[offloaded]["safetensors_file"])

    def stage(self, offloaded, pin_memory=False):
        self._wait(offloaded)
        return super().stage(offloaded, pin_memory=pin_memory)

    def onload(self, offloaded):
        if not self.is_staged:
            self._wait(offloaded)
        return super().onload(offloaded)

    def __delitem__(self, key):
        if not self.onloading_disabled:
            self._wait(self.offloaded_values[key])
        super().__delitem__(key)

    def update_offload(self, offloaded, data):
        self._wait(offloaded)
        info = self.index[offloaded]
        path = info["safetensors_file"]
        writer = self.async_writer
        if writer is not None and writer.is_checkpoint_path(path):
            _evict(path)
            writer.update_tensor(
                path,
                info["weight_name"],
                data.reshape_as(offloaded).to(dtype=getattr(torch, info["dtype"])),
            )
        else:
            super().update_offload(offloaded, data)


class AsyncDistributedDiskCache(DistributedDiskCache, AsyncDiskCache):
    """Reuse CT's source-rank metadata exchange and shared-file ownership."""

    @classmethod
    def from_mapping(cls, mapping, *args, **kwargs):
        return AsyncDiskCache.from_mapping.__func__(cls, mapping, *args, **kwargs)

    def offload_local(self, tensor):
        offloaded = AsyncDiskCache.offload(self, tensor)
        # CT accepts an indexed meta tensor without writing it again, then builds
        # the metadata used by its existing distributed broadcast implementation.
        return super().offload_local(offloaded)


def offload_module(module, *, async_writer=None, module_name="", **kwargs):
    """Install writer-backed disk caches, retaining CT dispatch for other devices."""
    if async_writer is None or str(kwargs.get("offload_device")) != "disk":
        return ct_offload_module(module, **kwargs)
    if isinstance(module._parameters, OffloadCache):
        raise ValueError("Attempted to offload a module twice")
    cache_cls = AsyncDistributedDiskCache if is_distributed() else AsyncDiskCache
    cache_kwargs = dict(kwargs, async_writer=async_writer, module_name=module_name)
    module._parameters = cache_cls.from_mapping(module._parameters, **cache_kwargs)
    module._buffers = cache_cls.from_mapping(
        module._buffers,
        nonpersistent_names=module._non_persistent_buffers_set,
        **cache_kwargs,
    )

    # Follow CT's dispatch wrapper contract so its staging/removal helpers can
    # manage these caches without knowing about the sequential writer.
    original_forward = module.forward.__func__
    module._original_forward_func = original_forward

    @wraps(original_forward)
    def forward(self, *args, **kwargs):
        if not OffloadCache.onloading_disabled and isinstance(
            self._parameters, OffloadCache
        ):
            device = self._parameters.onload_device
            args = send_tensors(args, device=device)
            kwargs = send_tensors(kwargs, device=device)
        return self._original_forward_func(self, *args, **kwargs)

    module.forward = forward.__get__(module)
    module.is_staged = False
    return module
