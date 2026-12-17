# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Pipeline-owned background writes for ordinary CT offload files."""

from __future__ import annotations

from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import torch
import torch.distributed as dist
from compressed_tensors.distributed import is_distributed, is_source_process
from compressed_tensors.offload import offload_module
from compressed_tensors.offload.cache import DiskCache
from compressed_tensors.offload.utils import send_tensors
from safetensors.torch import save_file


class AsyncWriter:
    """Own CPU snapshots and disk writes for one sequential pipeline call.

    D2H copies and CPU offloading finish on the calling thread. The worker writes
    immutable CPU snapshots to CT cache files. Closing the writer finishes the
    files before later callbacks or pipelines read the ordinary offload caches.

    :param max_pending_bytes: Maximum snapshot bytes being written or queued.
        A module larger than the limit is allowed when no writes are pending.
    """

    def __init__(self, max_pending_bytes: int = 1024**3):
        if max_pending_bytes < 1:
            raise ValueError("max_pending_bytes must be at least 1")
        self.is_source = is_source_process()

        self._executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="llmc-writer"
        )
        self._pending: deque[tuple[Future, int]] = deque()
        self._pending_bytes = 0
        self._max_pending_bytes = max_pending_bytes
        self._error: Exception | None = None
        self.closed = False

    def _wait(self) -> None:
        future, size = self._pending.popleft()
        try:
            future.result()
        except Exception as error:
            self._error = self._error or error
        finally:
            self._pending_bytes -= size
        # Other ranks must reach the pipeline's completion collective too.
        if self._error is not None and not is_distributed():
            raise RuntimeError("Asynchronous offload failed") from self._error

    def _wait_for_capacity(self, size: int) -> None:
        """Wait for room before allocating another module's snapshots."""
        while self._pending and self._pending_bytes + size > self._max_pending_bytes:
            self._wait()

    @staticmethod
    def _snapshot(tensor: torch.Tensor) -> torch.Tensor:
        """Finish D2H before returning an independent snapshot for the worker."""
        return tensor.detach().to(device="cpu", copy=True).contiguous()

    def offload(self, module: torch.nn.Module, settings: dict) -> None:
        """Offload direct parameters and buffers into ordinary CT caches.

        CT handles CPU offloading synchronously, including shared-memory setup
        across ranks. For disk, take synchronous CPU snapshots and queue only the
        file writes. Cache installation and metadata exchange stay on this thread.

        Flush or close before reading disk-backed caches.
        """
        destination = str(settings["offload_device"])
        if destination != "disk":
            offload_module(module, **settings)
            return
        size = 0
        if self.is_source:
            # Count each occurrence: even aliases get separate CPU snapshots.
            size = sum(
                tensor.numel() * tensor.element_size()
                for mapping in (module._parameters, module._buffers)
                for tensor in mapping.values()
                if tensor is not None
            )
            if size:
                self._wait_for_capacity(size)
        directory = Path(settings["offload_dir"])
        directory.mkdir(parents=True, exist_ok=True)
        tensors_to_offload = []

        for storage in ("_parameters", "_buffers"):
            mapping = getattr(module, storage)
            for name, tensor in list(mapping.items()):
                if tensor is None:
                    continue
                if not self.is_source:
                    # CT rebuilds these placeholders from the source's metadata
                    # when offload_module installs the distributed caches below.
                    mapping[name] = send_tensors(tensor, device="meta")
                    continue

                snapshot = self._snapshot(tensor)
                # Register the final file location so DiskCache accepts the meta
                # handle without writing data on this thread.
                handle = send_tensors(tensor, device="meta")
                path = Path(DiskCache._get_ct_file_path(directory, handle))
                # Keep the snapshot until the worker writes it.
                tensors_to_offload.append((path, {"weight": snapshot}))

                # update cache info
                DiskCache.index[handle] = {
                    "safetensors_file": str(path),
                    "weight_name": "weight",
                    "dtype": str(tensor.dtype).removeprefix("torch."),
                }
                mapping[name] = handle

        # Start writing while the caller continues offloading the subgraph.
        if tensors_to_offload:
            future = self._executor.submit(self._write_offloads, tensors_to_offload)
            self._pending.append((future, size))
            self._pending_bytes += size

        # Install normal DiskCache instances and exchange their metadata across
        # ranks. The worker writes the CPU snapshots to the registered files.
        offload_module(module, **settings)

    @staticmethod
    @torch.no_grad()
    def _write_offloads(tensors_to_offload) -> None:
        for path, tensors in tensors_to_offload:
            save_file(tensors, path, metadata={"format": "pt"})

    def flush(self) -> None:
        """Finish queued writes before callbacks read offload caches."""
        while self._pending:
            self._wait()
        message = str(self._error) if self._error is not None else None
        if is_distributed():
            errors = [None] * dist.get_world_size()
            dist.all_gather_object(errors, message)
            message = next((error for error in errors if error is not None), None)
        if message is not None:
            raise RuntimeError(
                f"Asynchronous offload failed: {message}"
            ) from self._error

    def close(self) -> None:
        """Finish file writes before any later pipeline reads."""
        if self.closed:
            return
        try:
            self.flush()
        finally:
            self._executor.shutdown(wait=True)
            self.closed = True

    def abort(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def __enter__(self) -> AsyncWriter:
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        if exc_value is not None:
            self.abort()
        else:
            try:
                self.close()
            except BaseException:
                self.abort()
                raise
