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
    """Offload modules while writing their disk caches in the background.

    For disk offloads, the calling thread synchronously copies each module's
    tensors into independent CPU snapshots and submits them as one task. A single
    executor worker writes the tasks while the pipeline continues. CPU offloads
    are handled by CT directly.

    :param max_pending_bytes: Budget for submitted snapshot bytes. A module
        larger than the budget is allowed when no writes are pending.
    """

    def __init__(self, max_pending_bytes: int = 1024**3):
        if max_pending_bytes < 1:
            raise ValueError("max_pending_bytes must be at least 1")
        self.is_source = is_source_process()

        self._executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="llmc-writer"
        )
        # The executor owns the work queue. These futures track submitted tasks
        # and their snapshot sizes, including completed tasks not yet awaited.
        self._pending: deque[tuple[Future, int]] = deque()
        self._pending_bytes = 0
        self._max_pending_bytes = max_pending_bytes
        self._error: Exception | None = None
        self.closed = False

    def _wait(self) -> None:
        """Wait for the oldest write and release its accounted snapshot bytes.

        Distributed error reporting is deliberately deferred to flush(): _wait
        only ever runs on the source rank, at arbitrary points in the offload
        loop, while flush() is the one point all ranks always reach together.
        Reporting a failure here would leave the source rank waiting in a
        collective that no other rank enters until the timeout.
        """
        future, size = self._pending.popleft()
        try:
            future.result()
        except Exception as error:
            self._error = self._error or error
        finally:
            self._pending_bytes -= size
        # Single rank: nothing to synchronize, surface the error right away.
        if self._error is not None and not is_distributed():
            raise RuntimeError(
                f"Asynchronous offload failed: {self._error}"
            ) from self._error

    def _wait_for_capacity(self, size: int) -> None:
        """Wait before copying a module if its snapshots would exceed the budget.

        Finished tasks remain accounted for until awaited. An oversized module
        can proceed after all earlier tasks have finished.
        """
        while self._pending and self._pending_bytes + size > self._max_pending_bytes:
            self._wait()

    @staticmethod
    def _holding_for_offload(tensor: torch.Tensor) -> torch.Tensor:
        """Finish D2H before returning an independent snapshot for the worker."""
        return tensor.detach().to(device="cpu", copy=True).contiguous()

    def offload(self, module: torch.nn.Module, settings: dict) -> None:
        """Offload direct parameters and buffers into ordinary CT caches.

        CT handles non-disk offloads synchronously. For disk, the source rank
        creates CPU snapshots and submits their writes; all ranks install CT
        caches and exchange metadata on the calling thread. These caches can
        point to files that are not written yet, so flush or close before reading.
        """
        destination = str(settings["offload_device"])
        if destination != "disk":
            offload_module(module, **settings)
            return
        size = 0
        if self.is_source:
            # Check the budget before copying. Aliases count separately because
            # each occurrence gets its own snapshot.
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

                snapshot = self._holding_for_offload(tensor)
                # Register the file location before installing the CT cache, so
                # it accepts this meta handle without writing on the calling thread.
                handle = send_tensors(tensor, device="meta")
                path = Path(DiskCache._get_ct_file_path(directory, handle))
                tensors_to_offload.append((path, {"weight": snapshot}))

                DiskCache.index[handle] = {
                    "safetensors_file": str(path),
                    "weight_name": "weight",
                    "dtype": str(tensor.dtype).removeprefix("torch."),
                }
                mapping[name] = handle

        # Submit immediately; the executor runs this task when its worker is free.
        # The future lets us enforce the byte budget and wait at pipeline boundaries.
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
        """Write one module's CPU snapshots on the executor worker."""
        for path, tensors in tensors_to_offload:
            save_file(tensors, path, metadata={"format": "pt"})

    def flush(self) -> None:
        """Wait for writes before reading caches and report errors across ranks.

        All distributed ranks must call this, even those without queued writes.
        This is deliberately the only point where ranks report write failures:
        every rank is guaranteed to reach it together, and the collective can
        only complete when all of them do. Reporting the failure from _wait
        instead would strand the ranks in a collective with no partner.
        """
        while self._pending:
            self._wait()
        message = str(self._error) if self._error is not None else None
        if is_distributed():
            errors = [None] * dist.get_world_size()
            dist.all_gather_object(errors, message)
            message = next((error for error in errors if error is not None), None)
        if message is not None:
            cause = (
                self._error
                if self._error is not None
                # The failure originated on another rank; keep it as the cause.
                else Exception(message)
            )
            raise RuntimeError(f"Asynchronous offload failed: {message}") from cause

    def close(self) -> None:
        """Flush pending writes and shut down the worker."""
        if self.closed:
            return
        try:
            self.flush()
        finally:
            self._executor.shutdown(wait=True)
            self.closed = True

    def abort(self) -> None:
        """Close without replacing an existing pipeline exception.

        Do not join distributed error reporting here: only the rank that
        raised reaches this path, and other ranks may never arrive, so any
        collective would block until the timeout. Shutting down the
        executor waits for queued writes locally without communicating.
        """
        if self.closed:
            return
        try:
            self._executor.shutdown(wait=True)
        except Exception:
            pass
        finally:
            self.closed = True

    def __enter__(self) -> AsyncWriter:
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        if exc_value is not None:
            self.abort()
        else:
            self.close()
