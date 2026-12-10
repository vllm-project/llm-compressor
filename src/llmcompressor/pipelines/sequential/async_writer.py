# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Pipeline-owned background writes for ordinary CT offload files."""

from __future__ import annotations

import contextlib
import os
import tempfile
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Iterator

import torch
import torch.distributed as dist
from compressed_tensors.distributed import is_distributed, is_source_process
from compressed_tensors.offload import offload_module
from compressed_tensors.offload.cache import DiskCache
from compressed_tensors.offload.utils import send_tensors
from safetensors.torch import save_file


class AsyncWriter:
    """Own CPU snapshots and disk write batches for one sequential pipeline call.

    D2H copies and CPU offloading finish on the calling thread. The worker writes
    immutable CPU snapshots to CT cache files. Closing the writer finishes the
    files before later callbacks or pipelines read the ordinary offload caches.
    """

    def __init__(self, max_queued_batches: int = 1):
        if max_queued_batches < 1:
            raise ValueError("max_queued_batches must be at least 1")
        self.is_source = is_source_process()

        self._executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="llmc-writer"
        )
        self._pending: deque[Future] = deque()
        self._max_pending = max_queued_batches + 1
        self._error: Exception | None = None
        self._files: list[tuple[Path, dict[str, torch.Tensor]]] = []
        self.closed = False

    def _wait(self, future: Future) -> None:
        try:
            future.result()
        except Exception as error:
            self._error = self._error or error
        # Other ranks must reach the pipeline's completion collective too.
        if self._error is not None and not is_distributed():
            raise RuntimeError("Asynchronous offload failed") from self._error

    @contextlib.contextmanager
    def batch(self) -> Iterator[None]:
        """Bound pending batches before allocating their CPU snapshots."""
        while len(self._pending) >= self._max_pending:
            self._wait(self._pending.popleft())
        self._files = []
        try:
            yield
        finally:
            if self._files:
                self._pending.append(
                    self._executor.submit(self._write_batch, self._files)
                )
            self._files = []

    @staticmethod
    def _snapshot(tensor: torch.Tensor) -> torch.Tensor:
        """Finish D2H before returning an independent snapshot for the worker."""
        return tensor.detach().to(device="cpu", copy=True).contiguous()

    def offload(self, module: torch.nn.Module, settings: dict) -> None:
        """Offload direct parameters and buffers into ordinary CT caches.

        CT handles CPU offloading synchronously, including shared-memory setup
        across ranks. For disk, take synchronous CPU snapshots and queue only the
        file writes. Cache installation and metadata exchange stay on this thread.

        Call inside ``batch()`` and close before reading disk-backed caches.
        """
        destination = str(settings["offload_device"])
        if destination != "disk":
            offload_module(module, **settings)
            return
        directory = Path(settings["offload_dir"])
        directory.mkdir(parents=True, exist_ok=True)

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
                # add cpu tensor to writing queue, this starts writing after
                # the batch context closes
                self._files.append((path, {"weight": snapshot}))

                # update cache info
                DiskCache.index[handle] = {
                    "safetensors_file": str(path),
                    "weight_name": "weight",
                    "dtype": str(tensor.dtype).removeprefix("torch."),
                }
                mapping[name] = handle

        # Install normal DiskCache instances and exchange their metadata across
        # ranks. The worker writes the CPU snapshots to the registered files.
        offload_module(module, **settings)

    @staticmethod
    @torch.no_grad()
    def _write_batch(files) -> None:
        for path, tensors in files:
            AsyncWriter._write_atomically(path, tensors)

    @staticmethod
    def _write_atomically(path: Path, tensors: dict[str, torch.Tensor]) -> None:
        fd, temporary = tempfile.mkstemp(
            dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
        )
        os.close(fd)
        try:
            save_file(tensors, temporary, metadata={"format": "pt"})
            os.replace(temporary, path)
        finally:
            if os.path.exists(temporary):
                os.remove(temporary)

    def flush(self) -> None:
        """Finish queued writes before callbacks read offload caches."""
        while self._pending:
            self._wait(self._pending.popleft())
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
