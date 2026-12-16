# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Pipeline-owned background writes for offload files and checkpoint shards."""

from __future__ import annotations

import json
import os
import uuid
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
from transformers.utils.hub import convert_file_size_to_int


class AsyncWriter:
    """Write offload caches or checkpoint shards in the background.

    For disk offloads, the calling thread synchronously copies each module's
    tensors into independent CPU snapshots and submits them as one task. A single
    executor worker writes them while the pipeline continues. CPU offloads are
    handled by CT directly. Streaming saves accumulate snapshots into shards and
    leave modules on meta, as their tensor data is no longer needed.

    :param max_pending_bytes: Budget for snapshots held by pending writes. A
        module or checkpoint shard larger than the budget can proceed alone.
    """

    INDEX_NAME = "model.safetensors.index.json"
    SHARD_PREFIX = "model-streaming-"

    def __init__(
        self,
        max_pending_bytes: int = 1024**3,
        *,
        output_dir: str | os.PathLike | None = None,
        stage: str | None = None,
        streaming_save: bool = False,
        max_shard_size: int | str = "subgraph",
    ):
        if max_pending_bytes < 1:
            raise ValueError("max_pending_bytes must be at least 1")
        if streaming_save and output_dir is None:
            raise ValueError("Streaming checkpoint saving requires output_dir")
        if max_shard_size != "subgraph":
            if isinstance(max_shard_size, str) and max_shard_size.isdecimal():
                max_shard_size = int(max_shard_size)
            max_shard_size = convert_file_size_to_int(max_shard_size)
            if max_shard_size <= 0:
                raise ValueError("max shard size must be positive")
        self.max_shard_size = max_shard_size
        self.streaming_save = streaming_save
        self.output_dir = Path(output_dir or ".")
        if stage is not None:
            self.output_dir /= stage
        self.output_dir = self.output_dir.expanduser().resolve()
        self.is_source = is_source_process()
        self.run_id = uuid.uuid4().hex[:12]
        if streaming_save and self.is_source:
            self.output_dir.mkdir(parents=True, exist_ok=True)

        self._executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="llmc-writer"
        )
        # The executor owns the work queue. These futures track submitted tasks
        # and their snapshot sizes, including completed tasks not yet awaited.
        self._pending: deque[tuple[Future, int]] = deque()
        self._pending_bytes = 0
        self._max_pending_bytes = max_pending_bytes
        self._error: Exception | None = None
        self._shard: dict[str, torch.Tensor] = {}
        self._shard_size = 0
        self._shard_number = 0
        self._shard_path: Path
        self.weight_map: dict[str, str] = {}
        self._total_parameters = 0
        self._total_size = 0
        self.closed = False
        self._index_staged = False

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
        or shard can proceed after all earlier tasks have finished.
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

    def save(self, module_name: str, module: torch.nn.Module) -> None:
        """Snapshot final module tensors and assign them to checkpoint shards.

        D2H finishes here. By default, each subgraph is submitted as a shard.
        With a size limit, tensors accumulate across subgraphs until the shard
        is full or ``close()``. Streaming runs only in the final pipeline, so
        modules remain on meta and their tensor data is not read again.
        """
        for storage in ("_parameters", "_buffers"):
            mapping = getattr(module, storage)
            for name, tensor in list(mapping.items()):
                if tensor is None:
                    continue
                # Only the source saves data. Nonpersistent buffers are discarded
                # without a snapshot, matching state_dict's checkpoint contents.
                if self.is_source and (
                    storage != "_buffers"
                    or name not in module._non_persistent_buffers_set
                ):
                    # Checkpoint entries use fully qualified state_dict names.
                    key = f"{module_name}.{name}".lstrip(".")
                    size = tensor.numel() * tensor.element_size()
                    # Keep tensors whole: seal the current shard if adding this
                    # tensor would exceed the target size.
                    if (
                        self.max_shard_size != "subgraph"
                        and self._shard
                        and self._shard_size + size > self.max_shard_size
                    ):
                        self._finish_shard()
                    # Include the partial shard when waiting for snapshot space.
                    self._wait_for_capacity(self._shard_size + size)
                    snapshot = self._holding_for_offload(tensor)
                    if not self._shard:
                        # Subsequent modules/subgraphs can fill this same shard.
                        self._shard_number += 1
                        self._shard_path = self.output_dir / (
                            f"{self.SHARD_PREFIX}{self.run_id}-{self._shard_number:05d}.safetensors"
                        )
                    self._shard[key] = snapshot
                    self._shard_size += size
                    # Export metadata for publish(); this does not write the
                    # checkpoint index yet.
                    self.weight_map[key] = self._shard_path.name
                    self._total_parameters += snapshot.numel()
                    self._total_size += size
                    # An oversized tensor gets a shard to itself.
                    if (
                        self.max_shard_size != "subgraph"
                        and self._shard_size >= self.max_shard_size
                    ):
                        self._finish_shard()
                # Keep names, shapes, and dtypes for metadata saving, but release
                # tensor storage on every rank. No CT cache or read handle remains.
                mapping[name] = send_tensors(tensor, device="meta")

    def _finish_shard(self) -> None:
        """Submit a whole shard for background writing."""
        if self._shard:
            future = self._executor.submit(
                self._write_shard, self._shard_path, self._shard
            )
            self._pending.append((future, self._shard_size))
            self._pending_bytes += self._shard_size
            self._shard, self._shard_size = {}, 0

    def finish_subgraph(self) -> None:
        """Submit a shard at the subgraph boundary when using the default size."""
        if self.max_shard_size == "subgraph":
            self._finish_shard()

    @staticmethod
    @torch.no_grad()
    def _write_shard(path: Path, tensors: dict[str, torch.Tensor]) -> None:
        save_file(tensors, path, metadata={"format": "pt"})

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
            if self._shard:
                self._finish_shard()
            self.flush()
        finally:
            self._executor.shutdown(wait=True)
            self.closed = True

    def validate_coverage(self, names: set[str]) -> None:
        actual = set(self.weight_map)
        if names != actual:
            raise ValueError(
                "Streaming checkpoint tensors do not cover the model state: "
                f"missing={sorted(names - actual)[:5]}, "
                f"unexpected={sorted(actual - names)[:5]}"
            )

    def stage_index(self) -> str:
        """Prepare the index for publication after session finalization."""
        path = self.output_dir / f".{self.INDEX_NAME}.{self.run_id}.tmp"
        if self.is_source:
            index = {
                "metadata": {
                    "total_parameters": self._total_parameters,
                    "total_size": self._total_size,
                },
                "weight_map": self.weight_map,
            }
            path.write_text(json.dumps(index, indent=2, sort_keys=True) + "\n")
            self._index_staged = True
        return str(path)

    @staticmethod
    def publish_index(staged_index: str) -> None:
        """Publish a staged index and remove obsolete checkpoint shards."""
        path = Path(staged_index)
        output_dir = path.parent
        index = json.loads(path.read_text())
        os.replace(path, output_dir / AsyncWriter.INDEX_NAME)
        keep = set(index["weight_map"].values())
        for path in output_dir.glob(f"{AsyncWriter.SHARD_PREFIX}*.safetensors"):
            if path.name not in keep:
                path.unlink(missing_ok=True)
        for path in output_dir.glob("model-?????-of-?????.safetensors"):
            path.unlink(missing_ok=True)
        for name in (
            "model.safetensors",
            "model_mtp.safetensors",
            "model_backbone.safetensors",
        ):
            (output_dir / name).unlink(missing_ok=True)

    @staticmethod
    def discard_index(staged_index: str) -> None:
        """Remove unpublished shards after metadata saving fails."""
        path = Path(staged_index)
        if path.exists():
            index = json.loads(path.read_text())
            for name in set(index["weight_map"].values()):
                (path.parent / name).unlink(missing_ok=True)
            path.unlink()

    def abort(self) -> None:
        """Close without replacing an existing pipeline exception.

        Do not join distributed error reporting here: only the rank that
        raised reaches this path, and other ranks may never arrive, so any
        collective would block until the timeout. Shutting down the
        executor waits for queued writes locally without communicating.
        Unpublished streaming shards are unlinked locally, rank zero only.
        """
        if self.closed:
            return
        try:
            self._executor.shutdown(wait=True)
        except Exception:
            pass
        finally:
            self.closed = True
        staged_index = self.output_dir / f".{self.INDEX_NAME}.{self.run_id}.tmp"
        if (
            self.streaming_save
            and self.is_source
            and (not self._index_staged or staged_index.exists())
        ):
            for path in self.output_dir.glob(
                f"{self.SHARD_PREFIX}{self.run_id}-*.safetensors*"
            ):
                path.unlink(missing_ok=True)
            staged_index.unlink(missing_ok=True)

    def __enter__(self) -> AsyncWriter:
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        if exc_value is not None:
            self.abort()
        else:
            try:
                self.close()
            except BaseException:
                # A failed streaming close can leave unpublished shards behind.
                if self.streaming_save:
                    self.abort()
                raise
