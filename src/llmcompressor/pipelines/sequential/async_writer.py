# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Pipeline-owned background writes for offload files and checkpoint shards."""

from __future__ import annotations

import contextlib
import json
import os
import tempfile
import uuid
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
    immutable CPU snapshots to CT cache files or checkpoint shards. Regular
    offloading retains readable caches; terminal streaming leaves meta tensors.
    """

    INDEX_NAME = "model.safetensors.index.json"
    SHARD_PREFIX = "model-streaming-"
    MODEL_ATTRIBUTE = "_llmcompressor_checkpoint"

    def __init__(
        self,
        max_queued_batches: int = 1,
        *,
        output_dir: str | os.PathLike | None = None,
        stage: str | None = None,
        streaming_save: bool = False,
        max_shard_size: int = 20 * 1024**3,
    ):
        if max_queued_batches < 1:
            raise ValueError("max_queued_batches must be at least 1")
        if streaming_save and output_dir is None:
            raise ValueError("Streaming checkpoint saving requires output_dir")
        self.max_shard_size = max_shard_size
        if self.max_shard_size <= 0:
            raise ValueError("max shard size must be positive")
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
        self._pending: deque[Future] = deque()
        self._max_pending = max_queued_batches + 1
        self._error: Exception | None = None
        self._files: list[tuple[Path, dict[str, torch.Tensor]]] = []
        self._shard: dict[str, torch.Tensor] = {}
        self._shard_size = 0
        self._shard_number = 0
        self._shard_path: Path
        self.weight_map: dict[str, str] = {}
        self._total_parameters = 0
        self._total_size = 0
        self.closed = False
        self.published = False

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

    def save(self, module_name: str, module: torch.nn.Module) -> None:
        """Snapshot final module tensors and assign them to checkpoint shards.

        D2H finishes here. Completed shards go to the current batch for background
        writing; the partial shard stays in CPU memory across modules/subgraphs
        until full or ``close()``. Streaming only runs in the final pipeline, so
        modules are left on meta and their tensor data is never accessed again.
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
                    snapshot = self._snapshot(tensor)
                    # Checkpoint entries use fully qualified state_dict names.
                    key = f"{module_name}.{name}".lstrip(".")
                    size = snapshot.numel() * snapshot.element_size()
                    # Keep tensors whole: seal the current shard if adding this
                    # tensor would exceed the target size.
                    if self._shard and self._shard_size + size > self.max_shard_size:
                        self._finish_shard()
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
                    if self._shard_size >= self.max_shard_size:
                        self._finish_shard()
                # Keep names, shapes, and dtypes for metadata saving, but release
                # tensor storage on every rank. No CT cache or read handle remains.
                mapping[name] = send_tensors(tensor, device="meta")

    def _finish_shard(self) -> None:
        """Queue a whole shard for batch submission; no disk I/O occurs here."""
        if self._shard:
            self._files.append((self._shard_path, self._shard))
            # Leave the queued dictionary untouched while the next shard fills.
            self._shard, self._shard_size = {}, 0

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

    def close(self) -> None:
        """Finish file writes before any later pipeline or callback reads."""
        if self.closed:
            return
        try:
            if self._shard:
                with self.batch():
                    self._finish_shard()
            while self._pending:
                self._wait(self._pending.popleft())
        finally:
            self._executor.shutdown(wait=True)
            self.closed = True
        message = str(self._error) if self._error is not None else None
        if is_distributed():
            errors = [None] * dist.get_world_size()
            dist.all_gather_object(errors, message)
            message = next((error for error in errors if error is not None), None)
        if message is not None:
            raise RuntimeError(
                f"Asynchronous offload failed: {message}"
            ) from self._error

    def validate_coverage(self, names: set[str]) -> None:
        actual = set(self.weight_map)
        if names != actual:
            raise ValueError(
                "Streaming checkpoint tensors do not cover the model state: "
                f"missing={sorted(names - actual)[:5]}, "
                f"unexpected={sorted(actual - names)[:5]}"
            )

    @contextlib.contextmanager
    def saving(self, output_dir: str | os.PathLike):
        if Path(output_dir).expanduser().resolve() != self.output_dir:
            raise ValueError(f"Streaming checkpoint must be saved to {self.output_dir}")
        try:
            yield
        except BaseException:
            self.abort()
            raise

    def publish(self) -> None:
        """Publish this closed writer's index after model metadata saving succeeds."""
        if not self.is_source:
            return
        index = {
            "metadata": {
                "total_parameters": self._total_parameters,
                "total_size": self._total_size,
            },
            "weight_map": self.weight_map,
        }
        index_path = self.output_dir / self.INDEX_NAME
        temporary = index_path.with_name(f".{index_path.name}.{self.run_id}.tmp")
        try:
            temporary.write_text(json.dumps(index, indent=2, sort_keys=True) + "\n")
            os.replace(temporary, index_path)
            self.published = True
        finally:
            temporary.unlink(missing_ok=True)
        keep = set(self.weight_map.values())
        for path in self.output_dir.glob(f"{self.SHARD_PREFIX}*.safetensors"):
            if path.name not in keep:
                path.unlink(missing_ok=True)
        for path in self.output_dir.glob("model-?????-of-?????.safetensors"):
            path.unlink(missing_ok=True)
        for name in (
            "model.safetensors",
            "model_mtp.safetensors",
            "model_backbone.safetensors",
        ):
            (self.output_dir / name).unlink(missing_ok=True)

    def abort(self) -> None:
        try:
            self.close()
        except Exception:
            pass
        if self.streaming_save and self.is_source and not self.published:
            for path in self.output_dir.glob(
                f"{self.SHARD_PREFIX}{self.run_id}-*.safetensors*"
            ):
                path.unlink(missing_ok=True)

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
