# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import threading
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
from compressed_tensors.offload import update_offload_parameter
from compressed_tensors.offload.cache import CPUCache, DiskCache
from compressed_tensors.offload.cache.dist_cpu import DistributedCPUCache
from compressed_tensors.offload.cache.dist_disk import DistributedDiskCache
from safetensors.torch import load_file
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, LlamaConfig

from llmcompressor.entrypoints.oneshot import Oneshot
from llmcompressor.modifiers.quantization import QuantizationModifier
from llmcompressor.pipelines.sequential.async_writer import AsyncWriter
from llmcompressor.pipelines.sequential.offload import subgraph_offload_modules
from tests.testing_utils import requires_gpu, torchrun


def _offload(model, writer, directory, destination="disk"):
    subgraph_offload_modules(
        {"layer": model},
        {
            "layer": {
                "onload_device": "cpu",
                "offload_device": destination,
                **({"offload_dir": directory} if destination == "disk" else {}),
            }
        },
        writer,
    )


@pytest.fixture
def cpu_torchrun(monkeypatch):
    """Run the Gloo test on CPU even when CUDA is visible in CI."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")


def test_writer_owns_stable_snapshots_until_serialization(tmp_path, monkeypatch):
    started, release = threading.Event(), threading.Event()
    write = AsyncWriter._write_offloads

    def delayed_write(*args):
        started.set()
        assert release.wait(timeout=10)
        write(*args)

    monkeypatch.setattr(AsyncWriter, "_write_offloads", staticmethod(delayed_write))
    model = torch.nn.Linear(4, 4)
    model.register_buffer("scratch", torch.arange(4.0), persistent=False)
    original = model.weight
    expected = original.detach().clone()
    writer = AsyncWriter()
    try:
        _offload(model, writer, tmp_path / "offload")
        with torch.no_grad():
            original.add_(100)
        with ThreadPoolExecutor(max_workers=1) as executor:
            close = executor.submit(writer.close)
            try:
                assert started.wait(timeout=5)
                with pytest.raises(TimeoutError):
                    close.result(timeout=0.1)
            finally:
                release.set()
            close.result(timeout=5)
        assert writer.closed
        assert type(model._parameters) is DiskCache
        assert not hasattr(model._parameters, "async_writer")
        torch.testing.assert_close(model.weight, expected)
        torch.testing.assert_close(model.scratch, torch.arange(4.0))
    finally:
        release.set()
        writer.abort()


def test_writing_starts_before_next_module_is_offloaded(tmp_path, monkeypatch):
    started = threading.Event()
    write = AsyncWriter._write_offloads
    first, second = torch.nn.Linear(4, 4), torch.nn.Linear(4, 4)
    expected = [module.weight.detach().clone() for module in (first, second)]
    writer = AsyncWriter()
    offload = writer.offload

    def record_write(*args):
        started.set()
        write(*args)

    def wait_before_second(module, settings):
        if module is second:
            assert started.wait(timeout=5)
        offload(module, settings)

    monkeypatch.setattr(AsyncWriter, "_write_offloads", staticmethod(record_write))
    monkeypatch.setattr(writer, "offload", wait_before_second)
    with writer:
        subgraph_offload_modules(
            {"first": first, "second": second},
            {
                "": {
                    "onload_device": "cpu",
                    "offload_device": "disk",
                    "offload_dir": tmp_path,
                }
            },
            writer,
        )

    for module, weight in zip((first, second), expected):
        torch.testing.assert_close(module.weight, weight)


def test_flush_makes_caches_readable_and_accepts_later_writes(tmp_path, monkeypatch):
    started, release = threading.Event(), threading.Event()
    write = AsyncWriter._write_offloads

    def delayed_write(*args):
        started.set()
        assert release.wait(timeout=10)
        write(*args)

    monkeypatch.setattr(AsyncWriter, "_write_offloads", staticmethod(delayed_write))
    first, second = torch.nn.Linear(4, 4), torch.nn.Linear(4, 4)
    expected_first = first.weight.detach().clone()
    expected_second = second.weight.detach().clone()
    writer = AsyncWriter()
    try:
        _offload(first, writer, tmp_path / "first")
        with ThreadPoolExecutor(max_workers=1) as executor:
            flush = executor.submit(writer.flush)
            try:
                assert started.wait(timeout=5)
                with pytest.raises(TimeoutError):
                    flush.result(timeout=0.1)
            finally:
                release.set()
            flush.result(timeout=5)
        torch.testing.assert_close(first.weight, expected_first)
        _offload(second, writer, tmp_path / "second")
        writer.close()
        torch.testing.assert_close(second.weight, expected_second)
    finally:
        release.set()
        writer.abort()


@pytest.mark.parametrize("pipeline_fails", [False, True])
def test_context_closes_after_write_failure(tmp_path, monkeypatch, pipeline_fails):
    def fail(*args):
        raise OSError("injected write failure")

    monkeypatch.setattr(AsyncWriter, "_write_offloads", staticmethod(fail))
    writer = AsyncWriter()
    message = "pipeline failure" if pipeline_fails else "Asynchronous offload failed"
    with pytest.raises(RuntimeError, match=message) as error:
        with writer:
            _offload(torch.nn.Linear(4, 4), writer, tmp_path)
            if pipeline_fails:
                raise RuntimeError("pipeline failure")
    assert writer.closed
    if not pipeline_fails:
        assert isinstance(error.value.__cause__, OSError)


def test_abort_skips_distributed_error_reporting(tmp_path, monkeypatch):
    """Aborting must not join a collective: other ranks may never arrive."""
    calls = []
    monkeypatch.setattr(
        "llmcompressor.pipelines.sequential.async_writer.is_distributed", lambda: True
    )
    monkeypatch.setattr(dist, "all_gather_object", lambda *a, **k: calls.append(k))
    writer = AsyncWriter()
    _offload(torch.nn.Linear(4, 4), writer, tmp_path)
    writer.abort()
    assert writer.closed
    assert not calls
    # the worker still finishes queued writes before abort returns
    assert list(tmp_path.glob("ct_disk_cache_*.safetensors"))


@pytest.mark.parametrize("destination", ["cpu", "disk"])
def test_offloading_leaves_ordinary_mutable_ct_caches(tmp_path, destination):
    model = torch.nn.Linear(4, 4)
    with AsyncWriter() as writer:
        _offload(model, writer, tmp_path, destination)
    assert writer.closed
    assert type(model._parameters) is (CPUCache if destination == "cpu" else DiskCache)
    model.register_parameter("packed", torch.nn.Parameter(torch.ones(2, 2)))
    model.weight = torch.nn.Parameter(torch.full((2, 4), 3.0))
    update_offload_parameter(model, "bias", torch.ones(4))
    torch.testing.assert_close(model.packed, torch.ones(2, 2))
    torch.testing.assert_close(model.weight, torch.full((2, 4), 3.0))
    torch.testing.assert_close(model.bias, torch.ones(4))


def test_backpressure_precedes_next_module_snapshot(tmp_path, monkeypatch):
    started, release = threading.Event(), threading.Event()
    write = AsyncWriter._write_offloads

    def delayed(*args):
        started.set()
        assert release.wait(timeout=10)
        write(*args)

    monkeypatch.setattr(AsyncWriter, "_write_offloads", staticmethod(delayed))
    writer = AsyncWriter(max_pending_bytes=160)
    try:
        # Three 16-byte modules fit even while the first write is blocked.
        for index in range(3):
            _offload(torch.nn.Linear(2, 2, bias=False), writer, tmp_path / str(index))
        assert started.wait(timeout=5)
        # A 128-byte module would exceed the 160-byte budget.
        next_module = torch.nn.Linear(8, 4, bias=False)
        next_weight = next_module.weight
        snapshot_started = threading.Event()
        snapshot = writer._holding_for_offload

        def record_snapshot(tensor):
            if tensor is next_weight:
                snapshot_started.set()
            return snapshot(tensor)

        monkeypatch.setattr(writer, "_holding_for_offload", record_snapshot)
        with ThreadPoolExecutor(max_workers=1) as executor:
            try:
                # Modules without tensors do not need a slot in the write queue.
                empty = executor.submit(
                    _offload, torch.nn.Identity(), writer, tmp_path / "empty"
                )
                empty.result(timeout=5)
                future = executor.submit(
                    _offload, next_module, writer, tmp_path / "next"
                )
                with pytest.raises(TimeoutError):
                    future.result(timeout=0.1)
                assert not snapshot_started.is_set()
                assert not isinstance(next_module._parameters, (CPUCache, DiskCache))
            finally:
                release.set()
            future.result(timeout=5)
        assert snapshot_started.is_set()
        writer.close()
    finally:
        release.set()
        writer.abort()


def test_oversized_module_can_offload_on_its_own(tmp_path):
    model = torch.nn.Linear(4, 4)
    expected = model.weight.detach().clone()
    with AsyncWriter(max_pending_bytes=1) as writer:
        _offload(model, writer, tmp_path)
    torch.testing.assert_close(model.weight, expected)


@pytest.mark.parametrize("shared_kind", ["parameter", "buffer"])
def test_shared_tensors_get_distinct_offload_files(tmp_path, monkeypatch, shared_kind):
    started, release = threading.Event(), threading.Event()
    write = AsyncWriter._write_offloads
    reserved_paths = []
    reserve = DiskCache.reserve

    def track_reserve(tensor, offload_dir, weight_name="weight"):
        handle, path = reserve(tensor, offload_dir, weight_name)
        reserved_paths.append(Path(path))
        return handle, path

    monkeypatch.setattr(DiskCache, "reserve", track_reserve)

    def delayed_write(*args):
        started.set()
        assert release.wait(timeout=10)
        write(*args)

    monkeypatch.setattr(AsyncWriter, "_write_offloads", staticmethod(delayed_write))
    first, second = torch.nn.Linear(4, 4, bias=False), torch.nn.Linear(4, 4, bias=False)
    if shared_kind == "parameter":
        second.weight = first.weight
        name = "weight"
    else:
        shared = torch.arange(4.0)
        first.register_buffer("shared", shared)
        second.register_buffer("shared", shared)
        name = "shared"
    expected = getattr(first, name).detach().clone()
    writer = AsyncWriter(max_pending_bytes=160)
    try:
        _offload(first, writer, tmp_path)
        assert started.wait(timeout=5)
        with ThreadPoolExecutor(max_workers=1) as executor:
            try:
                second_offload = executor.submit(_offload, second, writer, tmp_path)
                second_offload.result(timeout=5)
                # reservations happen on the calling thread, in submission
                # order; the first offload is submitted before the second
                first_path, second_path = reserved_paths[:2]
                assert first_path != second_path
                assert not first_path.exists()
            finally:
                release.set()
        writer.close()
        torch.testing.assert_close(getattr(first, name), expected)
        torch.testing.assert_close(getattr(second, name), expected)
    finally:
        release.set()
        writer.abort()


@requires_gpu(1)
@pytest.mark.skipif(torch.version.cuda is None, reason="CUDA storage-reuse regression")
@pytest.mark.parametrize("destination", ["cpu", "disk"])
def test_cuda_offload_copies_before_reusing_source_storage(tmp_path, destination):
    model = torch.nn.Linear(1024, 1024, bias=False, device="cuda")
    torch.get_device_module()._sleep(20_000_000)
    with torch.no_grad():
        model.weight.fill_(3)
    writer = AsyncWriter()
    try:
        _offload(model, writer, tmp_path / "offload", destination)
        # D2H has finished before the next subgraph allocates GPU storage.
        replacement = torch.zeros((1024, 1024), device="cuda")
        writer.close()
        weight = model.weight.cpu()
        torch.testing.assert_close(weight, torch.full((1024, 1024), 3.0))
        assert replacement.count_nonzero() == 0
    finally:
        writer.abort()


@pytest.mark.parametrize(
    "destination,fail_write", [("cpu", False), ("disk", False), ("disk", True)]
)
@torchrun(world_size=2)
def test_distributed_ordinary_ct_caches(tmp_path, monkeypatch, destination, fail_write):
    if not dist.is_initialized():
        dist.init_process_group(backend="gloo")
    paths = [str(tmp_path) if dist.get_rank() == 0 else None]
    dist.broadcast_object_list(paths, src=0)
    directory = Path(paths[0])
    model = torch.nn.Linear(4, 4)
    expected = model.weight.detach().clone()
    dist.broadcast(expected, src=0)
    if fail_write and dist.get_rank() == 0:

        def fail(*args):
            raise OSError("injected worker failure")

        monkeypatch.setattr(AsyncWriter, "_write_offloads", staticmethod(fail))
    writer = AsyncWriter()
    try:
        _offload(model, writer, directory / "offload", destination)
        if fail_write:
            with pytest.raises(RuntimeError, match="injected worker failure"):
                writer.close()
        else:
            if destination == "cpu":
                torch.testing.assert_close(model.weight, expected)
            writer.close()
            expected_class = (
                DistributedDiskCache if destination == "disk" else DistributedCPUCache
            )
            assert type(model._parameters) is expected_class
            torch.testing.assert_close(model.weight, expected)
            model.register_parameter("packed", torch.nn.Parameter(torch.ones(2, 2)))
            torch.testing.assert_close(model.packed, torch.ones(2, 2))
    finally:
        writer.abort()


@torchrun(world_size=2)
def test_distributed_sequential_save_uses_ct_main(tmp_path, cpu_torchrun):
    if not dist.is_initialized():
        dist.init_process_group(backend="gloo")
    paths = [str(tmp_path) if dist.get_rank() == 0 else None]
    dist.broadcast_object_list(paths, src=0)
    directory = Path(paths[0])
    config = LlamaConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
        tie_word_embeddings=False,
    )
    if dist.get_rank() == 0:
        config.save_pretrained(directory / "source")
    dist.barrier()
    torch.manual_seed(42)
    model = AutoModelForCausalLM.from_config(config, attn_implementation="eager")
    model.config.name_or_path = str(directory / "source")
    run = Oneshot(
        model=model,
        processor=object(),
        pipeline="sequential",
        recipe=QuantizationModifier(
            targets="Linear", scheme="W8A8", ignore=["lm_head"]
        ),
        layerwise_compression=True,
        output_dir=str(directory / "checkpoint"),
    )
    run.apply_recipe_modifiers(
        DataLoader([{"input_ids": torch.tensor([[1, 2, 3, 4]])}], batch_size=None)
    )
    expected = {
        name: tensor.detach().cpu().clone()
        for name, tensor in model.state_dict().items()
    }
    model.save_pretrained(directory / "checkpoint")
    saved = {}
    for shard in (directory / "checkpoint").glob("*.safetensors"):
        saved.update(load_file(shard))
    torch.testing.assert_close(saved, expected, rtol=0, atol=0)
