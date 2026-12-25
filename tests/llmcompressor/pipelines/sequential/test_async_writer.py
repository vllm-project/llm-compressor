# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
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

from llmcompressor.core import active_session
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


@pytest.mark.parametrize("streaming_save", [False, True])
def test_writer_owns_stable_snapshots_until_serialization(
    tmp_path, monkeypatch, streaming_save
):
    started, release = threading.Event(), threading.Event()
    write_method = "_write_shard" if streaming_save else "_write_offloads"
    write = getattr(AsyncWriter, write_method)

    def delayed_write(*args):
        started.set()
        assert release.wait(timeout=10)
        write(*args)

    monkeypatch.setattr(AsyncWriter, write_method, staticmethod(delayed_write))
    model = torch.nn.Linear(4, 4)
    model.register_buffer("scratch", torch.arange(4.0), persistent=False)
    original = model.weight
    expected = original.detach().clone()
    expected_metadata = {
        "total_parameters": sum(
            tensor.numel() for tensor in model.state_dict().values()
        ),
        "total_size": sum(
            tensor.numel() * tensor.element_size()
            for tensor in model.state_dict().values()
        ),
    }
    writer = AsyncWriter(
        output_dir=tmp_path / "checkpoint", streaming_save=streaming_save
    )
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
        if streaming_save:
            assert isinstance(model._parameters, dict)
            assert model.weight.is_meta and model.scratch.is_meta
            assert model.weight not in DiskCache.index
            assert not (tmp_path / "offload").exists()
            writer.validate_coverage({"layer.weight", "layer.bias"})
            AsyncWriter.publish_index(writer.stage_index())
            index = json.loads((writer.output_dir / writer.INDEX_NAME).read_text())
            assert set(index["weight_map"]) == {"layer.weight", "layer.bias"}
            assert index["metadata"] == expected_metadata
            saved = load_file(writer.output_dir / index["weight_map"]["layer.weight"])
            torch.testing.assert_close(saved["layer.weight"], expected)
            writer.abort()
            assert (writer.output_dir / index["weight_map"]["layer.weight"]).is_file()
        else:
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


def test_saving_accumulates_subgraphs_into_write_once_shards(tmp_path, monkeypatch):
    model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 4))
    expected = {name: tensor.clone() for name, tensor in model.state_dict().items()}
    writes = []
    write = AsyncWriter._write_shard

    def record(path, tensors):
        writes.append(path)
        write(path, tensors)

    monkeypatch.setattr(AsyncWriter, "_write_shard", staticmethod(record))
    writer = AsyncWriter(
        output_dir=tmp_path / "checkpoint", streaming_save=True, max_shard_size=1000
    )
    try:
        for name, module in model.named_children():
            subgraph_offload_modules(
                {name: module},
                {name: {"onload_device": "cpu", "offload_device": "cpu"}},
                writer,
                async_offload=True,
            )
        writer.close()
        writer.validate_coverage(set(expected))
        AsyncWriter.publish_index(writer.stage_index())
        assert len(writes) == 1
        torch.testing.assert_close(load_file(writes[0]), expected, rtol=0, atol=0)
    finally:
        writer.abort()


def test_default_saves_each_subgraph_before_the_next(tmp_path, monkeypatch):
    model = torch.nn.Sequential(*(torch.nn.Linear(4, 4) for _ in range(3)))
    expected = {name: tensor.clone() for name, tensor in model.state_dict().items()}
    started = threading.Event()
    write = AsyncWriter._write_shard

    def record(path, tensors):
        started.set()
        write(path, tensors)

    monkeypatch.setattr(AsyncWriter, "_write_shard", staticmethod(record))
    writer = AsyncWriter(output_dir=tmp_path, streaming_save=True)
    try:
        subgraph_offload_modules(
            {"0": model[0], "1": model[1]}, {}, writer, async_offload=True
        )
        assert started.wait(timeout=5)
        subgraph_offload_modules({"2": model[2]}, {}, writer, async_offload=True)
        subgraph_offload_modules({}, {}, writer, async_offload=True)
        writer.close()

        paths = set(writer.weight_map.values())
        assert len(paths) == 2
        assert writer.weight_map["0.weight"] == writer.weight_map["1.bias"]
        assert writer.weight_map["0.weight"] != writer.weight_map["2.weight"]
        saved = {}
        for path in paths:
            saved.update(load_file(tmp_path / path))
        torch.testing.assert_close(saved, expected)
    finally:
        writer.abort()


def test_streaming_backpressure_precedes_next_snapshot(tmp_path, monkeypatch):
    started, release = threading.Event(), threading.Event()
    write = AsyncWriter._write_shard

    def delayed_write(*args):
        started.set()
        assert release.wait(timeout=10)
        write(*args)

    monkeypatch.setattr(AsyncWriter, "_write_shard", staticmethod(delayed_write))
    writer = AsyncWriter(
        max_pending_bytes=100, output_dir=tmp_path, streaming_save=True
    )
    first = torch.nn.Linear(4, 4, bias=False)
    second = torch.nn.Linear(4, 4, bias=False)
    second_weight = second.weight
    snapshot_started = threading.Event()
    snapshot = writer._holding_for_offload

    def record_snapshot(tensor):
        if tensor is second_weight:
            snapshot_started.set()
        return snapshot(tensor)

    monkeypatch.setattr(writer, "_holding_for_offload", record_snapshot)
    try:
        subgraph_offload_modules({"first": first}, {}, writer, async_offload=True)
        assert started.wait(timeout=5)
        with ThreadPoolExecutor(max_workers=1) as executor:
            try:
                future = executor.submit(
                    subgraph_offload_modules,
                    {"second": second},
                    {},
                    writer,
                    async_offload=True,
                )
                with pytest.raises(TimeoutError):
                    future.result(timeout=0.1)
                assert not snapshot_started.is_set()
            finally:
                release.set()
            future.result(timeout=5)
        assert snapshot_started.is_set()
        writer.close()
    finally:
        release.set()
        writer.abort()


def test_failed_streaming_close_removes_partial_shard(tmp_path, monkeypatch):
    def fail(path, tensors):
        path.write_bytes(b"partial shard")
        raise OSError("injected shard failure")

    monkeypatch.setattr(AsyncWriter, "_write_shard", staticmethod(fail))
    writer = AsyncWriter(output_dir=tmp_path, streaming_save=True)
    with pytest.raises(RuntimeError, match="Asynchronous offload failed"):
        with writer:
            _offload(torch.nn.Linear(4, 4), writer, tmp_path / "cache")
    assert writer.closed
    assert not list(tmp_path.glob(f"{writer.SHARD_PREFIX}*"))


def test_size_limit_keeps_oversized_tensors_whole(tmp_path):
    model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 4))
    expected = {name: tensor.clone() for name, tensor in model.state_dict().items()}
    writer = AsyncWriter(output_dir=tmp_path, streaming_save=True, max_shard_size=32)
    try:
        for name, module in model.named_children():
            subgraph_offload_modules({name: module}, {}, writer, async_offload=True)
        writer.close()
        saved = {}
        for filename in set(writer.weight_map.values()):
            tensors = load_file(tmp_path / filename)
            size = sum(t.numel() * t.element_size() for t in tensors.values())
            assert size <= 32 or len(tensors) == 1
            saved.update(tensors)
        torch.testing.assert_close(saved, expected)
    finally:
        writer.abort()


@pytest.mark.parametrize("size", [0, -1, "0KB", "invalid"])
def test_rejects_invalid_shard_sizes(tmp_path, size):
    with pytest.raises(ValueError):
        AsyncWriter(output_dir=tmp_path, streaming_save=True, max_shard_size=size)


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

    def delayed_write(*args):
        started.set()
        assert release.wait(timeout=10)
        write(*args)

    monkeypatch.setattr(AsyncWriter, "_write_offloads", staticmethod(delayed_write))
    first, second = torch.nn.Linear(4, 4, bias=False), torch.nn.Linear(4, 4, bias=False)
    if shared_kind == "parameter":
        second.weight = first.weight
        storage, name = "_parameters", "weight"
    else:
        shared = torch.arange(4.0)
        first.register_buffer("shared", shared)
        second.register_buffer("shared", shared)
        storage, name = "_buffers", "shared"
    expected = getattr(first, name).detach().clone()
    writer = AsyncWriter(max_pending_bytes=160)
    try:
        _offload(first, writer, tmp_path)
        assert started.wait(timeout=5)
        with ThreadPoolExecutor(max_workers=1) as executor:
            try:
                second_offload = executor.submit(_offload, second, writer, tmp_path)
                second_offload.result(timeout=5)
                first_handle = getattr(first, storage).offloaded_values[name]
                second_handle = getattr(second, storage).offloaded_values[name]
                first_path = Path(DiskCache.index[first_handle]["safetensors_file"])
                second_path = Path(DiskCache.index[second_handle]["safetensors_file"])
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


def test_context_aborts_incomplete_shards(tmp_path):
    writer = AsyncWriter(output_dir=tmp_path, streaming_save=True)
    with pytest.raises(RuntimeError, match="interrupted"):
        with writer:
            _offload(torch.nn.Linear(4, 4), writer, tmp_path / "cache")
            raise RuntimeError("interrupted")
    assert writer.closed
    assert not list(tmp_path.glob(f"{writer.SHARD_PREFIX}*"))
    assert not (tmp_path / writer.INDEX_NAME).exists()


@requires_gpu(1)
@pytest.mark.skipif(torch.version.cuda is None, reason="CUDA storage-reuse regression")
@pytest.mark.parametrize("streaming_save", [False, True])
@pytest.mark.parametrize("destination", ["cpu", "disk"])
def test_cuda_offload_copies_before_reusing_source_storage(
    tmp_path, streaming_save, destination
):
    model = torch.nn.Linear(1024, 1024, bias=False, device="cuda")
    torch.get_device_module()._sleep(20_000_000)
    with torch.no_grad():
        model.weight.fill_(3)
    writer = AsyncWriter(
        output_dir=tmp_path / "checkpoint", streaming_save=streaming_save
    )
    try:
        _offload(model, writer, tmp_path / "offload", destination)
        # D2H has finished before the next subgraph allocates GPU storage.
        replacement = torch.zeros((1024, 1024), device="cuda")
        writer.close()
        weight = (
            load_file(next(writer.output_dir.glob("*.safetensors")))["layer.weight"]
            if streaming_save
            else model.weight.cpu()
        )
        torch.testing.assert_close(weight, torch.full((1024, 1024), 3.0))
        assert replacement.count_nonzero() == 0
    finally:
        writer.abort()


@pytest.mark.parametrize(
    "streaming_save,destination,fail_write",
    [
        (False, "cpu", False),
        (False, "disk", False),
        (False, "disk", True),
        (True, "cpu", False),
        (True, "cpu", True),
    ],
)
@torchrun(world_size=2)
def test_distributed_offload_and_terminal_save(
    tmp_path, monkeypatch, streaming_save, destination, fail_write
):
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

        write_method = "_write_shard" if streaming_save else "_write_offloads"
        monkeypatch.setattr(AsyncWriter, write_method, staticmethod(fail))
    writer = AsyncWriter(
        output_dir=directory / "checkpoint", streaming_save=streaming_save
    )
    try:
        _offload(model, writer, directory / "offload", destination)
        if fail_write:
            with pytest.raises(RuntimeError, match="injected worker failure"):
                writer.close()
        else:
            if not streaming_save and destination == "cpu":
                # CPU offload is complete as soon as CT installs its caches.
                torch.testing.assert_close(model.weight, expected)
            writer.close()
            if streaming_save:
                assert isinstance(model._parameters, dict)
                assert model.weight.is_meta
                staged_index = writer.stage_index()
                if writer.is_source:
                    AsyncWriter.publish_index(staged_index)
                dist.barrier()
                assert (writer.output_dir / writer.INDEX_NAME).exists()
                saved = load_file(next(writer.output_dir.glob("*.safetensors")))
                dist.barrier()
                torch.testing.assert_close(saved["layer.weight"], expected)
            else:
                expected_class = (
                    DistributedDiskCache
                    if destination == "disk"
                    else DistributedCPUCache
                )
                assert type(model._parameters) is expected_class
                torch.testing.assert_close(model.weight, expected)
                model.register_parameter("packed", torch.nn.Parameter(torch.ones(2, 2)))
                torch.testing.assert_close(model.packed, torch.ones(2, 2))
    finally:
        writer.abort()


@pytest.mark.parametrize("streaming_save", [False, True])
@torchrun(world_size=2)
def test_distributed_sequential_save_uses_ct_main(
    tmp_path, streaming_save, streamed_tensors, save_after_apply, cpu_torchrun
):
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
        streaming_save=streaming_save,
        output_dir=str(directory / "checkpoint"),
    )
    try:
        run.apply_recipe_modifiers(
            DataLoader([{"input_ids": torch.tensor([[1, 2, 3, 4]])}], batch_size=None)
        )
        if streaming_save:
            payload = [streamed_tensors]
            dist.broadcast_object_list(payload, src=0)
            expected = payload[0]
            assert all(tensor.is_meta for tensor in model.state_dict().values())
        else:
            expected = {
                name: tensor.detach().cpu().clone()
                for name, tensor in model.state_dict().items()
            }
        save_after_apply(run)
        saved = {}
        for shard in (directory / "checkpoint").glob("*.safetensors"):
            saved.update(load_file(shard))
        dist.barrier()
        torch.testing.assert_close(saved, expected, rtol=0, atol=0)
    finally:
        if checkpoint := active_session().state.streaming_checkpoint_index:
            AsyncWriter.discard_index(checkpoint)
