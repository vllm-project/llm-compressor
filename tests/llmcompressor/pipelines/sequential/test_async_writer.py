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

from llmcompressor.entrypoints.oneshot import Oneshot
from llmcompressor.modeling.restructures.offload import subgraph_offload_modules
from llmcompressor.modifiers.quantization import QuantizationModifier
from llmcompressor.pipelines.sequential.async_writer import AsyncWriter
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


@pytest.mark.parametrize("streaming_save", [False, True])
def test_writer_owns_stable_snapshots_until_serialization(
    tmp_path, monkeypatch, streaming_save
):
    started, release = threading.Event(), threading.Event()
    write = AsyncWriter._write_atomically

    def delayed_write(*args):
        started.set()
        assert release.wait(timeout=10)
        write(*args)

    monkeypatch.setattr(AsyncWriter, "_write_atomically", staticmethod(delayed_write))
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
            writer.publish()
            index = json.loads((writer.output_dir / writer.INDEX_NAME).read_text())
            assert set(index["weight_map"]) == {"layer.weight", "layer.bias"}
            assert index["metadata"] == expected_metadata
            saved = load_file(writer.output_dir / index["weight_map"]["layer.weight"])
            torch.testing.assert_close(saved["layer.weight"], expected)
        else:
            assert type(model._parameters) is DiskCache
            assert not hasattr(model._parameters, "async_writer")
            torch.testing.assert_close(model.weight, expected)
            torch.testing.assert_close(model.scratch, torch.arange(4.0))
    finally:
        release.set()
        writer.abort()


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
    write = AsyncWriter._write_atomically

    def record(path, tensors):
        writes.append(path)
        write(path, tensors)

    monkeypatch.setattr(AsyncWriter, "_write_atomically", staticmethod(record))
    writer = AsyncWriter(
        output_dir=tmp_path / "checkpoint", streaming_save=True, max_shard_size=1000
    )
    try:
        for name, module in model.named_children():
            subgraph_offload_modules(
                {name: module},
                {name: {"onload_device": "cpu", "offload_device": "cpu"}},
                writer,
            )
        writer.close()
        writer.validate_coverage(set(expected))
        writer.publish()
        assert len(writes) == 1
        torch.testing.assert_close(load_file(writes[0]), expected, rtol=0, atol=0)
    finally:
        writer.abort()


def test_backpressure_precedes_next_subgraph_snapshot(tmp_path, monkeypatch):
    started, release = threading.Event(), threading.Event()
    write = AsyncWriter._write_atomically

    def delayed(*args):
        started.set()
        assert release.wait(timeout=10)
        write(*args)

    monkeypatch.setattr(AsyncWriter, "_write_atomically", staticmethod(delayed))
    writer = AsyncWriter(max_queued_batches=1)
    try:
        for index in range(2):
            _offload(torch.nn.Linear(4, 4), writer, tmp_path / str(index))
        assert started.wait(timeout=5)
        next_module = torch.nn.Linear(4, 4)
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(_offload, next_module, writer, tmp_path / "next")
            try:
                with pytest.raises(TimeoutError):
                    future.result(timeout=0.1)
                assert not isinstance(next_module._parameters, (CPUCache, DiskCache))
            finally:
                release.set()
            future.result(timeout=5)
        writer.close()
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

        monkeypatch.setattr(AsyncWriter, "_write_batch", staticmethod(fail))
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
                writer.publish()
                dist.barrier()
                assert (writer.output_dir / writer.INDEX_NAME).exists()
                saved = load_file(next(writer.output_dir.glob("*.safetensors")))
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
    tmp_path, streaming_save, streamed_tensors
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
                name: tensor.clone() for name, tensor in model.state_dict().items()
            }
        model.save_pretrained(directory / "checkpoint")
        saved = {}
        for shard in (directory / "checkpoint").glob("*.safetensors"):
            saved.update(load_file(shard))
        torch.testing.assert_close(saved, expected, rtol=0, atol=0)
    finally:
        if checkpoint := getattr(run.model, AsyncWriter.MODEL_ATTRIBUTE, None):
            checkpoint.abort()
