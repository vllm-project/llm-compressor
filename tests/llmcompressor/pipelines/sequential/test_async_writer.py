# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
from compressed_tensors.offload import update_offload_parameter
from safetensors.torch import load_file
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, LlamaConfig

from llmcompressor.entrypoints.oneshot import Oneshot
from llmcompressor.modifiers.quantization import QuantizationModifier
from llmcompressor.pipelines.sequential.async_cache import (
    AsyncDiskCache,
    offload_module,
)
from llmcompressor.pipelines.sequential.async_writer import AsyncWriter
from tests.testing_utils import torchrun


@pytest.mark.parametrize("streaming_save", [False, True])
def test_cache_waits_for_stable_snapshot(tmp_path, monkeypatch, streaming_save):
    started, release = threading.Event(), threading.Event()
    write = AsyncWriter._write_atomically

    def delayed_write(*args):
        started.set()
        assert release.wait(timeout=10)
        write(*args)

    monkeypatch.setattr(AsyncWriter, "_write_atomically", staticmethod(delayed_write))
    tensor = torch.arange(8.0)
    writer = AsyncWriter(
        output_dir=tmp_path / "checkpoint", streaming_save=streaming_save
    )
    try:
        with writer.batch():
            cache = AsyncDiskCache.from_mapping(
                {"weight": tensor},
                onload_device="cpu",
                offload_dir=tmp_path / "offload",
                async_writer=writer,
                module_name="layer",
            )
        tensor.add_(100)
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(lambda: cache["weight"])
            try:
                assert started.wait(timeout=5)
                assert not future.done()
            finally:
                release.set()
            torch.testing.assert_close(future.result(timeout=5), torch.arange(8.0))
    finally:
        release.set()
        writer.abort()


def test_streamed_update_preserves_shard_neighbors_and_nonpersistent_buffers(tmp_path):
    model = torch.nn.Linear(4, 4)
    model.register_buffer("scratch", torch.arange(4.0), persistent=False)
    expected_bias = model.bias.detach().clone()
    writer = AsyncWriter(output_dir=tmp_path / "checkpoint", streaming_save=True)
    try:
        with writer.batch():
            offload_module(
                model,
                async_writer=writer,
                module_name="layer",
                onload_device="cpu",
                offload_device="disk",
                offload_dir=tmp_path / "offload",
            )
        writer.wait_all()
        update_offload_parameter(model, "weight", torch.ones(4, 4))
        torch.testing.assert_close(model.scratch, torch.arange(4.0))
        writer.validate_coverage({"layer.weight", "layer.bias"})
        writer.publish()
        index = json.loads(
            (tmp_path / "checkpoint/model.safetensors.index.json").read_text()
        )
        assert set(index["weight_map"]) == {"layer.weight", "layer.bias"}
        shard = tmp_path / "checkpoint" / index["weight_map"]["layer.weight"]
        saved = load_file(shard)
        torch.testing.assert_close(saved["layer.weight"], torch.ones(4, 4))
        torch.testing.assert_close(saved["layer.bias"], expected_bias)
    finally:
        writer.abort()


def test_backpressure_reserves_capacity_before_snapshotting_next_batch(
    tmp_path, monkeypatch
):
    started, release, producer_started, producer_entered = (
        threading.Event(),
        threading.Event(),
        threading.Event(),
        threading.Event(),
    )
    write = AsyncWriter._write_atomically

    def delayed_write(*args):
        started.set()
        assert release.wait(timeout=10)
        write(*args)

    monkeypatch.setattr(AsyncWriter, "_write_atomically", staticmethod(delayed_write))
    writer = AsyncWriter()
    try:
        for index in range(2):
            with writer.batch():
                writer.write_tensor(
                    "weight",
                    torch.ones(4),
                    cache_path=str(tmp_path / f"{index}.safetensors"),
                )
            assert started.wait(timeout=5)

        def produce():
            producer_started.set()
            with writer.batch():
                producer_entered.set()

        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(produce)
            try:
                assert producer_started.wait(timeout=5)
                assert not producer_entered.wait(timeout=0.1)
            finally:
                release.set()
            future.result(timeout=5)
        writer.flush()
    finally:
        release.set()
        writer.close()


@pytest.mark.parametrize("streaming_save", [False, True])
@pytest.mark.parametrize("fail_write", [False, True])
@torchrun(world_size=2)
def test_distributed_cache_writer(tmp_path, monkeypatch, streaming_save, fail_write):
    if not dist.is_initialized():
        dist.init_process_group(backend="gloo")
    group = dist.new_group(backend="gloo")
    paths = [str(tmp_path) if dist.get_rank() == 0 else None]
    dist.broadcast_object_list(paths, src=0)
    directory = Path(paths[0])
    writer = AsyncWriter(
        output_dir=directory / "checkpoint", streaming_save=streaming_save
    )
    if fail_write and dist.get_rank() == 0:

        def fail(*args):
            raise OSError("injected write failure")

        monkeypatch.setattr(AsyncWriter, "_write_atomically", staticmethod(fail))
    model = torch.nn.Linear(4, 4)
    try:
        with writer.batch():
            offload_module(
                model,
                async_writer=writer,
                module_name="layer",
                onload_device="cpu",
                offload_device="disk",
                offload_dir=directory / "offload",
            )
        if fail_write:
            # Streaming tensors are still in a partial shard until wait_all().
            try:
                writer.wait_all()
            except RuntimeError:
                pass
            with pytest.raises(RuntimeError, match="rank 0:"):
                writer.flush_distributed(group)
        else:
            writer.wait_all()
            writer.flush_distributed(group)
            weight = model.weight
            expected = weight.clone()
            dist.broadcast(expected, src=0)
            torch.testing.assert_close(weight, expected)
            if streaming_save:
                writer.validate_coverage({"layer.weight", "layer.bias"})
                writer.publish()
    finally:
        writer.abort()
        dist.destroy_process_group(group)


@pytest.mark.parametrize("streaming_save", [False, True])
@torchrun(world_size=2)
def test_distributed_sequential_save_uses_ct_main(tmp_path, streaming_save):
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
    data = DataLoader([{"input_ids": torch.tensor([[1, 2, 3, 4]])}], batch_size=None)
    try:
        run.apply_recipe_modifiers(data)
        expected = {name: tensor.clone() for name, tensor in model.state_dict().items()}
        model.save_pretrained(directory / "checkpoint", _async_writer=run.async_writer)
        saved = {}
        for shard in (directory / "checkpoint").glob("*.safetensors"):
            saved.update(load_file(shard))
        torch.testing.assert_close(saved, expected, rtol=0, atol=0)
    finally:
        if run.async_writer is not None:
            run.async_writer.abort()
