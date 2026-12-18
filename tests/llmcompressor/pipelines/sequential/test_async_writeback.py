# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from importlib import import_module

import pytest
import torch
from compressed_tensors.offload import offload_module
from safetensors.torch import load_file
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForCausalLM,
    Gemma2Config,
    LlamaConfig,
    Qwen3MoeConfig,
)

from llmcompressor.core import active_session
from llmcompressor.entrypoints.oneshot import Oneshot
from llmcompressor.modifiers.gptq import GPTQModifier
from llmcompressor.modifiers.quantization import QuantizationModifier
from llmcompressor.pipelines.sequential.async_writer import (
    AsyncWriter,
)


@pytest.mark.parametrize("config_cls", [LlamaConfig, Gemma2Config, Qwen3MoeConfig])
@pytest.mark.parametrize("disk_offload", [False, True])
@pytest.mark.parametrize("streaming_save", [False, True])
def test_restructured_checkpoint_matches_calibrated_model(
    tmp_path,
    monkeypatch,
    config_cls,
    disk_offload,
    streaming_save,
    async_writers,
    streamed_tensors,
    save_after_apply,
):
    """Async writes retain calibrated experts, restored norms, and all saved keys."""
    torch.manual_seed(42)
    config = config_cls(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        moe_intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
        num_experts=2,
        num_experts_per_tok=1,
        tie_word_embeddings=False,
    )
    source_dir = tmp_path / "source"
    config.save_pretrained(source_dir)
    model = AutoModelForCausalLM.from_config(config, attn_implementation="eager")
    model.config.name_or_path = str(source_dir)
    if disk_offload:
        (tmp_path / "offload").mkdir()
        for module in list(model.modules()):
            if not module._parameters:
                continue
            offload_module(
                module,
                onload_device="cpu",
                offload_device="disk",
                offload_dir=tmp_path / "offload",
            )

    submitted = []
    write = AsyncWriter._write_offloads

    def track_submit(tensors_to_offload):
        submitted.extend(path for path, _ in tensors_to_offload)
        return write(tensors_to_offload)

    monkeypatch.setattr(AsyncWriter, "_write_offloads", staticmethod(track_submit))
    output_dir = tmp_path / "checkpoint"
    run = Oneshot(
        model=model,
        processor=object(),
        recipe=GPTQModifier(
            config_groups={
                "group_0": {
                    "targets": ["Linear"],
                    "weights": {
                        "num_bits": 8,
                        "type": "int",
                        "strategy": "channel",
                        "symmetric": True,
                    },
                }
            },
            ignore=["lm_head"],
        ),
        pipeline="sequential",
        layerwise_compression=True,
        streaming_save=streaming_save,
        output_dir=str(output_dir),
    )
    data = DataLoader([{"input_ids": torch.tensor([[1, 2, 3, 4]])}], batch_size=None)
    try:
        run.apply_recipe_modifiers(data)
        assert len(async_writers) == 1
        assert async_writers[0].streaming_save is streaming_save
        assert async_writers[0].closed
        expected = (
            streamed_tensors
            if streaming_save
            else {
                name: tensor.detach().cpu().clone()
                for name, tensor in model.state_dict().items()
            }
        )
        if streaming_save:
            assert all(tensor.is_meta for tensor in model.state_dict().values())
        # Disk caches have moved to retained source holders before the pipeline
        # checks for them. Ordinary disk offload must still submit async writes.
        if not streaming_save:
            assert bool(submitted) is disk_offload
        save_after_apply(run)

        index_path = output_dir / "model.safetensors.index.json"
        if streaming_save:
            index = json.loads(index_path.read_text())
            assert set(index["weight_map"]) == set(expected)
        saved = {}
        for shard in output_dir.glob("*.safetensors"):
            saved.update(load_file(shard))
        torch.testing.assert_close(saved, expected, rtol=0, atol=0)
        assert (output_dir / "config.json").is_file()
    finally:
        if checkpoint := active_session().state.streaming_checkpoint_index:
            AsyncWriter.discard_index(checkpoint)


@pytest.mark.parametrize("fail_save", [False, True])
def test_regular_offload_finishes_before_saving(
    tmp_path, monkeypatch, fail_save, async_writers
):
    config = LlamaConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
    )
    config.save_pretrained(tmp_path)
    model = AutoModelForCausalLM.from_config(config, attn_implementation="eager")
    model.config.name_or_path = str(tmp_path)
    (tmp_path / "offload").mkdir()
    for module in model.modules():
        if module._parameters:
            offload_module(
                module,
                onload_device="cpu",
                offload_device="disk",
                offload_dir=tmp_path / "offload",
            )
    run = Oneshot(
        model=model,
        processor=object(),
        recipe=QuantizationModifier(
            targets="Linear", scheme="W8A8", ignore=["lm_head"]
        ),
        pipeline="sequential",
        dataset=DataLoader(
            [{"input_ids": torch.tensor([[1, 2, 3, 4]])}], batch_size=None
        ),
    )
    observed = []

    def save(**kwargs):
        assert "async_writer" not in kwargs
        assert len(async_writers) == 1
        writer = async_writers[0]
        observed.append(writer)
        assert writer.closed
        assert not writer.streaming_save
        if fail_save:
            raise RuntimeError("injected save failure")

    monkeypatch.setattr(
        import_module("llmcompressor.entrypoints.oneshot"), "post_process", save
    )
    if fail_save:
        with pytest.raises(RuntimeError, match="injected save failure"):
            run()
    else:
        run()
    assert observed == async_writers
    assert async_writers[0].closed
    for module in model.modules():
        for cache in (module._parameters, module._buffers):
            assert not hasattr(cache, "async_writer")
    assert all(not tensor.is_meta for tensor in model.state_dict().values())
