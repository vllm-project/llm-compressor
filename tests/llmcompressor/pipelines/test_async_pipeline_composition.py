# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from copy import deepcopy
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
from compressed_tensors.offload import offload_module, update_offload_parameter
from safetensors.torch import load_file, save_file
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, HfArgumentParser, LlamaConfig
from transformers.utils import PushToHubMixin

from llmcompressor.args import ModelArguments
from llmcompressor.core import LifecycleCallbacks, active_session
from llmcompressor.entrypoints.oneshot import Oneshot, oneshot
from llmcompressor.modifiers import Modifier
from llmcompressor.modifiers.quantization import QuantizationModifier
from llmcompressor.pipelines.sequential.async_writer import (
    AsyncWriter,
)
from tests.testing_utils import torchrun


class _Processor(PushToHubMixin):
    def save_pretrained(self, directory):
        (Path(directory) / "processor.marker").touch()


@pytest.mark.parametrize("size", [None, "subgraph", "20GB", "1000"])
def test_shard_size_argument_parses_for_command_line(size):
    args = ["--model", "example"]
    if size is not None:
        args.extend(["--max_shard_size", size])
    model_args = HfArgumentParser(ModelArguments).parse_args_into_dataclasses(args)[0]
    assert model_args.max_shard_size == (size or "subgraph")


class _IncrementWeights(Modifier):
    increment: float = 1.0

    def on_initialize(self, state, **kwargs):
        return True

    def on_sequential_epoch_end(self, state, event, modules, **kwargs):
        with torch.no_grad():
            for module in modules.values():
                if "weight" in module._parameters:
                    update_offload_parameter(
                        module, "weight", module.weight + self.increment
                    )


class _FinalizeWeights(_IncrementWeights):
    def on_finalize(self, state, **kwargs):
        layer = state.model.model.layers[0].self_attn.q_proj
        update_offload_parameter(layer, "weight", layer.weight + self.increment)
        return True


class _CalibrationEndWeights(_IncrementWeights):
    def on_calibration_end(self, state, event, **kwargs):
        layer = state.model.model.layers[0].self_attn.q_proj
        update_offload_parameter(layer, "weight", layer.weight + self.increment)


@pytest.fixture
def composition_model(tmp_path):
    torch.manual_seed(42)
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
    config.save_pretrained(tmp_path / "source")
    model = AutoModelForCausalLM.from_config(config, attn_implementation="eager")
    model.config.name_or_path = str(tmp_path / "source")
    return model


@pytest.mark.parametrize("streaming_save", [False, True])
@pytest.mark.parametrize("disk_offload", [False, True])
@pytest.mark.parametrize(
    "pipeline,passes",
    [
        ("sequential", (True,)),
        ("basic", (True,)),
        (None, (True,)),
        ("datafree", (False,)),
        (None, (False,)),
        ("independent", (True, True)),
        ("independent", (False, True)),
        ("independent", (True, False)),
        ("independent", (False, False)),
    ],
)
def test_only_final_sequential_pass_streams_checkpoint(
    tmp_path,
    monkeypatch,
    composition_model,
    pipeline,
    passes,
    disk_offload,
    streaming_save,
    async_writers,
    streamed_tensors,
    save_after_apply,
):
    model = composition_model
    original = model.model.layers[0].self_attn.q_proj.weight.detach().cpu().clone()
    if disk_offload:
        (tmp_path / "offload").mkdir()
        for module in model.modules():
            if module._parameters:
                offload_module(
                    module,
                    onload_device="cpu",
                    offload_device="disk",
                    offload_dir=tmp_path / "offload",
                )
    writes = []
    save = AsyncWriter.save
    offload = AsyncWriter.offload

    def record_save(self, *args, **kwargs):
        writes.append(True)
        return save(self, *args, **kwargs)

    def record_offload(self, *args, **kwargs):
        writes.append(False)
        return offload(self, *args, **kwargs)

    monkeypatch.setattr(AsyncWriter, "save", record_save)
    monkeypatch.setattr(AsyncWriter, "offload", record_offload)
    output_dir = tmp_path / "checkpoint"
    modifiers = [
        _IncrementWeights(requires_calibration_data=needs_data, increment=index + 1)
        for index, needs_data in enumerate(passes)
    ]
    run = Oneshot(
        model=model,
        processor=object(),
        recipe=modifiers,
        pipeline=pipeline,
        # Data-free final passes keep their ordinary compression/save behavior.
        layerwise_compression=passes[-1],
        streaming_save=streaming_save,
        output_dir=str(output_dir),
    )
    data = DataLoader([{"input_ids": torch.tensor([[1, 2, 3, 4]])}], batch_size=None)
    try:
        run.apply_recipe_modifiers(data)
        checkpoint_ready = streaming_save and passes[-1]
        expected = (
            streamed_tensors
            if checkpoint_ready
            else {
                name: tensor.detach().cpu().clone()
                for name, tensor in model.state_dict().items()
            }
        )
        torch.testing.assert_close(
            expected["model.layers.0.self_attn.q_proj.weight"],
            original + sum(range(1, len(passes) + 1)),
        )
        checkpoint = active_session().state.streaming_checkpoint_index
        assert (checkpoint is not None) is checkpoint_ready
        assert len(async_writers) == sum(passes)
        assert all(writer.closed for writer in async_writers)
        assert any(writes) is checkpoint_ready
        if checkpoint_ready:
            assert all(tensor.is_meta for tensor in model.state_dict().values())
        if not any(passes):
            assert writes == []
        if disk_offload and streaming_save and passes == (True, True):
            first_checkpoint_write = writes.index(True)
            assert first_checkpoint_write > 0
            assert all(writes[first_checkpoint_write:])

        save_after_apply(run)
        index = output_dir / "model.safetensors.index.json"
        assert index.exists() is checkpoint_ready
        if checkpoint_ready:
            assert set(json.loads(index.read_text())["weight_map"]) == set(expected)
        saved = {}
        for shard in output_dir.glob("*.safetensors"):
            saved.update(load_file(shard))
        torch.testing.assert_close(saved, expected, rtol=0, atol=0)
    finally:
        if checkpoint := active_session().state.streaming_checkpoint_index:
            AsyncWriter.discard_index(checkpoint)


@pytest.mark.parametrize(
    "pipeline,max_shard_size",
    [
        ("sequential", None),
        ("sequential", 1000),
        ("sequential", "1000"),
        ("sequential", "1KB"),
        ("sequential", "20GB"),
        ("basic", "subgraph"),
        ("independent", "20GB"),
    ],
)
def test_oneshot_streaming_shard_size(
    tmp_path, composition_model, streamed_tensors, pipeline, max_shard_size
):
    output_dir = tmp_path / "checkpoint"
    recipe = [_IncrementWeights(requires_calibration_data=True)]
    if pipeline == "independent":
        recipe.append(_IncrementWeights(requires_calibration_data=True))
    size_args = {} if max_shard_size is None else {"max_shard_size": max_shard_size}
    oneshot(
        model=composition_model,
        processor=_Processor(),
        recipe=recipe,
        dataset=DataLoader(
            [{"input_ids": torch.tensor([[1, 2, 3, 4]])}], batch_size=None
        ),
        pipeline=pipeline,
        streaming_save=True,
        layerwise_compression=True,
        output_dir=str(output_dir),
        **size_args,
    )

    index = json.loads((output_dir / AsyncWriter.INDEX_NAME).read_text())
    weight_map = index["weight_map"]
    filenames = set(weight_map.values())
    if pipeline == "sequential" and max_shard_size is None:
        layer_shards = [
            {path for name, path in weight_map.items() if name.startswith(prefix)}
            for prefix in ("model.layers.0.", "model.layers.1.")
        ]
        assert all(len(paths) == 1 for paths in layer_shards)
        assert layer_shards[0] != layer_shards[1]
    elif max_shard_size in (1000, "1000", "1KB"):
        assert len(filenames) > 1
    else:
        assert len(filenames) == 1

    saved = {}
    for filename in filenames:
        tensors = load_file(output_dir / filename)
        if max_shard_size in (1000, "1000", "1KB"):
            size = sum(t.numel() * t.element_size() for t in tensors.values())
            assert size <= 1000 or len(tensors) == 1
        saved.update(tensors)
    torch.testing.assert_close(saved, streamed_tensors, rtol=0, atol=0)


@pytest.mark.parametrize("pipeline", ["sequential", "basic", "independent", None])
def test_final_sequential_checkpoint_requires_layerwise_compression(
    tmp_path, composition_model, pipeline
):
    run = Oneshot(
        model=composition_model,
        processor=object(),
        recipe=[_IncrementWeights(requires_calibration_data=True)],
        pipeline=pipeline,
        streaming_save=True,
        layerwise_compression=False,
        output_dir=str(tmp_path / "checkpoint"),
    )
    try:
        with pytest.raises(ValueError, match="layerwise_compression=True"):
            run.apply_recipe_modifiers(
                DataLoader(
                    [{"input_ids": torch.tensor([[1, 2, 3, 4]])}], batch_size=None
                )
            )
    finally:
        if checkpoint := active_session().state.streaming_checkpoint_index:
            AsyncWriter.discard_index(checkpoint)


@pytest.mark.parametrize("final_needs_data", [False, True])
@pytest.mark.parametrize("streaming_save", [False, True])
def test_transform_then_quantization_saves_final_weights(
    tmp_path,
    composition_model,
    final_needs_data,
    streaming_save,
    streamed_tensors,
    save_after_apply,
):
    from tests.llmcompressor.pipelines.test_transform_quantization import (
        _make_quantizer,
        _make_transform,
    )

    quantizer = (
        _make_quantizer("GPTQ")
        if final_needs_data
        else QuantizationModifier(
            config_groups={
                "group_0": {
                    "targets": ["model.layers.0.self_attn.q_proj"],
                    "weights": {"num_bits": 4, "strategy": "channel"},
                }
            }
        )
    )
    output_dir = tmp_path / "checkpoint"
    run = Oneshot(
        model=composition_model,
        processor=object(),
        recipe=[_make_transform("SmoothQuant"), quantizer],
        pipeline="independent",
        layerwise_compression=True,
        streaming_save=streaming_save,
        output_dir=str(output_dir),
    )
    try:
        run.apply_recipe_modifiers(
            DataLoader([{"input_ids": torch.tensor([[1, 2, 3, 4]])}], batch_size=None)
        )
        checkpoint = active_session().state.streaming_checkpoint_index
        assert (checkpoint is not None) is (streaming_save and final_needs_data)
        save_after_apply(run)
        saved = {}
        for shard in output_dir.glob("*.safetensors"):
            saved.update(load_file(shard))
        expected = (
            streamed_tensors
            if checkpoint is not None
            else {
                name: tensor.detach().cpu().clone()
                for name, tensor in run.model.state_dict().items()
            }
        )
        torch.testing.assert_close(saved, expected, rtol=0, atol=0)
    finally:
        if checkpoint := active_session().state.streaming_checkpoint_index:
            AsyncWriter.discard_index(checkpoint)


@pytest.mark.parametrize("streaming_save", [False, True])
@pytest.mark.parametrize("at_finalization", [False, True])
def test_streamed_shards_are_final_before_end_callbacks(
    tmp_path,
    composition_model,
    streaming_save,
    at_finalization,
    async_writers,
    save_after_apply,
):
    model = composition_model
    layer = model.model.layers[0].self_attn.q_proj
    original = layer.weight.detach().clone()
    modifier = _FinalizeWeights if at_finalization else _CalibrationEndWeights
    run = Oneshot(
        model=model,
        processor=object(),
        recipe=modifier(requires_calibration_data=True),
        pipeline="sequential",
        streaming_save=streaming_save,
        layerwise_compression=True,
        output_dir=str(tmp_path / "checkpoint"),
    )
    try:
        data = DataLoader(
            [{"input_ids": torch.tensor([[1, 2, 3, 4]])}], batch_size=None
        )
        run.apply_recipe_modifiers(data)
        if streaming_save:
            assert layer.weight.is_meta
        else:
            torch.testing.assert_close(layer.weight, original + 2)
        save_after_apply(run)
        saved = {}
        for shard in (tmp_path / "checkpoint").glob("*.safetensors"):
            saved.update(load_file(shard))
        torch.testing.assert_close(
            saved["model.layers.0.self_attn.q_proj.weight"],
            original + (1 if streaming_save else 2),
        )
        assert all(writer.closed for writer in async_writers)
    finally:
        if checkpoint := active_session().state.streaming_checkpoint_index:
            AsyncWriter.discard_index(checkpoint)


@pytest.mark.parametrize("streaming_save", [False, True])
@pytest.mark.parametrize("fail_save", [False, True])
def test_stage_checkpoint_and_metadata_share_destination(
    tmp_path,
    monkeypatch,
    composition_model,
    streaming_save,
    fail_save,
    async_writers,
    streamed_tensors,
):
    from importlib import import_module

    output_dir = tmp_path / "checkpoint"
    stage_dir = output_dir / "quant_stage"
    run = Oneshot(
        model=composition_model,
        processor=_Processor(),
        recipe="""
quant_stage:
    quantization_modifiers:
        QuantizationModifier:
            requires_calibration_data: true
            targets: Linear
            scheme: W8A8
            ignore: [lm_head]
""",
        stage="quant_stage",
        pipeline="independent",
        streaming_save=streaming_save,
        layerwise_compression=True,
        output_dir=str(output_dir),
        dataset=DataLoader(
            [{"input_ids": torch.tensor([[1, 2, 3, 4]])}], batch_size=None
        ),
    )
    if fail_save:

        def fail(*args, **kwargs):
            raise RuntimeError("injected metadata save failure")

        module_name = (
            "llmcompressor.entrypoints.utils"
            if streaming_save
            else "llmcompressor.transformers.compression.compressed_tensors_utils"
        )
        monkeypatch.setattr(import_module(module_name), "resave_config", fail)
        with pytest.raises(RuntimeError, match="injected metadata save failure"):
            run()
        assert not (stage_dir / AsyncWriter.INDEX_NAME).exists()
        assert not list(stage_dir.glob(f"{AsyncWriter.SHARD_PREFIX}*"))
    else:
        run()
        assert (stage_dir / "config.json").is_file()
        assert (stage_dir / "processor.marker").is_file()
        assert (stage_dir / AsyncWriter.INDEX_NAME).exists() is streaming_save
        saved = {}
        for shard in stage_dir.glob("*.safetensors"):
            saved.update(load_file(shard))
        expected = (
            streamed_tensors
            if streaming_save
            else {
                name: tensor.detach().clone()
                for name, tensor in run.model.state_dict().items()
            }
        )
        torch.testing.assert_close(saved, expected, rtol=0, atol=0)
    assert run.output_dir == str(output_dir)
    assert len(async_writers) == 1
    assert all(writer.closed for writer in async_writers)
    assert not list(output_dir.glob("*.safetensors"))


@pytest.mark.parametrize("streaming_save", [False, True])
def test_pipeline_failure_stops_its_writer(
    tmp_path, monkeypatch, composition_model, streaming_save, async_writers
):
    run = Oneshot(
        model=composition_model,
        processor=object(),
        recipe=_IncrementWeights(requires_calibration_data=True),
        pipeline="sequential",
        streaming_save=streaming_save,
        layerwise_compression=True,
        output_dir=str(tmp_path / "checkpoint"),
    )

    def fail():
        raise RuntimeError("injected calibration-end failure")

    monkeypatch.setattr(LifecycleCallbacks, "calibration_end", fail)
    with pytest.raises(RuntimeError, match="injected calibration-end failure"):
        run.apply_recipe_modifiers(
            DataLoader([{"input_ids": torch.tensor([[1, 2, 3, 4]])}], batch_size=None)
        )
    assert len(async_writers) == 1
    assert async_writers[0].closed
    assert active_session().state.streaming_checkpoint_index is None
    assert not list((tmp_path / "checkpoint").glob(f"{AsyncWriter.SHARD_PREFIX}*"))
    for module in run.model.modules():
        for cache in (module._parameters, module._buffers):
            assert not hasattr(cache, "async_writer")


def test_streaming_save_rejects_other_destination_without_losing_shards(
    tmp_path, composition_model, save_after_apply
):
    output_dir = tmp_path / "checkpoint"
    run = Oneshot(
        model=composition_model,
        processor=object(),
        recipe=_IncrementWeights(requires_calibration_data=True),
        pipeline="sequential",
        streaming_save=True,
        layerwise_compression=True,
        output_dir=str(output_dir),
    )
    try:
        run.apply_recipe_modifiers(
            DataLoader([{"input_ids": torch.tensor([[1, 2, 3, 4]])}], batch_size=None)
        )
        with pytest.raises(ValueError, match="must be saved to"):
            save_after_apply(run, tmp_path / "other")
        save_after_apply(run)
        assert (output_dir / AsyncWriter.INDEX_NAME).is_file()
    finally:
        if checkpoint := active_session().state.streaming_checkpoint_index:
            AsyncWriter.discard_index(checkpoint)


@pytest.mark.parametrize("original_generation_config", [False, True])
def test_oneshot_streaming_publishes_without_model_save_pretrained(
    tmp_path, monkeypatch, composition_model, original_generation_config
):
    from llmcompressor.entrypoints import utils

    output_dir = tmp_path / "checkpoint"
    generation_config = '{"do_sample": true, "temperature": 0.4}'
    if original_generation_config:
        (tmp_path / "source" / "generation_config.json").write_text(generation_config)
    composition_model.generation_config.do_sample = True
    composition_model.generation_config.temperature = 0.7
    run = Oneshot(
        model=composition_model,
        processor=_Processor(),
        recipe=QuantizationModifier(targets="Linear", scheme="W8A8"),
        pipeline="sequential",
        streaming_save=True,
        layerwise_compression=True,
        output_dir=str(output_dir),
        dataset=DataLoader(
            [{"input_ids": torch.tensor([[1, 2, 3, 4]])}], batch_size=None
        ),
    )

    def fail(*args, **kwargs):
        raise AssertionError("Streaming must not call model.save_pretrained")

    save_metadata = utils._save_streaming_metadata

    def after_finalize(*args, **kwargs):
        assert active_session().lifecycle.finalized
        return save_metadata(*args, **kwargs)

    monkeypatch.setattr(run.model, "save_pretrained", fail)
    monkeypatch.setattr(utils, "_save_streaming_metadata", after_finalize)
    run()
    assert not hasattr(run.model, "_llmcompressor_checkpoint")
    assert (output_dir / AsyncWriter.INDEX_NAME).is_file()
    saved_generation_config = output_dir / "generation_config.json"
    assert saved_generation_config.is_file()
    if original_generation_config:
        assert saved_generation_config.read_text() == generation_config
    assert (output_dir / "processor.marker").is_file()
    reloaded = AutoModelForCausalLM.from_pretrained(output_dir, local_files_only=True)
    assert reloaded.config.quantization_config is not None
    assert reloaded.generation_config.temperature == (
        0.4 if original_generation_config else 0.7
    )


def test_streaming_saves_custom_model_code(
    tmp_path, monkeypatch, composition_model, save_after_apply
):
    from importlib import import_module

    (tmp_path / "custom_llama.py").write_text(
        "from transformers import LlamaForCausalLM\n"
        "class CustomLlama(LlamaForCausalLM):\n"
        "    pass\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    model_class = import_module("custom_llama").CustomLlama
    model_class.register_for_auto_class("AutoModelForCausalLM")
    config = composition_model.config
    config.auto_map = {"AutoModelForCausalLM": "custom_llama.CustomLlama"}
    config.save_pretrained(tmp_path / "source")
    output_dir = tmp_path / "checkpoint"
    run = Oneshot(
        model=model_class(config),
        processor=object(),
        recipe=_IncrementWeights(requires_calibration_data=True),
        pipeline="sequential",
        streaming_save=True,
        layerwise_compression=True,
        output_dir=str(output_dir),
    )
    run.apply_recipe_modifiers(
        DataLoader([{"input_ids": torch.tensor([[1, 2, 3, 4]])}], batch_size=None)
    )
    save_after_apply(run)
    assert (output_dir / "custom_llama.py").is_file()
    reloaded = AutoModelForCausalLM.from_pretrained(
        output_dir, trust_remote_code=True, local_files_only=True
    )
    assert reloaded.__class__.__name__ == "CustomLlama"


def test_datafree_final_pass_still_uses_ordinary_save(
    tmp_path, monkeypatch, composition_model
):
    output_dir = tmp_path / "checkpoint"
    run = Oneshot(
        model=composition_model,
        processor=_Processor(),
        recipe=_IncrementWeights(requires_calibration_data=False),
        pipeline="datafree",
        streaming_save=True,
        output_dir=str(output_dir),
        dataset=DataLoader(
            [{"input_ids": torch.tensor([[1, 2, 3, 4]])}], batch_size=None
        ),
    )
    save = run.model.save_pretrained
    calls = []

    def record(*args, **kwargs):
        calls.append(True)
        return save(*args, **kwargs)

    monkeypatch.setattr(run.model, "save_pretrained", record)
    run()
    assert calls == [True]
    assert (output_dir / "model.safetensors").is_file()
    assert (output_dir / "processor.marker").is_file()


def test_streaming_copies_unloaded_mtp(
    tmp_path, monkeypatch, composition_model, save_after_apply
):
    from llmcompressor.entrypoints import utils

    mtp_name = "model.mtp.layers.0.projection.weight"
    mtp_tensor = torch.arange(4.0).reshape(2, 2)
    mtp_source = tmp_path / "source_mtp.safetensors"
    save_file({mtp_name: mtp_tensor}, mtp_source)
    monkeypatch.setattr(utils, "has_mtp_in_checkpoint", lambda model: True)
    monkeypatch.setattr(
        utils,
        "validate_mtp_copy_source",
        lambda model: ({mtp_name: (str(mtp_source), None)}, ["mtp"]),
    )
    output_dir = tmp_path / "checkpoint"
    run = Oneshot(
        model=composition_model,
        processor=object(),
        recipe=QuantizationModifier(targets="Linear", scheme="W8A8"),
        pipeline="sequential",
        streaming_save=True,
        layerwise_compression=True,
        output_dir=str(output_dir),
    )
    run.apply_recipe_modifiers(
        DataLoader([{"input_ids": torch.tensor([[1, 2, 3, 4]])}], batch_size=None)
    )
    save_after_apply(run)
    index = json.loads((output_dir / AsyncWriter.INDEX_NAME).read_text())
    assert index["weight_map"][mtp_name] == "model_mtp.safetensors"
    torch.testing.assert_close(
        load_file(output_dir / "model_mtp.safetensors")[mtp_name], mtp_tensor
    )
    config = json.loads((output_dir / "config.json").read_text())
    assert mtp_name.removesuffix(".weight") in config["quantization_config"]["ignore"]


def test_streaming_mtp_validation_failure_preserves_previous_checkpoint(
    tmp_path, monkeypatch, composition_model, save_after_apply
):
    from llmcompressor.entrypoints import utils

    output_dir = tmp_path / "checkpoint"
    output_dir.mkdir()
    previous_shard = output_dir / "model-streaming-previous.safetensors"
    save_file({"previous": torch.ones(1)}, previous_shard)
    previous_index = {"weight_map": {"previous": previous_shard.name}}
    index_path = output_dir / AsyncWriter.INDEX_NAME
    index_path.write_text(json.dumps(previous_index))

    monkeypatch.setattr(utils, "has_mtp_in_checkpoint", lambda model: True)

    def fail(model):
        raise ValueError("injected MTP validation failure")

    monkeypatch.setattr(utils, "validate_mtp_copy_source", fail)
    run = Oneshot(
        model=composition_model,
        processor=object(),
        recipe=_IncrementWeights(requires_calibration_data=True),
        pipeline="sequential",
        streaming_save=True,
        layerwise_compression=True,
        output_dir=str(output_dir),
    )
    run.apply_recipe_modifiers(
        DataLoader([{"input_ids": torch.tensor([[1, 2, 3, 4]])}], batch_size=None)
    )
    with pytest.raises(ValueError, match="injected MTP validation failure"):
        save_after_apply(run)
    assert json.loads(index_path.read_text()) == previous_index
    assert list(output_dir.glob("*.safetensors")) == [previous_shard]


def test_streaming_metadata_save_does_not_read_consumed_tensors(
    tmp_path, monkeypatch, composition_model, streamed_tensors, save_after_apply
):
    from importlib import import_module

    compression = import_module(
        "llmcompressor.transformers.compression.compressed_tensors_utils"
    )

    def fail_if_retying(*args, **kwargs):
        raise AssertionError("Streaming must not compare consumed embedding values")

    monkeypatch.setattr(compression, "_retie_embeddings", fail_if_retying)
    model = composition_model
    model.register_buffer("scratch", torch.arange(4.0), persistent=False)
    output_dir = tmp_path / "checkpoint"
    run = Oneshot(
        model=model,
        processor=object(),
        recipe=_IncrementWeights(requires_calibration_data=True),
        pipeline="sequential",
        streaming_save=True,
        layerwise_compression=True,
        output_dir=str(output_dir),
    )
    try:
        run.apply_recipe_modifiers(
            DataLoader([{"input_ids": torch.tensor([[1, 2, 3, 4]])}], batch_size=None)
        )
        assert all(tensor.is_meta for tensor in model.state_dict().values())
        assert model.scratch.is_meta
        assert not (tmp_path / ".checkpoint-offload").exists()
        save_after_apply(run)
        saved = {}
        for shard in output_dir.glob("*.safetensors"):
            saved.update(load_file(shard))
        assert "scratch" not in saved
        torch.testing.assert_close(saved, streamed_tensors, rtol=0, atol=0)
    finally:
        if checkpoint := active_session().state.streaming_checkpoint_index:
            AsyncWriter.discard_index(checkpoint)


@pytest.mark.parametrize("pipeline", ["sequential", "datafree"])
@pytest.mark.parametrize("streaming_save", [False, True])
def test_reloaded_checkpoint_can_run_another_pipeline(
    tmp_path,
    composition_model,
    pipeline,
    streaming_save,
    streamed_tensors,
    save_after_apply,
):
    data = DataLoader([{"input_ids": torch.tensor([[1, 2, 3, 4]])}], batch_size=None)
    first_dir = tmp_path / "first"
    first = Oneshot(
        model=composition_model,
        processor=object(),
        recipe=_IncrementWeights(requires_calibration_data=True),
        pipeline="sequential",
        streaming_save=True,
        layerwise_compression=True,
        output_dir=str(first_dir),
    )
    first.apply_recipe_modifiers(data)
    save_after_apply(first)
    previous = active_session().state.streaming_checkpoint_index
    # Streaming consumes the model's weights; a later run reloads the checkpoint.
    model = AutoModelForCausalLM.from_pretrained(first_dir, attn_implementation="eager")
    streamed_tensors.clear()
    output_dir = tmp_path / "second"
    run = Oneshot(
        model=model,
        processor=object(),
        recipe=_IncrementWeights(requires_calibration_data=pipeline == "sequential"),
        pipeline=pipeline,
        streaming_save=streaming_save,
        layerwise_compression=pipeline == "sequential",
        output_dir=str(output_dir),
    )
    try:
        run.apply_recipe_modifiers(data)
        checkpoint = active_session().state.streaming_checkpoint_index
        assert checkpoint is not previous
        assert (checkpoint is not None) is (streaming_save and pipeline == "sequential")
        expected = (
            streamed_tensors
            if checkpoint is not None
            else {
                name: tensor.detach().clone()
                for name, tensor in run.model.state_dict().items()
            }
        )
        buffers = {
            f"{name}.{buffer}": getattr(module, buffer).clone()
            for name, module in run.model.named_modules()
            for buffer in module._non_persistent_buffers_set
        }
        save_after_apply(run)
        saved = {}
        for shard in output_dir.glob("*.safetensors"):
            saved.update(load_file(shard))
        torch.testing.assert_close(saved, expected, rtol=0, atol=0)
        for name, module in run.model.named_modules():
            for buffer in module._non_persistent_buffers_set:
                if checkpoint is not None:
                    assert getattr(module, buffer).is_meta
                else:
                    torch.testing.assert_close(
                        getattr(module, buffer), buffers[f"{name}.{buffer}"]
                    )
        assert (first_dir / AsyncWriter.INDEX_NAME).is_file()
    finally:
        if checkpoint := active_session().state.streaming_checkpoint_index:
            AsyncWriter.discard_index(checkpoint)


@torchrun(world_size=2)
def test_distributed_wrappers_share_final_checkpoint_policy(
    tmp_path, composition_model, streamed_tensors, save_after_apply
):
    if not dist.is_initialized():
        dist.init_process_group(backend="gloo")
    directories = [str(tmp_path) if dist.get_rank() == 0 else None]
    dist.broadcast_object_list(directories, src=0)

    for index, (pipeline, passes) in enumerate(
        [
            ("basic", (True,)),
            ("independent", (True, True)),
            ("independent", (False, True)),
            ("independent", (True, False)),
        ]
    ):
        streamed_tensors.clear()
        model = deepcopy(composition_model)
        output_dir = Path(directories[0]) / f"checkpoint-{index}"
        run = Oneshot(
            model=model,
            processor=object(),
            pipeline=pipeline,
            recipe=[
                _IncrementWeights(requires_calibration_data=needs_data)
                for needs_data in passes
            ],
            layerwise_compression=passes[-1],
            streaming_save=True,
            output_dir=str(output_dir),
        )
        try:
            run.apply_recipe_modifiers(
                DataLoader(
                    [{"input_ids": torch.tensor([[1, 2, 3, 4]])}], batch_size=None
                )
            )
            checkpoint = active_session().state.streaming_checkpoint_index
            assert (checkpoint is not None) is passes[-1]
            if checkpoint is not None:
                payload = [streamed_tensors]
                dist.broadcast_object_list(payload, src=0)
                expected = payload[0]
            else:
                expected = {
                    name: tensor.detach().cpu().clone()
                    for name, tensor in model.state_dict().items()
                }
            save_after_apply(run)
            assert (output_dir / "model.safetensors.index.json").exists() is passes[-1]
            saved = {}
            for shard in output_dir.glob("*.safetensors"):
                saved.update(load_file(shard))
            dist.barrier()
            torch.testing.assert_close(saved, expected, rtol=0, atol=0)
        finally:
            if checkpoint := active_session().state.streaming_checkpoint_index:
                AsyncWriter.discard_index(checkpoint)


@pytest.mark.parametrize("streaming_save", [False, True])
@pytest.mark.parametrize("targets", [["LlamaDecoderLayer"], ["Linear"]])
@pytest.mark.parametrize("modifier_type", ["quantization", "gptq"])
def test_subgraph_callbacks_consume_statistics_before_offload(
    tmp_path, monkeypatch, composition_model, streaming_save, targets, modifier_type
):
    from importlib import import_module

    from llmcompressor.modifiers.gptq import GPTQModifier
    from llmcompressor.modifiers.quantization.quantization.mixin import (
        _has_observer_statistics,
    )

    sequential = import_module("llmcompressor.pipelines.sequential.pipeline")
    epoch = LifecycleCallbacks.sequential_epoch_end
    end = LifecycleCallbacks.calibration_end
    offload = sequential.subgraph_offload_modules
    epochs, offloads = [], []
    model = composition_model

    def record_epoch(modules):
        epochs.append(modules)
        epoch(modules)
        assert not any(_has_observer_statistics(module) for module in modules.values())

    def record_offload(modules, *args, **kwargs):
        assert not any(_has_observer_statistics(module) for module in modules.values())
        if any(modules is entry for entry in epochs):
            offloads.append(modules)
        return offload(modules, *args, **kwargs)

    def check_end():
        assert not [
            name
            for name, module in model.named_modules()
            if _has_observer_statistics(module)
        ]
        return end()

    monkeypatch.setattr(LifecycleCallbacks, "sequential_epoch_end", record_epoch)
    monkeypatch.setattr(LifecycleCallbacks, "calibration_end", check_end)
    monkeypatch.setattr(sequential, "subgraph_offload_modules", record_offload)
    modifier = GPTQModifier if modifier_type == "gptq" else QuantizationModifier
    run = Oneshot(
        model=model,
        processor=object(),
        pipeline="sequential",
        sequential_targets=targets,
        recipe=modifier(
            config_groups={
                "group_0": {
                    "targets": ["Linear"],
                    "weights": {"num_bits": 8, "strategy": "channel"},
                    "input_activations": {
                        "num_bits": 8,
                        "strategy": "tensor",
                        "dynamic": False,
                    },
                }
            },
            ignore=["lm_head"],
        ),
        layerwise_compression=True,
        streaming_save=streaming_save,
        output_dir=str(tmp_path / "checkpoint"),
    )
    try:
        run.apply_recipe_modifiers(
            DataLoader([{"input_ids": torch.tensor([[1, 2, 3, 4]])}], batch_size=None)
        )
        assert len(offloads) == len(epochs) > 0
    finally:
        if checkpoint := active_session().state.streaming_checkpoint_index:
            AsyncWriter.discard_index(checkpoint)


def test_leftover_statistics_warn_and_use_existing_fallback(
    tmp_path, monkeypatch, composition_model
):
    from importlib import import_module

    mixin = import_module("llmcompressor.modifiers.quantization.quantization.mixin")
    model = composition_model
    end = LifecycleCallbacks.calibration_end
    messages, scales = [], []

    def inject_unconsumed_statistics():
        assert not any(
            mixin._has_observer_statistics(module) for module in model.modules()
        )
        layer = model.model.layers[0].self_attn.q_proj
        scales.append(layer.input_scale.detach().clone())
        layer.input_observer(torch.full((1, 16), 1000.0))
        end()

    monkeypatch.setattr(
        LifecycleCallbacks, "calibration_end", inject_unconsumed_statistics
    )
    monkeypatch.setattr(mixin.logger, "warning", messages.append)
    run = Oneshot(
        model=model,
        processor=object(),
        pipeline="sequential",
        recipe=QuantizationModifier(
            weight_observer="memoryless_minmax",
            config_groups={
                "group_0": {
                    "targets": ["Linear"],
                    "weights": {"num_bits": 8, "strategy": "channel"},
                    "input_activations": {
                        "num_bits": 8,
                        "strategy": "tensor",
                        "dynamic": False,
                    },
                }
            },
            ignore=["lm_head"],
        ),
        layerwise_compression=False,
        output_dir=str(tmp_path / "checkpoint"),
    )
    try:
        data = DataLoader(
            [{"input_ids": torch.tensor([[1, 2, 3, 4]])}], batch_size=None
        )
        run.apply_recipe_modifiers(data)
        layer = model.model.layers[0].self_attn.q_proj
        assert not torch.allclose(layer.input_scale, scales[0])
        assert any(
            "Quantizing remaining modules now. "
            "Final checkpoint shards may be inaccurate" in message
            for message in messages
        )
    finally:
        if checkpoint := active_session().state.streaming_checkpoint_index:
            AsyncWriter.discard_index(checkpoint)
