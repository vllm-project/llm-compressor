# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


import pytest
import torch
from compressed_tensors.offload import update_offload_parameter
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, LlamaConfig

from llmcompressor.core import LifecycleCallbacks
from llmcompressor.entrypoints.oneshot import Oneshot
from llmcompressor.modifiers import Modifier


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


def test_pipeline_failure_stops_its_writer(
    tmp_path, monkeypatch, composition_model, async_writers
):
    run = Oneshot(
        model=composition_model,
        processor=object(),
        recipe=_IncrementWeights(requires_calibration_data=True),
        pipeline="sequential",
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
    for module in run.model.modules():
        for cache in (module._parameters, module._buffers):
            assert not hasattr(cache, "async_writer")
