"""Exercise default layerwise packing through calibration and checkpoint saving."""

import json
from unittest.mock import Mock

import pytest
import torch
from compressed_tensors.quantization import QuantizationStatus
from safetensors.torch import load_file
from torch.utils.data import DataLoader
from transformers import LlamaConfig, LlamaForCausalLM

from llmcompressor import oneshot
from llmcompressor.modifiers.gptq import GPTQModifier
from llmcompressor.modifiers.transform.smoothquant import SmoothQuantModifier


@pytest.mark.parametrize("independent", [False, True])
@pytest.mark.parametrize("save_compressed", [False, True])
def test_default_layerwise_compression_saves_calibrated_weights(
    tmp_path, independent, save_compressed
):
    torch.manual_seed(42)
    config = LlamaConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
        attn_implementation="eager",
    )
    source = tmp_path / "source"
    config.save_pretrained(source)
    config.name_or_path = str(source)
    model = LlamaForCausalLM(config).eval()
    data = DataLoader(
        [{"input_ids": torch.randint(0, 32, (1, 8))} for _ in range(2)],
        batch_size=None,
    )
    recipe = [SmoothQuantModifier()] if independent else []
    recipe.append(GPTQModifier(scheme="W8A8", ignore=["lm_head"]))
    output = tmp_path / "checkpoint"
    oneshot(
        model=model,
        processor=Mock(),
        dataset=data,
        recipe=recipe,
        output_dir=str(output),
        save_compressed=save_compressed,
        sequential_targets=["LlamaDecoderLayer"],
        stage_weights_in_pinned_memory=False,
    )

    saved = load_file(output / "model.safetensors")
    quantization = json.loads((output / "config.json").read_text())[
        "quantization_config"
    ]
    expected_dtype = torch.int8 if save_compressed else torch.float32
    assert saved["model.layers.0.self_attn.q_proj.weight"].dtype == expected_dtype
    assert not any(name.endswith("weight_shape") for name in saved)
    assert quantization["format"] == ("int-quantized" if save_compressed else "dense")
    assert all(not hasattr(module, "weight_observer") for module in model.modules())
    if not save_compressed:
        assert all(
            getattr(module, "quantization_status", None)
            != QuantizationStatus.COMPRESSED
            for module in model.modules()
        )
