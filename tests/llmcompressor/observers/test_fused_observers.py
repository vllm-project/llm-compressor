"""Fused observer groups share global scales within a sequential subgraph."""

from unittest.mock import Mock

import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, LlamaConfig

from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import QuantizationModifier


def test_fused_observers_with_decoder_sequential_targets(tmp_path):
    torch.manual_seed(42)
    config = LlamaConfig(
        vocab_size=32,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
    )
    config.save_pretrained(tmp_path)
    model = AutoModelForCausalLM.from_config(config, attn_implementation="eager")
    model.config.name_or_path = str(tmp_path)
    data = DataLoader(
        [{"input_ids": torch.randint(0, 32, (1, 8))} for _ in range(4)],
        batch_size=None,
    )
    output = tmp_path / "quantized_output"
    recipe = QuantizationModifier(targets=["Linear"], scheme="NVFP4")

    # A decoder owns each complete Q/K/V and gate/up fusion group.
    oneshot(
        model=model,
        processor=Mock(),
        dataset=data,
        recipe=recipe,
        sequential_targets=["LlamaDecoderLayer"],
        stage_weights_in_pinned_memory=False,
        output_dir=str(tmp_path / "oneshot"),
    )
    model.save_pretrained(output, save_compressed=True)

    model = AutoModelForCausalLM.from_pretrained(output)
    layer = model.model.layers[0]
    for group in (
        [layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj],
        [layer.mlp.gate_proj, layer.mlp.up_proj],
    ):
        for module in group[1:]:
            torch.testing.assert_close(
                group[0].weight_global_scale, module.weight_global_scale
            )
