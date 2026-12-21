import re

import pytest
import torch
from compressed_tensors.utils import getattr_chain
from transformers import (
    AutoModelForCausalLM,
    Gemma4Config,
    Gemma4ForConditionalGeneration,
    Gemma4TextConfig,
    Gemma4VisionConfig,
    PreTrainedTokenizerFast,
)

from llmcompressor import oneshot
from llmcompressor.modifiers.transform.smoothquant.base import SmoothQuantModifier
from llmcompressor.modifiers.transform.smoothquant.dynamic_mappings import (
    get_layer_mappings_from_model,
)

_TEXT = dict(
    vocab_size=64,
    hidden_size=32,
    intermediate_size=64,
    num_hidden_layers=2,
    num_attention_heads=2,
    num_key_value_heads=2,
    head_dim=16,
)


def _text_config(variant):
    if variant == "dense":
        return Gemma4TextConfig(**_TEXT)
    if variant == "kv_shared":
        # layers 2 and 3 reuse the keys and values of layers 0 and 1
        return Gemma4TextConfig(
            **{**_TEXT, "num_hidden_layers": 4},
            num_kv_shared_layers=2,
            layer_types=["sliding_attention", "full_attention"] * 2,
        )
    if variant == "k_eq_v":
        # the full-attention layer has no v_proj
        return Gemma4TextConfig(
            **_TEXT,
            attention_k_eq_v=True,
            layer_types=["sliding_attention", "full_attention"],
        )
    if variant == "moe":
        return Gemma4TextConfig(
            **_TEXT,
            enable_moe_block=True,
            num_experts=4,
            top_k_experts=2,
            moe_intermediate_size=16,
        )
    raise ValueError(variant)


@pytest.mark.unit
@pytest.mark.parametrize("variant", ["dense", "kv_shared", "k_eq_v", "moe"])
def test_smoothquant_preserves_gemma4_outputs(tmp_path, variant):
    """
    SmoothQuant alone must not change a model's outputs. Gemma 4's MLP reads
    pre_feedforward_layernorm, not post_attention_layernorm, and KV-shared
    layers have no k_proj/v_proj, so the default mappings either change the
    logits or fail to resolve.
    """
    from datasets import Dataset
    from tokenizers import Tokenizer, models

    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(
        _text_config(variant), attn_implementation="eager"
    ).eval()
    # spread the norm weights so that smoothing scales differ per channel
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith("norm.weight") and ".layers." in name:
                param.copy_(torch.rand_like(param) * 2 + 0.5)
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(
            models.WordLevel({"[UNK]": 0, "[PAD]": 1}, unk_token="[UNK]")
        ),
        unk_token="[UNK]",
        pad_token="[PAD]",
    )
    model.save_pretrained(tmp_path)
    tokenizer.save_pretrained(tmp_path)
    model = AutoModelForCausalLM.from_pretrained(
        tmp_path, dtype=torch.float32, attn_implementation="eager"
    ).eval()

    last = model.config.num_hidden_layers - 1
    smoothed = [
        f"model.layers.{index}.{norm}.weight"
        for index in (0, last)
        for norm in ("input_layernorm", "pre_feedforward_layernorm")
    ]
    before_norms = {name: getattr_chain(model, name).clone() for name in smoothed}
    input_ids = torch.randint(0, 64, (1, 16))
    with torch.no_grad():
        before = model(input_ids).logits

    dataset = Dataset.from_dict(
        {"input_ids": [torch.randint(0, 64, (16,)).tolist() for _ in range(4)]}
    )
    oneshot(
        model=model,
        processor=tokenizer,
        dataset=dataset,
        recipe=SmoothQuantModifier(smoothing_strength=0.8),
        num_calibration_samples=4,
        max_seq_length=16,
    )

    for name, weight in before_norms.items():
        assert not torch.equal(weight, getattr_chain(model, name).cpu()), name
    with torch.no_grad():
        after = model(input_ids.to(model.device)).logits.cpu()
    torch.testing.assert_close(after, before, atol=1e-4, rtol=1e-4)


@pytest.mark.unit
def test_gemma4_mappings_group_layers_by_attention_projections():
    model = AutoModelForCausalLM.from_config(_text_config("kv_shared"))
    mappings = get_layer_mappings_from_model(model)

    names = [name for name, _ in model.named_modules()]

    def matches(pattern):
        return [name for name in names if re.match(pattern.removeprefix("re:"), name)]

    by_smooth = {tuple(matches(m.smooth_layers)): m for m in mappings}
    full_kv = by_smooth[
        ("model.layers.0.input_layernorm", "model.layers.1.input_layernorm")
    ]
    shared_kv = by_smooth[
        ("model.layers.2.input_layernorm", "model.layers.3.input_layernorm")
    ]
    assert [p.rsplit(".", 1)[-1].rstrip("$") for p in full_kv.balance_layers] == [
        "q_proj",
        "k_proj",
        "v_proj",
    ]
    assert [p.rsplit(".", 1)[-1].rstrip("$") for p in shared_kv.balance_layers] == [
        "q_proj"
    ]
    mlp = by_smooth[
        tuple(f"model.layers.{i}.pre_feedforward_layernorm" for i in range(4))
    ]
    assert sorted(n for p in mlp.balance_layers for n in matches(p)) == sorted(
        f"model.layers.{i}.mlp.{proj}"
        for i in range(4)
        for proj in ("gate_proj", "up_proj")
    )
    assert not any("post_attention_layernorm" in m.smooth_layers for m in mappings)


@pytest.mark.unit
def test_gemma4_mappings_skip_the_vision_tower():
    config = Gemma4Config(
        text_config=Gemma4TextConfig(**_TEXT).to_dict(),
        vision_config=Gemma4VisionConfig(
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=16,
        ).to_dict(),
        audio_config=None,
    )
    model = Gemma4ForConditionalGeneration(config)
    names = [name for name, _ in model.named_modules()]

    matched = [
        name
        for mapping in get_layer_mappings_from_model(model)
        for name in names
        if re.match(mapping.smooth_layers.removeprefix("re:"), name)
    ]
    assert matched and all(name.startswith("model.language_model.") for name in matched)
