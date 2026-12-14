import pytest
import torch
from compressed_tensors.modeling import attention as ct_attention
from datasets import Dataset
from loguru import logger
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    BloomConfig,
    LlamaConfig,
)

from llmcompressor.args.dataset_arguments import DatasetArguments
from llmcompressor.datasets.flattening import (
    DataCollatorWithFlattening,
    check_flattening_support,
    get_attention_implementation,
    supports_packed_attention,
)
from llmcompressor.datasets.samplers import LengthAwareSampler, TokenAwareSampler
from llmcompressor.datasets.utils import format_calibration_data


@pytest.mark.unit
def test_flattening_packs_samples_into_one_row():
    batch = DataCollatorWithFlattening()(
        [{"input_ids": [1, 2, 3], "labels": [1, 2, 3]}, {"input_ids": [4, 5]}]
    )
    # labels are dropped (calibration computes no loss)
    assert batch.keys() == {"input_ids", "position_ids"}
    assert batch["input_ids"].tolist() == [[1, 2, 3, 4, 5]]
    # position_ids restart for each sample, keeping them apart
    assert batch["position_ids"].tolist() == [[0, 1, 2, 0, 1]]


@pytest.mark.unit
def test_flattening_keeps_loss_mask_when_truncating():
    features = [
        {"input_ids": [1, 2, 3], "attention_mask": [1, 1, 1], "loss_mask": [0, 1, 1]},
        {"input_ids": [4, 5, 6], "attention_mask": [1, 1, 1], "loss_mask": [1, 0, 1]},
    ]
    batch = DataCollatorWithFlattening(max_seq_length=2)(features)
    assert batch["input_ids"].tolist() == [[1, 2, 4, 5]]
    assert batch["position_ids"].tolist() == [[0, 1, 0, 1]]
    assert batch["loss_mask"].tolist() == [[0, 1, 1, 0]]


@pytest.mark.unit
def test_flattening_refuses_non_text_samples():
    with pytest.raises(ValueError, match="pixel_values"):
        DataCollatorWithFlattening()([{"input_ids": [1], "pixel_values": [0.0]}])


@pytest.mark.unit
def test_flattening_refuses_masked_tokens():
    with pytest.raises(ValueError, match="attention_mask"):
        DataCollatorWithFlattening()([{"input_ids": [1, 2], "attention_mask": [0, 1]}])


@pytest.mark.unit
def test_flattening_refuses_nested_input_ids():
    with pytest.raises(ValueError, match="flat sequence"):
        DataCollatorWithFlattening()([{"input_ids": [[1, 2]]}])


@pytest.mark.unit
def test_flattening_refuses_numpy_tensors():
    with pytest.raises(ValueError, match="PyTorch tensors"):
        DataCollatorWithFlattening()([{"input_ids": [1, 2]}], return_tensors="np")


@pytest.mark.unit
def test_flatten_data_collator_argument():
    args = DatasetArguments(data_collator="flatten", max_seq_length=8)
    dataset = Dataset.from_dict({"input_ids": [[1, 2], [3]]})
    dataloader = format_calibration_data(args, dataset, processor=None)
    assert isinstance(dataloader.collate_fn, DataCollatorWithFlattening)
    assert dataloader.collate_fn.max_seq_length == 8
    # packing uses the order-preserving TokenAwareSampler, not the length-sorted one
    assert type(dataloader.batch_sampler) is TokenAwareSampler
    assert not isinstance(dataloader.batch_sampler, LengthAwareSampler)


@pytest.mark.unit
def test_packed_batches_fill_token_budget_in_order():
    dataset = Dataset.from_dict({"input_ids": [[1] * n for n in (6, 3, 3, 2)]})
    args = DatasetArguments(
        batch_size="auto", data_collator="flatten", shuffle_calibration_samples=False
    )
    loader = format_calibration_data(args, dataset, processor=None)
    loader.batch_sampler.set_token_budget(9)
    # packs sums 6+3, then 3+2, keeping order
    assert [tuple(b["input_ids"].shape) for b in loader] == [(1, 9), (1, 5)]


def _tiny_model(config, attn_implementation="sdpa"):
    return AutoModelForCausalLM.from_config(
        config, attn_implementation=attn_implementation
    )


def _llama(attn_implementation="sdpa"):
    config = LlamaConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
    )
    return _tiny_model(config, attn_implementation)


def _warnings(function, *args):
    messages = []
    sink = logger.add(messages.append, level="WARNING", format="{message}")
    try:
        function(*args)
    finally:
        logger.remove(sink)
    return messages


@pytest.mark.unit
def test_flattening_accepts_rotary_attention_models():
    # rotary positions restart per sample and masked attention stays block-diagonal
    check_flattening_support(_llama())


@pytest.mark.unit
def test_flattening_reads_the_text_config():
    # a multimodal config exposes its language model through get_text_config
    config = LlamaConfig(
        vocab_size=32, hidden_size=16, num_hidden_layers=1, num_attention_heads=2
    )
    wrapper = type("Wrapper", (), {"get_text_config": lambda self: config})()
    model = _llama()
    model.config = wrapper
    check_flattening_support(model)


@pytest.mark.unit
def test_flattening_refuses_absolute_position_models():
    # OPT learns absolute positions from the row, so packed samples would not reset them
    config = AutoConfig.for_model(
        "opt",
        vocab_size=32,
        hidden_size=16,
        ffn_dim=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        word_embed_proj_dim=16,
    )
    with pytest.raises(ValueError, match="position"):
        check_flattening_support(_tiny_model(config))


@pytest.mark.unit
def test_flattening_refuses_alibi_models():
    # BLOOM's ALiBi bias spans the whole row rather than restarting per sample
    config = BloomConfig(vocab_size=32, hidden_size=16, n_layer=2, n_head=2)
    with pytest.raises(ValueError, match="position"):
        check_flattening_support(_tiny_model(config, attn_implementation="eager"))


@pytest.mark.unit
def test_flattening_refuses_model_without_config():
    with pytest.raises(ValueError, match="position"):
        check_flattening_support(torch.nn.Linear(2, 2))


@pytest.mark.unit
@pytest.mark.parametrize("model_type", ["qwen3_next", "kimi_linear"])
def test_flattening_refuses_linear_attention_models(model_type):
    # linear/recurrent layers carry state across the packed boundary regardless of mask
    config = AutoConfig.for_model(model_type)
    model = type("Model", (), {"config": config})()
    with pytest.raises(ValueError, match="carry state"):
        check_flattening_support(model)


@pytest.mark.unit
def test_flattening_accepts_sliding_attention_models():
    # sliding-window attention is still masked self-attention, so packing is fine
    config = AutoConfig.for_model(
        "gemma2",
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
    )
    check_flattening_support(_tiny_model(config, attn_implementation="eager"))


@pytest.mark.unit
@pytest.mark.parametrize(
    "attn_implementation,warns",
    [("sdpa", True), ("eager", True)],
)
def test_flattening_warns_about_full_attention_masks(attn_implementation, warns):
    model = _llama(attn_implementation)
    messages = _warnings(check_flattening_support, model)
    assert any("attention mask" in message for message in messages) == warns


@pytest.mark.unit
@pytest.mark.parametrize(
    "implementation,supported",
    [
        ("sdpa", False),
        ("eager", False),
        ("flex_attention", True),
        ("flash_attention_2", True),
        ("kernels-community/flash-attn3", True),
    ],
)
def test_supports_packed_attention(implementation, supported):
    assert supports_packed_attention(implementation) == supported


@pytest.mark.unit
def test_flattening_does_not_warn_with_flex_attention():
    model = _llama()
    model.config._attn_implementation = "flex_attention"
    messages = _warnings(check_flattening_support, model)
    assert not any("attention mask" in message for message in messages)


@pytest.mark.unit
@pytest.mark.parametrize("original,warns", [("flex_attention", False), ("sdpa", True)])
def test_flattening_looks_through_hooked_attention(monkeypatch, original, warns):
    # attention and KV cache quantization replace the configured implementation
    monkeypatch.setattr(ct_attention.QuantizedAttentionImpl, "_original_impl", original)
    model = _llama()
    model.config._attn_implementation = ct_attention.HOOKED_ATTENTION_NAME
    assert get_attention_implementation(model) == original

    messages = _warnings(check_flattening_support, model)
    assert any("attention mask" in message for message in messages) == warns
