from types import SimpleNamespace

import pytest
import torch
from datasets import Dataset
from tokenizers import Tokenizer, models
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, LlamaConfig, PreTrainedTokenizerFast
from transformers import DataCollatorWithFlattening as HFDataCollatorWithFlattening

from llmcompressor import oneshot
from llmcompressor.args.dataset_arguments import DatasetArguments
from llmcompressor.datasets.flattening import (
    DataCollatorWithFlattening,
    validate_flattening_pipeline,
)
from llmcompressor.modifiers.quantization import QuantizationModifier
from llmcompressor.pipelines.sequential import grouping


def _tiny_llama(attn_implementation="sdpa", **overrides):
    config = LlamaConfig(
        vocab_size=overrides.pop("vocab_size", 32),
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        **overrides,
    )
    return AutoModelForCausalLM.from_config(
        config, attn_implementation=attn_implementation
    )


def _packed_loader():
    dataset = Dataset.from_dict({"input_ids": [[1] * n for n in (5, 3, 4)]})
    return DataLoader(dataset, batch_size=1, collate_fn=DataCollatorWithFlattening())


class _AutoRoundModifier:
    """Stands in for llmcompressor's AutoRoundModifier, which is matched by name."""


_AutoRoundModifier.__name__ = "AutoRoundModifier"


@pytest.mark.unit
def test_validate_refuses_raw_transformers_collator():
    loader = DataLoader(
        Dataset.from_dict({"input_ids": [[1, 2], [3]]}),
        batch_size=1,
        collate_fn=HFDataCollatorWithFlattening(),
    )
    with pytest.raises(ValueError, match='data_collator="flatten"'):
        validate_flattening_pipeline(_tiny_llama(), loader, [])


@pytest.mark.unit
def test_validate_refuses_autoround_with_packing():
    with pytest.raises(ValueError, match="AutoRoundModifier"):
        validate_flattening_pipeline(
            _tiny_llama(), _packed_loader(), [_AutoRoundModifier()]
        )


@pytest.mark.unit
def test_validate_checks_model_support_when_packing():
    # a model without rotary positions cannot pack
    with pytest.raises(ValueError, match="position"):
        validate_flattening_pipeline(torch.nn.Linear(2, 2), _packed_loader(), [])


@pytest.mark.unit
def test_validate_is_noop_without_packing():
    loader = DataLoader(Dataset.from_dict({"input_ids": [[1, 2], [3]]}), batch_size=1)
    # a non-packing dataloader is left alone, even next to AutoRound
    validate_flattening_pipeline(torch.nn.Linear(2, 2), loader, [_AutoRoundModifier()])


def _warnings_during(function, *args):
    from loguru import logger

    messages = []
    sink = logger.add(messages.append, level="WARNING", format="{message}")
    try:
        result = function(*args)
    finally:
        logger.remove(sink)
    return result, messages


@pytest.mark.unit
@pytest.mark.parametrize("implementation", ["sdpa", "eager"])
def test_auto_batch_sizing_falls_back_without_flex_or_flash(
    monkeypatch, implementation
):
    def fail(*args, **kwargs):
        raise AssertionError("memory should not be measured when falling back")

    monkeypatch.setattr(grouping, "_measure_memory", fail)
    model = SimpleNamespace(config=SimpleNamespace(_attn_implementation=implementation))
    budget, messages = _warnings_during(
        grouping.plan_batch_tokens,
        model,
        None,
        None,
        _packed_loader(),
        [],
        DatasetArguments(batch_size="auto", data_collator="flatten"),
    )
    assert budget is None
    assert any('data_collator="flatten"' in message for message in messages)


@pytest.mark.unit
def test_auto_batch_sizing_proceeds_with_flex_attention(monkeypatch):
    # flex attention skips the full mask, so planning continues past the packing guard
    monkeypatch.setattr(grouping, "_measure_memory", lambda *args, **kwargs: None)
    model = SimpleNamespace(
        config=SimpleNamespace(_attn_implementation="flex_attention")
    )
    budget, messages = _warnings_during(
        grouping.plan_batch_tokens,
        model,
        None,
        None,
        _packed_loader(),
        [],
        DatasetArguments(batch_size="auto", data_collator="flatten"),
    )
    assert budget is None  # _measure_memory stubbed to None
    assert not any('data_collator="flatten"' in message for message in messages)


@pytest.mark.unit
@pytest.mark.parametrize("implementation", ["sdpa", "eager"])
def test_packed_sequences_have_independent_logits(implementation):
    torch.manual_seed(0)
    model = _tiny_llama(implementation, vocab_size=24).eval()
    collate = DataCollatorWithFlattening()
    samples = [{"input_ids": [1, 2, 3]}, {"input_ids": [4, 5]}]
    with torch.no_grad():
        packed = model(**collate([dict(s) for s in samples]), use_cache=False).logits
        separate = torch.cat(
            [model(**collate([dict(s)]), use_cache=False).logits for s in samples],
            dim=1,
        )
    torch.testing.assert_close(packed, separate)


def _calibrate(tmp_path, **oneshot_kwargs):
    """Calibrate static int8 input activations with the moving-average observer."""
    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    AutoModelForCausalLM.from_config(config).save_pretrained(tmp_path)
    model = AutoModelForCausalLM.from_pretrained(tmp_path, dtype=torch.float32)

    generator = torch.Generator().manual_seed(0)
    lengths = (9, 4, 13, 7, 11, 5)
    dataset = Dataset.from_dict(
        {
            "input_ids": [
                torch.randint(0, 128, (n,), generator=generator).tolist()
                for n in lengths
            ]
        }
    )
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.WordLevel({"<unk>": 0}, unk_token="<unk>")),
        unk_token="<unk>",
    )
    int8 = dict(
        num_bits=8, type="int", strategy="tensor", dynamic=False, symmetric=True
    )
    recipe = QuantizationModifier(
        ignore=["lm_head"],
        config_groups={
            "group_0": {
                "targets": ["Linear"],
                "weights": {**int8, "strategy": "channel"},
                "input_activations": {**int8, "observer": "minmax"},
            }
        },
    )
    oneshot(
        model=model,
        processor=tokenizer,
        dataset=dataset,
        recipe=recipe,
        num_calibration_samples=len(lengths),
        shuffle_calibration_samples=False,
        **oneshot_kwargs,
    )
    return {
        name: value.clone()
        for name, value in model.state_dict().items()
        if name.endswith("input_scale")
    }


@pytest.mark.unit
def test_flattening_calibrates_like_batch_size_1(tmp_path):
    # Both runs use the order-preserving flattening sampler, so tokens are observed in
    # the same order; the only difference is that one packs three samples per row and
    # the other keeps each sample in its own row. Per-token observers average them
    # identically, so packing must not change the calibrated scales.
    single = _calibrate(tmp_path / "single", batch_size=1, data_collator="flatten")
    packed = _calibrate(tmp_path / "packed", batch_size=3, data_collator="flatten")

    assert single.keys() == packed.keys() and len(single) > 0
    for name in single:
        assert torch.allclose(packed[name], single[name], rtol=1e-4), name
