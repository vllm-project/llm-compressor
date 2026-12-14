from types import SimpleNamespace

import pytest
import torch
from datasets import Dataset
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, LlamaConfig
from transformers import DataCollatorWithFlattening as HFDataCollatorWithFlattening

from llmcompressor.args.dataset_arguments import DatasetArguments
from llmcompressor.datasets.flattening import (
    DataCollatorWithFlattening,
    validate_flattening_pipeline,
)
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
