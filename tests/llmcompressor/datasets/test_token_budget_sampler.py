from types import SimpleNamespace

import pytest
import torch
from datasets import Dataset

from llmcompressor.datasets.utils import (
    DataCollatorWithFlattening,
    TokenBudgetSampler,
    format_calibration_data,
)


def _create_dataset(lengths: list[int], **columns) -> Dataset:
    input_ids = [list(range(1, length + 1)) for length in lengths]
    return Dataset.from_dict({"input_ids": input_ids, **columns})


def _batch_lengths(sampler: TokenBudgetSampler, lengths: list[int]) -> list[int]:
    return [sum(lengths[index] for index in batch) for batch in sampler]


@pytest.mark.unit
def test_no_budget_yields_single_samples():
    lengths = [3, 10, 5]
    sampler = TokenBudgetSampler(_create_dataset(lengths))

    assert list(sampler) == [[1], [2], [0]]
    assert len(sampler) == 3
    assert sampler.max_sample_length == 10


@pytest.mark.unit
def test_packs_within_budget_without_dropping_samples():
    lengths = [7, 3, 5, 2, 8, 1, 4, 6]
    sampler = TokenBudgetSampler(_create_dataset(lengths))
    sampler.token_budget = 10

    batches = list(sampler)
    assert len(sampler) == len(batches)
    assert sorted(index for batch in batches for index in batch) == list(range(8))
    assert all(total <= 10 for total in _batch_lengths(sampler, lengths))
    # 36 tokens require at least 4 batches; best-fit decreasing achieves it
    assert len(batches) == 4


@pytest.mark.unit
def test_best_fit_fills_tightest_batch():
    # 6 -> [6], 5 -> [5], 4 -> [6, 4] (best fit), 3 -> [5, 3]
    lengths = [6, 5, 4, 3]
    sampler = TokenBudgetSampler(_create_dataset(lengths), token_budget=10)

    assert list(sampler) == [[0, 2], [1, 3]]


@pytest.mark.unit
def test_budget_can_change_after_iteration():
    lengths = [4, 4, 4, 4]
    sampler = TokenBudgetSampler(_create_dataset(lengths))
    assert len(sampler) == 4

    sampler.token_budget = 8
    assert len(sampler) == 2

    sampler.token_budget = 16
    assert list(sampler) == [[0, 1, 2, 3]]


@pytest.mark.unit
def test_sample_exceeding_budget_raises():
    sampler = TokenBudgetSampler(_create_dataset([4, 12]), token_budget=10)

    with pytest.raises(ValueError, match="without truncation"):
        list(sampler)


@pytest.mark.unit
def test_num_samples_drops_shortest():
    lengths = [1, 9, 2, 8]
    sampler = TokenBudgetSampler(_create_dataset(lengths), num_samples=2)

    assert sorted(index for batch in sampler for index in batch) == [1, 3]


@pytest.mark.unit
def test_shuffle_selects_random_subset_consistently():
    lengths = list(range(1, 21))
    generator = torch.Generator().manual_seed(0)
    sampler = TokenBudgetSampler(
        _create_dataset(lengths),
        num_samples=5,
        shuffle=True,
        token_budget=25,
        generator=generator,
    )

    first = list(sampler)
    assert first == list(sampler)
    assert len([index for batch in first for index in batch]) == 5
    assert all(total <= 25 for total in _batch_lengths(sampler, lengths))


@pytest.mark.unit
def test_indices_are_dataset_indices():
    lengths = [5, 1, 2, 3, 4]
    sampler = TokenBudgetSampler(
        _create_dataset(lengths), indices=range(2, 5), token_budget=100
    )

    assert list(sampler) == [[4, 3, 2]]


@pytest.mark.unit
def test_empty_samples_are_skipped():
    sampler = TokenBudgetSampler(_create_dataset([0, 3, 0]), token_budget=10)

    assert list(sampler) == [[1]]


@pytest.mark.unit
def test_collator_flattens_loss_mask():
    features = [
        {"input_ids": [1, 2, 3], "loss_mask": [0, 1, 1]},
        {"input_ids": [4, 5], "loss_mask": [1, 0]},
    ]
    batch = DataCollatorWithFlattening()(features)

    assert batch["input_ids"].tolist() == [[1, 2, 3, 4, 5]]
    assert batch["position_ids"].tolist() == [[0, 1, 2, 0, 1]]
    assert batch["loss_mask"].tolist() == [[0, 1, 1, 1, 0]]
    assert batch["cu_seq_lens_q"].tolist() == [0, 3, 5]
    assert batch["cu_seq_lens_k"].tolist() == [0, 3, 5]
    assert batch["seq_idx"].tolist() == [[0, 0, 0, 1, 1]]
    assert "max_length_q" not in batch and "max_length_k" not in batch
    assert "attention_mask" not in batch


@pytest.mark.unit
def test_format_calibration_data_packs_without_padding_or_truncation():
    lengths = [7, 3, 5, 2, 8, 1, 4, 6]
    dataset = _create_dataset(lengths, attention_mask=[[1] * n for n in lengths])
    args = SimpleNamespace(
        dataloader_num_workers=0,
        data_collator="flattening",
        batch_size=1,
        num_calibration_samples=None,
        shuffle_calibration_samples=False,
    )

    dataloader = format_calibration_data(args, dataset, processor=None)
    assert isinstance(dataloader.batch_sampler, TokenBudgetSampler)

    # the sequential pipeline sets the token budget after planning memory
    dataloader.batch_sampler.token_budget = 10
    batches = list(dataloader)
    assert len(batches) == len(dataloader) == 4

    total_tokens = 0
    for batch in batches:
        input_ids = batch["input_ids"]
        assert input_ids.shape[0] == 1 and input_ids.shape[1] <= 10
        assert batch["position_ids"].shape == input_ids.shape
        total_tokens += input_ids.numel()
    assert total_tokens == sum(lengths)
