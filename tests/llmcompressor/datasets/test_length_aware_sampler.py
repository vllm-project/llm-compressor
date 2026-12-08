import pytest
from datasets import Dataset

from llmcompressor.args.dataset_arguments import DatasetArguments
from llmcompressor.datasets.samplers import LengthAwareSampler, TokenAwareSampler
from llmcompressor.datasets.utils import format_calibration_data


def _dataset(lengths: list[int]) -> Dataset:
    return Dataset.from_dict({"input_ids": [[1] * length for length in lengths]})


@pytest.mark.unit
class TestTokenAwareSampler:
    def test_fixed_size_batches_keep_order(self):
        sampler = TokenAwareSampler([0, 1, 2, 3, 4], {i: 1 for i in range(5)}, 2)
        assert list(sampler) == [[0, 1], [2, 3], [4]]
        assert len(sampler) == 3

    def test_token_budget_packs_in_order(self):
        lengths = {0: 5, 1: 2, 2: 9, 3: 3, 4: 4}
        sampler = TokenAwareSampler([1, 0, 3, 4, 2], lengths, batch_size=1)
        sampler.set_token_budget(10)
        # sums 2+5+3, then 4, then 9 alone
        assert list(sampler) == [[1, 0, 3], [4], [2]]

    def test_sample_over_budget_gets_its_own_batch(self):
        sampler = TokenAwareSampler([0, 1, 2], {0: 50, 1: 10, 2: 10})
        sampler.set_token_budget(20)
        assert list(sampler) == [[0], [1, 2]]

    def test_set_token_budget_rejects_nonpositive(self):
        sampler = TokenAwareSampler([0], {0: 1})
        with pytest.raises(ValueError):
            sampler.set_token_budget(0)

    def test_without_lengths_keeps_fixed_batches(self):
        sampler = TokenAwareSampler([0, 1, 2], lengths=None, batch_size=2)
        sampler.set_token_budget(100)  # ignored, no lengths
        assert list(sampler) == [[0, 1], [2]]

    def test_rejects_nonpositive_batch_size(self):
        with pytest.raises(ValueError):
            TokenAwareSampler([0], {0: 1}, batch_size=0)


@pytest.mark.unit
class TestLengthAwareSampler:
    def test_orders_by_descending_length(self):
        lengths = {0: 100, 1: 300, 2: 200}
        sampler = LengthAwareSampler([0, 1, 2], lengths, batch_size=1)
        assert list(sampler) == [[1], [2], [0]]

    def test_token_budget_groups_similar_lengths(self):
        lengths = {i: length for i, length in enumerate([100, 150, 200, 250])}
        sampler = LengthAwareSampler(list(range(4)), lengths, max_length_spread=1.0)
        sampler.set_token_budget(500)
        # descending 250, 200, 150, 100; a batch is size * longest
        # [250] (2*250>500 stops), then [200,150] (2*200=400<=500), then [100]
        for batch in sampler:
            longest = max(lengths[i] for i in batch)
            assert len(batch) * longest <= 500 or len(batch) == 1

    def test_length_spread_limits_batches(self):
        lengths = {0: 100, 1: 100, 2: 40}
        sampler = LengthAwareSampler([0, 1, 2], lengths, max_length_spread=0.1)
        sampler.set_token_budget(1000)
        # 40 is more than 10% shorter than 100, so it cannot join their batch
        assert list(sampler) == [[0, 1], [2]]


@pytest.mark.unit
class TestFormatCalibrationData:
    def test_builds_token_aware_batch_sampler(self):
        args = DatasetArguments(batch_size=2, shuffle_calibration_samples=False)
        loader = format_calibration_data(args, _dataset([3, 4, 5, 6]), processor=None)
        assert isinstance(loader.batch_sampler, TokenAwareSampler)
        assert loader.batch_size is None

    def test_auto_starts_with_single_sample_batches(self):
        args = DatasetArguments(batch_size="auto", shuffle_calibration_samples=False)
        loader = format_calibration_data(args, _dataset([3, 4, 5]), processor=None)
        assert [b["input_ids"].shape[0] for b in loader] == [1, 1, 1]

    def test_auto_resizes_after_setting_budget(self):
        args = DatasetArguments(batch_size="auto", shuffle_calibration_samples=False)
        loader = format_calibration_data(args, _dataset([2, 2, 2, 2]), processor=None)
        loader.batch_sampler.set_token_budget(4)
        # equal lengths of 2: budget 4 fits 2 samples per batch
        assert [b["input_ids"].shape[0] for b in loader] == [2, 2]


@pytest.mark.unit
class TestDatasetArgumentsValidation:
    @pytest.mark.parametrize("batch_size", ["auto", 1, 8])
    def test_accepts_valid_batch_size(self, batch_size):
        assert DatasetArguments(batch_size=batch_size).batch_size == batch_size

    @pytest.mark.parametrize("batch_size", [0, -2, "max", 1.5, True])
    def test_rejects_invalid_batch_size(self, batch_size):
        with pytest.raises(ValueError):
            DatasetArguments(batch_size=batch_size)

    def test_forbids_both_auto(self):
        with pytest.raises(ValueError, match="both be used"):
            DatasetArguments(batch_size="auto", sequential_targets_per_subgraph="auto")
