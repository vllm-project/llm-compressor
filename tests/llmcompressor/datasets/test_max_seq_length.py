import pytest
import torch
from torch.utils.data import DataLoader

from llmcompressor.args import DatasetArguments
from llmcompressor.datasets.utils import DataCollatorWithTruncation


def _make_features(lengths: list[int]) -> list[dict[str, list[int]]]:
    return [
        {"input_ids": [1] * length, "attention_mask": [1] * length}
        for length in lengths
    ]


class TestMaxSeqLengthDefault:
    @pytest.mark.unit
    def test_default_is_none(self):
        args = DatasetArguments()
        assert args.max_seq_length is None


class TestDataCollatorWithTruncation:
    @pytest.mark.unit
    def test_truncates_to_min_in_batch_when_no_max(self):
        collator = DataCollatorWithTruncation(max_seq_length=None)
        result = collator(_make_features([10, 20]))
        assert result["input_ids"].shape[1] == 10

    @pytest.mark.unit
    def test_truncates_to_max_seq_length_when_shorter_than_batch(self):
        collator = DataCollatorWithTruncation(max_seq_length=5)
        result = collator(_make_features([10, 20]))
        assert result["input_ids"].shape[1] == 5

    @pytest.mark.unit
    def test_truncates_to_min_when_shorter_than_max_seq_length(self):
        collator = DataCollatorWithTruncation(max_seq_length=15)
        result = collator(_make_features([10, 20]))
        assert result["input_ids"].shape[1] == 10

    @pytest.mark.unit
    def test_uniform_lengths_with_max_seq_length(self):
        collator = DataCollatorWithTruncation(max_seq_length=5)
        result = collator(_make_features([10, 10]))
        assert result["input_ids"].shape[1] == 5
        assert result["attention_mask"].shape[1] == 5

    @pytest.mark.unit
    def test_truncates_mm_token_type_ids(self):
        collator = DataCollatorWithTruncation(max_seq_length=None)
        features = [
            {
                "input_ids": [1] * length,
                "attention_mask": [1] * length,
                "mm_token_type_ids": [0] * length,
            }
            for length in (10, 20)
        ]
        result = collator(features)
        assert result["input_ids"].shape[1] == 10
        assert result["attention_mask"].shape[1] == 10
        assert result["mm_token_type_ids"].shape[1] == 10

    @pytest.mark.unit
    def test_does_not_mutate_source_samples(self):
        collator = DataCollatorWithTruncation()
        long_sample = {
            "input_ids": [1, 2, 3, 4, 5],
            "labels": [1, 2, 3, 4, 5],
            "attention_mask": [1, 1, 1, 1, 1],
            "loss_mask": [0, 1, 1, 1, 1],
            "mm_token_type_ids": [0, 0, 1, 1, 0],
        }
        short_sample = {
            "input_ids": [6, 7],
            "labels": [6, 7],
            "attention_mask": [1, 1],
            "loss_mask": [1, 1],
            "mm_token_type_ids": [0, 1],
        }

        first_batch = collator([long_sample, short_sample])
        assert first_batch["input_ids"].tolist() == [[1, 2], [6, 7]]
        assert long_sample["input_ids"] == [1, 2, 3, 4, 5]
        assert long_sample["labels"] == [1, 2, 3, 4, 5]
        assert long_sample["attention_mask"] == [1, 1, 1, 1, 1]
        assert long_sample["loss_mask"] == [0, 1, 1, 1, 1]
        assert long_sample["mm_token_type_ids"] == [0, 0, 1, 1, 0]

        second_batch = collator([long_sample])
        assert second_batch["input_ids"].tolist() == [[1, 2, 3, 4, 5]]

    @pytest.mark.unit
    def test_does_not_mutate_when_truncating_by_max_seq_length(self):
        collator = DataCollatorWithTruncation(max_seq_length=3)
        sample = {
            "input_ids": [1, 2, 3, 4, 5],
            "attention_mask": [1, 1, 1, 1, 1],
        }

        batch = collator([sample])
        assert batch["input_ids"].tolist() == [[1, 2, 3]]
        assert sample["input_ids"] == [1, 2, 3, 4, 5]
        assert sample["attention_mask"] == [1, 1, 1, 1, 1]

    @pytest.mark.unit
    def test_preserves_original_tensor_and_metadata_references(self):
        collator = DataCollatorWithTruncation(max_seq_length=3)
        input_ids = torch.tensor([1, 2, 3, 4, 5])
        pixel_values = torch.randn(2, 4)
        sample = {
            "input_ids": input_ids,
            "pixel_values": pixel_values,
            "sample_id": "doc-0",
        }
        other = {
            "input_ids": torch.tensor([6, 7]),
            "pixel_values": torch.randn(2, 4),
            "sample_id": "doc-1",
        }

        batch = collator([sample, other])
        assert batch["input_ids"].tolist() == [[1, 2], [6, 7]]
        assert sample["input_ids"] is input_ids
        assert sample["input_ids"].tolist() == [1, 2, 3, 4, 5]
        assert sample["pixel_values"] is pixel_values
        assert sample["sample_id"] == "doc-0"

    @pytest.mark.unit
    def test_reusable_samples_across_dataloader_passes(self):
        samples = [
            {"input_ids": [1, 2, 3, 4, 5], "attention_mask": [1, 1, 1, 1, 1]},
            {"input_ids": [6, 7], "attention_mask": [1, 1]},
            {"input_ids": [8, 9, 10, 11], "attention_mask": [1, 1, 1, 1]},
        ]
        collator = DataCollatorWithTruncation()
        loader = DataLoader(samples, batch_size=2, shuffle=False, collate_fn=collator)

        pass1 = [batch["input_ids"].tolist() for batch in loader]
        pass2 = [batch["input_ids"].tolist() for batch in loader]

        assert pass1 == [[[1, 2], [6, 7]], [[8, 9, 10, 11]]]
        assert pass2 == pass1
        assert [len(s["input_ids"]) for s in samples] == [5, 2, 4]
        assert collator([samples[0]])["input_ids"].tolist() == [[1, 2, 3, 4, 5]]
