import pytest
import torch

from llmcompressor.datasets.utils import DataCollatorWithTruncation


@pytest.mark.parametrize("tensor_input", [False, True])
def test_truncation_preserves_reusable_samples(tensor_input):
    tokens = [1, 2, 3, 4, 5]
    short = [6, 7]
    if tensor_input:
        tokens, short = torch.tensor(tokens), torch.tensor(short)
    sample = {"input_ids": tokens, "labels": tokens}
    collate = DataCollatorWithTruncation()

    batch = collate([sample, {"input_ids": short, "labels": short}])
    for key in sample:
        assert batch[key].tolist() == [[1, 2], [6, 7]]
        assert sample[key] is tokens

    assert collate([sample])["input_ids"].tolist() == [[1, 2, 3, 4, 5]]
