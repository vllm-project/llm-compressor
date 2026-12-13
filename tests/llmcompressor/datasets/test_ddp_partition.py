import pytest
import torch.distributed as dist
from datasets import Dataset

from llmcompressor.args import DatasetArguments
from llmcompressor.datasets.utils import _is_dist_and_same_ds, _make_sampler
from tests.testing_utils import torchrun


def _make_dataset(rank_specific_fingerprint: str) -> Dataset:
    dataset = Dataset.from_dict({"input_ids": [[i] * (i + 1) for i in range(10)]})
    # simulate a transform which could not be hashed, in which case `datasets`
    # assigns a random fingerprint in each process
    dataset._fingerprint = rank_specific_fingerprint
    return dataset


@pytest.mark.unit
@torchrun(world_size=2, init_dist=False)
def test_partition_with_random_fingerprints():
    dist.init_process_group(backend="gloo", init_method="env://")
    try:
        rank = dist.get_rank()
        dataset = _make_dataset(f"random-{rank}")
        assert _is_dist_and_same_ds(dataset)

        args = DatasetArguments(
            num_calibration_samples=10,
            shuffle_calibration_samples=False,
            batch_size=1,
        )
        sampler = _make_sampler(args, dataset)
        lengths = sorted(len(sample["input_ids"]) for sample in sampler.data_source)

        gathered = [None, None]
        dist.all_gather_object(gathered, lengths)
        assert len(lengths) == 5
        assert set(gathered[0]).isdisjoint(gathered[1])
        # samples are dealt by length, so ranks receive a similar number of tokens
        assert abs(sum(gathered[0]) - sum(gathered[1])) <= max(lengths)

        # different datasets across ranks are not partitioned
        different = Dataset.from_dict({"input_ids": [[rank]] * 4})
        assert not _is_dist_and_same_ds(different)
    finally:
        dist.destroy_process_group()
