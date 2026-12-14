"""
Token-aware batch samplers for calibration.

A calibration dataloader yields batches of sample indices through a
:class:`TokenAwareSampler`. By default it yields fixed-size batches, but the
sequential pipeline can call :meth:`TokenAwareSampler.set_token_budget` to resize the
batches to hold as many tokens as fit in device memory (``batch_size="auto"``), without
rebuilding the dataloader.
"""

from collections.abc import Iterator, Mapping, Sequence
from typing import TYPE_CHECKING

from loguru import logger
from torch.utils.data import Sampler

if TYPE_CHECKING:
    from datasets import Dataset

__all__ = ["TokenAwareSampler", "LengthAwareSampler"]


class TokenAwareSampler(Sampler[list[int]]):
    """
    Batch sampler over a fixed, ordered set of calibration sample indices. Yields
    batches of ``batch_size`` samples, or, once :meth:`set_token_budget` is called,
    batches sized to fit a token budget.

    This base class packs samples in the order they are given, counting a batch as the
    sum of its samples' lengths, which suits collators that concatenate a batch into
    one unpadded row.

    :param indices: calibration sample indices, in the order they should be batched
    :param lengths: number of tokens of each index, or None if lengths are unavailable
    :param batch_size: number of samples per batch before any token budget is set
    """

    def __init__(
        self,
        indices: Sequence[int],
        lengths: Mapping[int, int] | None = None,
        batch_size: int = 1,
    ):
        if batch_size < 1:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        self.indices = list(indices)
        self.lengths = dict(lengths) if lengths is not None else None
        self.batch_size = batch_size
        self.max_tokens: int | None = None

    def set_token_budget(self, max_tokens: int) -> None:
        """
        Resize batches to hold up to ``max_tokens`` tokens each. Has no effect if the
        sample lengths are unavailable.

        :param max_tokens: maximum number of tokens per batch
        """
        if max_tokens < 1:
            raise ValueError(f"max_tokens must be positive, got {max_tokens}")
        if self.lengths is None:
            logger.warning(
                'batch_size="auto" needs the calibration samples\' `input_ids` lengths '
                "to size batches by tokens. Calibrating with batch_size=1"
            )
            return
        self.max_tokens = max_tokens

    def _ordered_indices(self) -> list[int]:
        """Order in which samples are placed into batches."""
        return self.indices

    def _token_budget_batches(self, indices: list[int]) -> list[list[int]]:
        """
        Fill each batch in order until the sum of its samples' lengths would exceed the
        token budget, which suits packing a batch into one unpadded row.
        """
        batches: list[list[int]] = []
        batch: list[int] = []
        total = 0
        for index in indices:
            length = self.lengths[index]
            if batch and total + length > self.max_tokens:
                batches.append(batch)
                batch, total = [], 0
            batch.append(index)
            total += length
        if batch:
            batches.append(batch)
        return batches

    def _batches(self) -> list[list[int]]:
        indices = self._ordered_indices()
        if self.max_tokens is None:
            size = self.batch_size
            return [indices[i : i + size] for i in range(0, len(indices), size)]
        return self._token_budget_batches(indices)

    def __iter__(self) -> Iterator[list[int]]:
        return iter(self._batches())

    def __len__(self) -> int:
        return len(self._batches())


class LengthAwareSampler(TokenAwareSampler):
    """
    Group calibration samples of similar length together, so that padding or truncation
    changes few of their tokens. Samples are ordered by descending length and a batch
    counts as its number of samples times its longest sample, which is its padded size
    and also bounds a truncated one.

    A sample only joins a batch if it is at least ``1 - max_length_spread`` times as
    long as the batch's longest sample, which bounds the tokens that padding adds or
    truncation removes.

    Reads the token length of each selected sample from its ``input_ids`` or
    ``decoder_input_ids`` column, capping it at ``max_seq_length`` when a truncation
    collator will truncate to it.

    :param dataset: tokenized calibration dataset
    :param num_samples: number of samples to batch, taken from the start of the dataset;
        defaults to the whole dataset
    :param batch_size: number of samples per batch before any token budget is set
    :param max_length_spread: largest fraction by which a sample may be shorter than the
        longest sample of its batch
    :param max_seq_length: cap each sample's counted length at this many tokens, or None
        to count its full length
    """

    def __init__(
        self,
        dataset: "Dataset",
        num_samples: int | None = None,
        batch_size: int = 1,
        max_length_spread: float = 0.1,
        max_seq_length: int | None = None,
    ):
        count = num_samples if num_samples is not None else len(dataset)
        indices = list(range(count))
        lengths = self._sample_lengths(dataset, indices, max_seq_length)
        super().__init__(indices, lengths, batch_size)
        self.max_length_spread = max_length_spread

    @staticmethod
    def _sample_lengths(
        dataset: "Dataset", indices: list[int], max_seq_length: int | None
    ) -> dict[int, int] | None:
        """
        Read the number of tokens of each selected sample from its `input_ids`, capped
        at `max_seq_length` when given. Relies on an `input_ids` or `decoder_input_ids`
        column existing in the dataset

        :return: length by dataset index, or None if lengths cannot be read
        """
        if "input_ids" in dataset.column_names:
            feature_name = "input_ids"
        elif "decoder_input_ids" in dataset.column_names:
            feature_name = "decoder_input_ids"
        else:
            logger.warning(f"Could not find input ids in {dataset.column_names}")
            return None

        column = dataset[feature_name]
        lengths = {index: len(column[index]) for index in indices}
        if max_seq_length is not None:
            lengths = {index: min(n, max_seq_length) for index, n in lengths.items()}
        return lengths

    def _ordered_indices(self) -> list[int]:
        if self.lengths is None:
            return self.indices
        # sorting is stable, so samples of equal length keep their given order
        return sorted(self.indices, key=lambda index: self.lengths[index], reverse=True)

    def _token_budget_batches(self, indices: list[int]) -> list[list[int]]:
        batches: list[list[int]] = []
        batch: list[int] = []
        longest = 0
        for index in indices:
            length = self.lengths[index]
            is_full = batch and (
                (len(batch) + 1) * longest > self.max_tokens
                or length < (1 - self.max_length_spread) * longest
            )
            if is_full:
                batches.append(batch)
                batch, longest = [], 0
            if not batch:
                longest = length
            batch.append(index)
        if batch:
            batches.append(batch)
        return batches
