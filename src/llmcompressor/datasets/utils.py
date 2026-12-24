"""
Dataset utility functions for LLM compression workflows.

Provides helper functions for loading, processing, and formatting datasets used
in model compression pipelines. Handles dataset splitting, tokenization,
calibration data preparation, and dataloader creation for both training and
one-shot calibration workflows.
"""

import bisect
import math
from collections.abc import Iterator, Sequence, Sized
from typing import Any, Callable

import torch
from compressed_tensors.distributed import is_distributed
from datasets import Dataset
from loguru import logger
from torch import distributed as dist
from torch.utils.data import DataLoader, RandomSampler, Sampler
from transformers.data import (
    DataCollatorWithFlattening as HFDataCollatorWithFlattening,
)
from transformers.data import DataCollatorWithPadding, default_data_collator

from llmcompressor.args import DatasetArguments
from llmcompressor.transformers.data import TextGenerationDataset
from llmcompressor.typing import Processor

BS_WARNING_THRESHOLD = 16


def get_processed_dataset(
    dataset_args: DatasetArguments,
    processor: Processor | None = None,
) -> Dataset | None:
    """
    Loads dataset based on dataset_args.
    :param dataset_args: DatasetArguments that contain dataset loading and
        processing params
    :param processor: processor or tokenizer to use for dataset tokenization
    :return: A Dataset corresponding to the single split for calibration
    """
    if dataset_args.dataset is None:
        logger.warning(
            "Running oneshot without calibration data. This is expected for "
            "weight-only and dynamic quantization"
        )
        return

    splits = dataset_args.splits

    match splits:
        case None:
            split_str = None
        case str():
            split_str = splits
        case dict():
            if "calibration" in splits:
                split_str = splits["calibration"]
                if len(splits) > 1:
                    ignored_keys = set(splits.keys()) - {"calibration"}
                    logger.warning(
                        f"Ignoring extra keys in splits: {list(ignored_keys)}. "
                        "Only the 'calibration' split is used."
                    )
            else:
                raise ValueError(
                    "Passing `splits` as a dict is only supported when it contains a "
                    "`'calibration'` key during the deprecation period. "
                    "Please pass a split string instead."
                )

            logger.warning(
                "Passing `splits` as a dictionary is deprecated. "
                f"Extracted split string: '{split_str}'. "
                "Please pass `splits` as a string instead."
            )
        case list():
            split_str = splits[0] if len(splits) > 0 else None
            logger.warning(
                "Passing `splits` as a list is deprecated. "
                f"Using first element: '{split_str}'. "
                "Please pass `splits` as a string instead."
            )
        case _:
            raise ValueError(
                f"Invalid splits type: {type(splits)}. Expected a split string "
                "or the deprecated `{'calibration': ...}` form."
            )

    # default to custom dataset if dataset provided isn't a string
    registry_id = (
        dataset_args.dataset if isinstance(dataset_args.dataset, str) else "custom"
    )

    dataset = dataset_args.dataset
    if hasattr(dataset, "column_names") and "input_ids" in dataset.column_names:
        # dataset is already tokenized
        return dataset
    else:
        # dataset needs to be tokenized
        dataset_manager = TextGenerationDataset.load_from_registry(
            registry_id,
            dataset_args=dataset_args,
            split=split_str,
            processor=processor,
        )
        dataset = dataset_manager()

        # If no split was specified, a DatasetDict format is typically returned.
        # Fallback to the 'train' split for backward compatibility.
        if not isinstance(dataset, Dataset):
            if "train" in dataset:
                logger.warning(
                    "No split was specified, but a multi-split dataset was loaded. "
                    "Falling back to the 'train' split for calibration."
                )
                dataset = dataset["train"]
            else:
                raise ValueError(
                    "No split specified and 'train' split not found in dataset. "
                    "Please specify `splits` explicitly."
                )

        return dataset


def get_calibration_dataloader(
    dataset_args: DatasetArguments,
    processor: Processor,
) -> DataLoader | None:
    """
    Get the dataloader used for oneshot calibration.

    If dataset_args.dataset is already a PyTorch DataLoader,
    it is returned directly, bypassing dataset loading and tokenization.

    :param dataset_args: DatasetArguments that contains the dataset parameters.
    :param processor: Processor or the tokenizer of the model.
    :return: PyTorch dataloader object that contains the calibration
        dataset, or None for data-free flows.
    """
    if dataset_args.dataset is None:
        # weight-only quantization or dynamic quantization
        return None

    if isinstance(dataset_args.dataset, DataLoader):
        return dataset_args.dataset

    calibration_dataset = get_processed_dataset(
        dataset_args=dataset_args,
        processor=processor,
    )

    if calibration_dataset is None:
        return None

    return format_calibration_data(dataset_args, calibration_dataset, processor)


def format_calibration_data(
    args: DatasetArguments,
    tokenized_dataset: Dataset,
    processor: Processor,
) -> DataLoader:
    # Pin memory only when using workers (saves RAM for low-memory users when
    # num_workers=0; when num_workers>0, pin_memory speeds CPU->GPU transfer)
    num_workers = args.dataloader_num_workers
    pin_memory = torch.accelerator.is_available() and num_workers > 0
    # persistent_workers avoids worker respawn between epochs (only when
    # num_workers > 0). prefetch_factor is left at DataLoader default (2).
    kwargs: dict[str, Any] = {}
    if num_workers > 0:
        kwargs["persistent_workers"] = True

    collate_fn = _make_collate_fn(args, processor)
    if isinstance(collate_fn, HFDataCollatorWithFlattening):
        # flattened batches are formed by packing samples into a token budget, which
        # the sequential pipeline sets once it has planned memory usage
        if args.batch_size != 1:
            logger.warning(
                "`batch_size` is ignored when flattening batches. Batches are instead "
                "packed with as many samples as fit within the token budget"
            )
        kwargs["batch_sampler"] = _make_token_budget_sampler(args, tokenized_dataset)
    else:
        kwargs["batch_size"] = args.batch_size
        kwargs["sampler"] = _make_sampler(args, tokenized_dataset)

    return DataLoader(
        tokenized_dataset,
        collate_fn=collate_fn,
        pin_memory=pin_memory,
        num_workers=num_workers,
        **kwargs,
    )


def _make_collate_fn(args: DatasetArguments, processor: Processor) -> Callable:
    if isinstance(args.data_collator, Callable):
        return args.data_collator

    if args.data_collator == "truncation":
        if args.batch_size > BS_WARNING_THRESHOLD:
            logger.warning(
                f"Calibrating with batch sizes greater than {BS_WARNING_THRESHOLD} and "
                "`data_collator='truncation'` can lead to significant portions of the "
                "calibration dataset being deleted via truncation. Please consider "
                "reducing the calibration batch size or using filtering the dataset "
                "to use more uniform sequence lengths"
            )

        return DataCollatorWithTruncation(args.max_seq_length)

    elif args.data_collator == "padding":
        if args.batch_size > BS_WARNING_THRESHOLD:
            logger.warning(
                f"Calibrating with batch sizes greater than {BS_WARNING_THRESHOLD} and "
                "`data_collator='padding'` can lead to excess token used for padding, "
                "which slows down calibration time and calibrates on padding tokens not"
                " seen at runtime. Please consider reducing the calibration batch size "
                "or using filtering the dataset to use more uniform sequence lengths"
            )

        tokenizer = getattr(processor, "tokenizer", processor)
        if tokenizer.pad_token is None or tokenizer.pad_token_id < 0:
            logger.debug("Could not find padding token. Setting PAD token to EOS token")
            tokenizer.pad_token = tokenizer.eos_token

        if args.max_seq_length is not None:
            logger.warning(
                "Cannot use `data_collator='padding'` with `max_seq_length`. Ignoring "
                "truncation specified by `max_seq_length`"
            )

        return DataCollatorWithPadding(tokenizer)

    elif args.data_collator == "flattening":
        return DataCollatorWithFlattening()

    else:
        raise ValueError(f"Unknown data collator {args.data_collator}")


def _is_dist_and_same_ds(dataset: Dataset) -> bool:
    if not is_distributed():
        return False

    assert len(dataset) > 0, (
        "Dataset must have at least one sample on each"
        f"device but got None for rank={dist.get_rank()}"
    )

    # use _fingerprint if it exists, otherwise hash the first sample.
    # This isn't perfect but should work in most cases
    local_hash = getattr(dataset, "_fingerprint", str(abs(hash(str(dataset[0])))))

    all_hashes = [None for _ in range(dist.get_world_size())]
    dist.all_gather_object(all_hashes, local_hash)

    return all(local_hash == other_hash for other_hash in all_hashes)


def _get_partition_start_end(
    num_samples: int, index: int, num_partitions: int
) -> tuple[int, int]:
    # num_samples / num_partitions is average samples per partition
    # we multiply this number with the partition indices to get partition bounds
    # note that final partition has index+1 == num_partitions so it will
    # always get all samples
    start = math.floor(num_samples * (index / num_partitions))
    end = math.floor(num_samples * ((index + 1) / num_partitions))
    return start, end


def _select_calibration_samples(
    args: DatasetArguments, dataset: Dataset
) -> tuple[range, int | None]:
    """
    Select the range of dataset indices this rank calibrates with, partitioning the
    dataset across ranks when every rank was given the same dataset

    :return: the selected range of dataset indices and the number of samples to
        calibrate with, or None to calibrate with every selected sample
    """
    num_samples = args.num_calibration_samples
    indices = range(len(dataset))

    # detect whether we're in a distributed setting
    # but all ranks have the same dataset.
    if _is_dist_and_same_ds(dataset):
        logger.info(
            "Detected distributed setting with identical datasets across ranks. "
            "partitioning dataset across ranks."
        )
        num_samples = num_samples or len(dataset)
        start, end = _get_partition_start_end(
            num_samples, dist.get_rank(), dist.get_world_size()
        )
        indices = range(start, end)

    if num_samples is not None and num_samples > len(indices):
        logger.warning(
            f"Requested {num_samples} samples but the provided dataset only has "
            f"{len(indices)} samples."
        )
        num_samples = len(indices)

    return indices, num_samples


def _make_sampler(args: DatasetArguments, dataset: Dataset) -> Sampler:
    shuffle = args.shuffle_calibration_samples
    batch_size = args.batch_size

    indices, num_samples = _select_calibration_samples(args, dataset)
    if len(indices) < len(dataset):
        dataset = dataset.select(indices)

    if shuffle:
        if batch_size > 1:
            logger.warning(
                "Shuffling the dataset can lead to unoptimal batching for sequence "
                "lengths non-uniform sizes. When collating with truncation, this will "
                "delete a large number of tokens. When collating with padding, this "
                "will add a large number of padding tokens.\n\nPlease consider calling "
                "`oneshot` with `batch_size=1`"
            )

        return RandomSampler(dataset, num_samples=num_samples)
    else:
        return LengthAwareSampler(
            dataset, num_samples=num_samples, batch_size=batch_size
        )


def _make_token_budget_sampler(
    args: DatasetArguments, dataset: Dataset
) -> "TokenBudgetSampler":
    indices, num_samples = _select_calibration_samples(args, dataset)
    return TokenBudgetSampler(
        dataset,
        num_samples=num_samples,
        shuffle=args.shuffle_calibration_samples,
        indices=indices,
    )


class DataCollatorWithTruncation:
    def __init__(self, max_seq_length: int | None = None):
        self.max_seq_length = max_seq_length

    def __call__(
        self, features: list[dict[str, Any]], return_tensors: str = "pt"
    ) -> dict[str, Any]:
        for key in (
            "input_ids",
            "labels",
            "attention_mask",
            "loss_mask",
            "mm_token_type_ids",
        ):
            if any(key not in feature for feature in features):
                continue

            min_len = min(len(feature[key]) for feature in features)
            if self.max_seq_length is not None:
                min_len = min(min_len, self.max_seq_length)
            for feature in features:
                feature[key] = feature[key][:min_len]

        return default_data_collator(features, return_tensors)


class LengthAwareSampler(Sampler[int]):
    """
    Sample data in order of descending sequence length. Relies on `input_ids` or
    `decoder_input_ids` column existing in dataset

    :param data_source: dataset containing a `input_ids` or `decoder_input_ids` column
    :param num_samples: Maximum number of samples to sample. Shorted sequence lengths
        are truncated first
    """

    data_source: Sized
    replacement: bool

    def __init__(
        self,
        data_source: Dataset,
        num_samples: int | None = None,
        batch_size: int = 1,
    ) -> None:
        self.data_source = data_source
        self._num_samples = num_samples or len(data_source)
        self.batch_size = batch_size

        if "input_ids" in data_source.column_names:
            feature_name = "input_ids"
        elif "decoder_input_ids" in data_source.column_names:
            feature_name = "decoder_input_ids"
        else:
            logger.warning(f"Could not find input ids in {data_source.column_names}")
            self.order = range(len(data_source))
            return

        lengths = [len(sample) for sample in data_source[feature_name]]
        self.order = torch.argsort(torch.tensor(lengths), descending=True).tolist()
        self._calculate_and_log_batch_stats(lengths)

    def _calculate_and_log_batch_stats(self, lengths: list[int]):
        if self.batch_size == 1:
            return

        logger.debug(
            "LengthAwareSampler: Calculating batch statistics for "
            f"{self.num_samples} samples with batch size {self.batch_size}"
        )

        sorted_lengths = [lengths[i] for i in self.order][: self.num_samples]
        total_tokens_removed = 0
        total_tokens_added = 0

        for i in range(0, self.num_samples, self.batch_size):
            batch_lengths = sorted_lengths[i : i + self.batch_size]
            if not batch_lengths:
                continue

            shortest_in_batch = min(batch_lengths)
            longest_in_batch = max(batch_lengths)
            tokens_removed = sum(lgth - shortest_in_batch for lgth in batch_lengths)
            tokens_added = sum(longest_in_batch - lgth for lgth in batch_lengths)

            total_tokens_removed += tokens_removed
            total_tokens_added += tokens_added

        if total_tokens_removed > 0 or total_tokens_added > 0:
            logger.debug(
                f"LengthAwareSampler: Total token overhead - "
                f"removed (truncation): {total_tokens_removed}, "
                f"added (padding): {total_tokens_added}"
            )

    @property
    def num_samples(self) -> int:
        return self._num_samples

    def __iter__(self) -> Iterator[int]:
        return iter(self.order[: self._num_samples])

    def __len__(self) -> int:
        return self._num_samples


class DataCollatorWithFlattening(HFDataCollatorWithFlattening):
    """
    Concatenate every sample of a batch into a single sequence of shape
    `[1, total_tokens]` without padding or truncation. Sequence boundaries are
    communicated to the model through `position_ids`, which restart at every
    sample, and through `cu_seq_lens_q` and `cu_seq_lens_k`, the cumulative sample
    lengths. Linear attention layers (ex. Gated DeltaNet) rely on the latter to
    avoid carrying state across samples. `seq_idx`, the sample index of every token,
    is also returned for layers which need per-token sample ids (ex. Qwen4-MoE
    n-gram embeddings and short convolutions, Mamba layers).

    Extends `transformers.DataCollatorWithFlattening` to also flatten `loss_mask`,
    which is used for masked calibration (see `use_loss_mask`). The python-int
    `max_length_q` and `max_length_k` flash attention kwargs are not returned,
    since they would be traced as constants; flash attention infers them from
    `position_ids`. Pair with `TokenBudgetSampler` to control the number of tokens
    in each batch

    :param return_flash_attn_kwargs: whether to return `cu_seq_lens_q` and
        `cu_seq_lens_k`. Defaults to True
    :param return_seq_idx: whether to return `seq_idx`. Defaults to True
    """

    def __init__(
        self,
        *args,
        return_flash_attn_kwargs: bool = True,
        return_seq_idx: bool = True,
        **kwargs,
    ):
        super().__init__(
            *args,
            return_flash_attn_kwargs=return_flash_attn_kwargs,
            return_seq_idx=return_seq_idx,
            **kwargs,
        )

    def __call__(self, features, return_tensors=None, separator_id=None):
        features = [feature for feature in features if len(feature["input_ids"]) > 0]
        batch = super().__call__(features, return_tensors, separator_id)
        batch.pop("max_length_q", None)
        batch.pop("max_length_k", None)

        if len(features) > 0 and all("loss_mask" in feature for feature in features):
            loss_mask = []
            for feature in features:
                mask = feature["loss_mask"]
                loss_mask += mask.tolist() if hasattr(mask, "tolist") else list(mask)
            batch["loss_mask"] = torch.tensor([loss_mask], dtype=torch.int64)

        return batch


class TokenBudgetSampler(Sampler[list[int]]):
    """
    Batch sampler which packs samples into batches of at most `token_budget` total
    tokens, intended for use with `DataCollatorWithFlattening`. Samples are never
    split across batches, so no truncation or padding is required.

    Samples are packed using best-fit decreasing: samples are visited from longest
    to shortest, and each sample is placed into the batch with the least remaining
    room which can still hold it. If `shuffle` is enabled, samples are instead
    visited in a random order. Batches are yielded in the order they were opened,
    so the first batch is typically the largest.

    `token_budget` may be modified after initialization; for example, the sequential
    pipeline sets it to the number of tokens which fit within memory. While the
    token budget is None, each sample is yielded as its own batch

    :param data_source: dataset containing a `input_ids` or `decoder_input_ids` column
    :param num_samples: maximum number of samples to use. When not shuffling, the
        shortest samples are dropped first
    :param shuffle: whether to visit samples in a random order
    :param token_budget: maximum number of tokens per batch
    :param indices: dataset indices to sample from. Defaults to the entire dataset
    :param generator: generator used for shuffling
    """

    def __init__(
        self,
        data_source: Dataset,
        num_samples: int | None = None,
        shuffle: bool = False,
        token_budget: int | None = None,
        indices: Sequence[int] | None = None,
        generator: torch.Generator | None = None,
    ):
        self.data_source = data_source
        self.token_budget = token_budget

        if indices is None:
            indices = range(len(data_source))
        indices = list(indices)

        if "input_ids" in data_source.column_names:
            feature_name = "input_ids"
        elif "decoder_input_ids" in data_source.column_names:
            feature_name = "decoder_input_ids"
        else:
            raise ValueError(
                "TokenBudgetSampler requires an `input_ids` or `decoder_input_ids` "
                f"column, but dataset has columns {data_source.column_names}"
            )

        if len(indices) < len(data_source):
            data_source = data_source.select(indices)
        lengths = [len(sample) for sample in data_source[feature_name]]
        num_samples = len(indices) if num_samples is None else num_samples

        if shuffle:
            order = torch.randperm(len(indices), generator=generator).tolist()
        else:
            # stable sort, so that equal-length samples keep dataset order
            order = sorted(range(len(indices)), key=lambda i: -lengths[i])

        # empty samples contribute no tokens and cannot be flattened
        self._samples = [
            (indices[i], lengths[i]) for i in order[:num_samples] if lengths[i] > 0
        ]

    @property
    def max_sample_length(self) -> int:
        return max((length for _, length in self._samples), default=0)

    def _pack(self) -> list[list[int]]:
        if self.token_budget is None:
            return [[index] for index, _ in self._samples]

        if self.max_sample_length > self.token_budget:
            raise ValueError(
                f"Cannot pack a sample of {self.max_sample_length} tokens into a "
                f"token budget of {self.token_budget} tokens without truncation. "
                "Consider reducing `max_seq_length`, filtering long samples from "
                "the dataset, or increasing `gpu_memory_utilization`"
            )

        # best-fit: `free` holds (remaining tokens, batch index) sorted by remaining
        batches: list[list[int]] = []
        free: list[tuple[int, int]] = []
        for index, length in self._samples:
            position = bisect.bisect_left(free, (length, -1))
            if position < len(free):
                remaining, batch_index = free.pop(position)
                batches[batch_index].append(index)
            else:
                remaining, batch_index = self.token_budget, len(batches)
                batches.append([index])

            remaining -= length
            if remaining > 0:
                bisect.insort(free, (remaining, batch_index))

        return batches

    def __iter__(self) -> Iterator[list[int]]:
        return iter(self._pack())

    def __len__(self) -> int:
        return len(self._pack())


def get_rank_partition(split: str, num_samples: int) -> str:
    """
    Utility for splitting data in a distributed setting and
    also works in non-distributed setting

    :param split: the split string to partition, e.g. "train"
    :param num_samples: the total number of samples in the dataset to partition
    :return: a partitioned split string

    Usage example:

    DATASET_ID = "HuggingFaceH4/ultrachat_200k"
    DATASET_SPLIT = "train_sft"
    NUM_CALIBRATION_SAMPLES = 256

    split = get_rank_partition(DATASET_SPLIT, NUM_CALIBRATION_SAMPLES)
    ds = load_dataset(
        DATASET_ID,
        split=split,
    )

    for S samples and D devices, when S is not perfectly divisible by D,
    we give each device at least S//D samples and distribute
    the remaining samples as evenly as possible across all devices
    """
    assert (
        "[" not in split
    ), "Split string should not already contain partitioning brackets"

    rank = dist.get_rank() if dist.is_initialized() else 0
    world_size = dist.get_world_size() if dist.is_initialized() else 1

    start, end = _get_partition_start_end(num_samples, rank, world_size)
    return f"{split}[{start}:{end}]"
