"""
Packed ("flattened") calibration data.

``data_collator="flatten"`` concatenates the unpadded tokens of several calibration
samples into a single row, with ``position_ids`` restarting at zero for each sample, so
that calibration wastes no tokens on padding or truncation. Packed calibration produces
the same scales as ``batch_size=1`` run in the same order once the moving-average
observers average per token rather than per batch.

All of the flattening-specific logic lives here: the collator that packs a batch, the
checks that a model keeps packed samples apart, and the validation the sequential
pipeline runs before calibrating. ``datasets.utils`` only dispatches to this module.
"""

from typing import TYPE_CHECKING, Any, Callable

import torch
from compressed_tensors.modeling import attention as ct_attention
from loguru import logger
from transformers.data import (
    DataCollatorWithFlattening as HFDataCollatorWithFlattening,
)

from llmcompressor.datasets.samplers import LengthAwareSampler, TokenAwareSampler

if TYPE_CHECKING:
    from datasets import Dataset
    from torch.utils.data import DataLoader

    from llmcompressor.modifiers import Modifier

__all__ = [
    "DataCollatorWithFlattening",
    "HFDataCollatorWithFlattening",
    "build_flatten_sampler",
    "check_flattening_support",
    "get_attention_implementation",
    "is_packing_collator",
    "supports_packed_attention",
    "validate_flattening_pipeline",
]

# layer types (transformers `config.layer_types`) whose token mixing is masked
# self-attention, so a packed row's samples stay apart when the mask is block-diagonal.
# Any other type (e.g. "linear_attention", "hybrid") carries recurrent state across the
# packed boundary regardless of the mask
ATTENTION_LAYER_TYPES = frozenset(
    {"full_attention", "sliding_attention", "chunked_attention"}
)


class DataCollatorWithFlattening(HFDataCollatorWithFlattening):
    """
    Pack a batch's unpadded text samples into one row, with ``position_ids`` restarting
    at 0 for each sample, so that nothing is padded or truncated (other than each sample
    to ``max_seq_length``). Unlike :class:`transformers.DataCollatorWithFlattening`, it
    keeps ``loss_mask`` so AWQ's ``use_loss_mask`` still masks tokens, drops ``labels``
    (calibration computes no loss), and refuses features that packing would not keep
    separate.

    :param max_seq_length: optional per-sample token limit
    """

    def __init__(self, max_seq_length: int | None = None):
        super().__init__()
        self.max_seq_length = max_seq_length

    def __call__(
        self, features: list[dict[str, Any]], return_tensors: str | None = None
    ) -> dict[str, Any]:
        if return_tensors is None:
            return_tensors = self.return_tensors
        if return_tensors != "pt":
            raise ValueError("Calibration requires PyTorch tensors")

        # loss_mask is kept for every sample, or for none, so that the concatenated mask
        # lines up with the packed input_ids
        keep_loss_mask = any("loss_mask" in sample for sample in features)

        samples = []
        loss_masks = []
        for sample in features:
            unsupported = sample.keys() - {
                "input_ids",
                "labels",
                "attention_mask",
                "loss_mask",
            }
            if unsupported:
                raise ValueError(
                    f"Unsupported features for text packing: {sorted(unsupported)}"
                )

            ids = torch.as_tensor(sample["input_ids"])
            if ids.ndim != 1 or not ids.numel():
                raise ValueError(
                    "Packing requires a nonempty, flat sequence of input_ids"
                )
            if "attention_mask" in sample:
                mask = torch.as_tensor(sample["attention_mask"])
                if mask.shape != ids.shape or not torch.all(mask == 1):
                    raise ValueError("Packing requires an all-ones attention_mask")

            # feed the parent only input_ids (no labels), so it fills position_ids and
            # leaves no loss to compute; each sample is truncated to max_seq_length
            samples.append({"input_ids": ids[: self.max_seq_length].tolist()})
            if keep_loss_mask:
                loss_mask = torch.as_tensor(sample["loss_mask"])
                if loss_mask.shape != ids.shape:
                    raise ValueError("loss_mask must match input_ids")
                loss_masks.append(loss_mask[: self.max_seq_length])

        batch = super().__call__(samples, return_tensors=return_tensors)
        batch.pop("labels", None)
        if keep_loss_mask:
            batch["loss_mask"] = torch.cat(loss_masks).unsqueeze(0)
        return batch


def build_flatten_sampler(
    dataset: "Dataset",
    num_samples: int,
    batch_size: int,
    max_seq_length: int | None,
) -> TokenAwareSampler:
    """
    Build the batch sampler for packed calibration. Packing concatenates a batch into
    one unpadded row, so samples keep their given order and a batch costs the sum of its
    samples' lengths -- exactly the :class:`TokenAwareSampler` policy, rather than the
    length-grouped :class:`LengthAwareSampler` used for padding and truncation.

    :param dataset: tokenized calibration dataset
    :param num_samples: number of samples to batch, taken from the start of the dataset
    :param batch_size: number of samples per batch before any token budget is set
    :param max_seq_length: per-sample token limit the collator truncates to, so a packed
        row costs the sum of its samples' capped lengths
    :return: an order-preserving, sum-of-lengths batch sampler
    """
    indices = list(range(num_samples))
    # the collator truncates each sample to max_seq_length, so count the capped length
    lengths = LengthAwareSampler._sample_lengths(dataset, indices, max_seq_length)
    return TokenAwareSampler(indices, lengths, batch_size)


def validate_flattening_pipeline(
    model: torch.nn.Module,
    dataloader: "DataLoader",
    modifiers: list["Modifier"],
) -> None:
    """
    Validate a calibration run before the sequential pipeline reads its data. Refuses
    the raw transformers flattening collator (which keeps no loss mask and validates no
    model support), and, when packing, checks the model keeps packed samples apart and
    that no modifier would merge the samples of a packed row.

    :param model: model being calibrated
    :param dataloader: calibration dataloader, whose ``collate_fn`` may pack samples
    :param modifiers: modifiers that will calibrate the model
    :raises ValueError: if the raw collator is used, the model cannot pack, or a
        modifier is incompatible with packing
    """
    collator = getattr(dataloader, "collate_fn", None)

    # the raw transformers collator reaches calibration either through a prebuilt
    # DataLoader or as a `data_collator` argument; both leave it on `collate_fn`
    if isinstance(collator, HFDataCollatorWithFlattening) and not isinstance(
        collator, DataCollatorWithFlattening
    ):
        raise ValueError(
            'Use data_collator="flatten" for calibration with packed samples'
        )

    if not isinstance(collator, DataCollatorWithFlattening):
        return

    check_flattening_support(model)

    # AutoRound batches its captured inputs along the batch dimension and pads their
    # position ids, which would merge the samples of a packed row
    if any(type(modifier).__name__ == "AutoRoundModifier" for modifier in modifiers):
        raise ValueError(
            'data_collator="flatten" is not supported with AutoRoundModifier'
        )


def check_flattening_support(model: torch.nn.Module) -> None:
    """
    Check that calibrating ``model`` on batches packed by
    :class:`DataCollatorWithFlattening` matches calibrating on each sample separately.

    Rather than matching the model against a hand-maintained list of architectures, this
    validates the two mechanisms packing relies on, without running the model:

    1. Every layer mixes tokens with masked self-attention (``config.layer_types``), so
       a block-diagonal mask keeps packed samples apart. Recurrent or linear-attention
       layers carry state across the packed boundary regardless of the mask.
    2. Positions come from ``position_ids`` (rotary embeddings), which restart per
       sample. Absolute or ALiBi positions instead span the whole packed row.

    Eager and sdpa attention satisfy both but build a seq_len x seq_len mask for each
    packed row, so a warning suggests flex or flash attention.

    :param model: model being calibrated
    :raises ValueError: if packing is not known to keep samples apart in this model
    """
    config = getattr(model, "config", None)
    text_config = (
        config.get_text_config() if hasattr(config, "get_text_config") else config
    )

    layer_types = getattr(text_config, "layer_types", None)
    if layer_types is not None and not set(layer_types) <= ATTENTION_LAYER_TYPES:
        unsupported = sorted(set(layer_types) - ATTENTION_LAYER_TYPES)
        raise ValueError(
            'data_collator="flatten" packs samples into one row, but this model has '
            f"{unsupported} layers, which carry state across packed samples regardless "
            "of the attention mask. Use the truncation or padding data collator instead"
        )

    if not _uses_rotary_positions(model, text_config):
        raise ValueError(
            'data_collator="flatten" packs samples into one row and restarts '
            "`position_ids` for each, which only keeps samples apart in models whose "
            "positions come from `position_ids` (rotary embeddings). This model's "
            "positions span the whole packed row, so its samples would leak into each "
            "other. Use the truncation or padding data collator instead"
        )

    implementation = get_attention_implementation(model)
    if not supports_packed_attention(implementation):
        logger.warning(
            f'data_collator="flatten" with {implementation} attention builds the full '
            "attention mask of every packed row, which needs memory quadratic in its "
            "length. Loading the model with attn_implementation='flex_attention' or "
            "'flash_attention_2' avoids it"
        )


def _uses_rotary_positions(model: torch.nn.Module, text_config: Any) -> bool:
    """
    :return: whether the model encodes positions from `position_ids` using rotary
        embeddings, so that a packed row's restarted positions keep its samples apart.
        Checks the instantiated modules first (the ground truth), then the config
    """
    for module in model.modules():
        if "RotaryEmbedding" in type(module).__name__:
            return True
    return getattr(text_config, "rope_parameters", None) is not None or (
        getattr(text_config, "rope_theta", None) is not None
    )


def get_attention_implementation(model: torch.nn.Module) -> str:
    """
    :param model: model being calibrated
    :return: the attention implementation the model runs, looking through the hooked
        implementation compressed-tensors installs for attention and KV cache
        quantization
    """
    implementation = (
        getattr(getattr(model, "config", None), "_attn_implementation", None) or "eager"
    )
    if implementation == getattr(ct_attention, "HOOKED_ATTENTION_NAME", None):
        implementation = ct_attention.QuantizedAttentionImpl._original_impl
    return implementation


def supports_packed_attention(implementation: str) -> bool:
    """
    :param implementation: attention implementation, see `get_attention_implementation`
    :return: whether it attends within packed samples without building the full
        attention mask of the row (flex or flash attention, including hub kernels)
    """
    return "flash" in implementation or "flex" in implementation


# used by `datasets.utils` to decide the sampler and length capping for packing
def is_packing_collator(data_collator: str | Callable) -> bool:
    """:return: whether `data_collator` packs samples into unpadded rows."""
    return data_collator == "flatten" or isinstance(
        data_collator, DataCollatorWithFlattening
    )
