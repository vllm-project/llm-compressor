"""Build a ~2.5M + ~2.5M token calibration mix: RazorCal + Qwen3.6 SWE-smith traces."""

import os
import random

from datasets import Dataset, concatenate_datasets, load_dataset
from transformers import AutoTokenizer

from llmcompressor.args import DatasetArguments
from llmcompressor.transformers.data import TextGenerationDataset

MODEL_ID = "Qwen/Qwen3.6-35B-A3B"
TOKENS_PER_SOURCE = 2_500_000
OUT = os.path.join(os.environ.get("WORK_DIR", "mone_qwen36"), "calib_mix")

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)


def take_tokens(ds: Dataset, budget: int, seed: int = 0) -> Dataset:
    """Shuffle and take whole samples until ~budget tokens (closest cumulative sum)."""
    lengths = [len(x) for x in ds["input_ids"]]
    order = list(range(len(ds)))
    random.Random(seed).shuffle(order)
    picked, total = [], 0
    for i in order:
        if total >= budget:
            break
        # stop if adding this sample overshoots more than stopping short
        if total + lengths[i] - budget > budget - total:
            continue
        picked.append(i)
        total += lengths[i]
    return ds.select(picked), total


# RazorCal, rendered with the Qwen3.6 chat template (tools forwarded); no truncation
args = DatasetArguments(dataset="razorcal", pad_to_max_length=False)
razorcal = TextGenerationDataset.load_from_registry(
    "razorcal", dataset_args=args, split="train", processor=tokenizer
)()
razorcal = razorcal.select_columns(["input_ids"])
print(
    "razorcal",
    len(razorcal),
    "samples",
    sum(map(len, razorcal["input_ids"])),
    "tokens",
    "max",
    max(map(len, razorcal["input_ids"])),
)
razorcal, rc_tokens = take_tokens(razorcal, TOKENS_PER_SOURCE)

# SWE-smith traces, already tokenized with the Qwen3.6 tokenizer + chat template
swe = load_dataset(
    "inference-optimization/qwen3.6-35b-a3b-swesmith-traces", split="train"
)
swe = swe.select_columns(["input_ids"])
print(
    "swesmith",
    len(swe),
    "samples",
    sum(map(len, swe["input_ids"])),
    "tokens",
    "max",
    max(map(len, swe["input_ids"])),
)
swe, swe_tokens = take_tokens(swe, TOKENS_PER_SOURCE)

mix = concatenate_datasets([razorcal.cast(swe.features), swe])
print(
    f"MIX razorcal: {len(razorcal)} samples / {rc_tokens} tokens; "
    f"swesmith: {len(swe)} samples / {swe_tokens} tokens; "
    f"total {rc_tokens + swe_tokens}"
)
mix.save_to_disk(OUT)
