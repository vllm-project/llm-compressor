"""Build a ~2.5M + ~2.5M token calibration mix: RazorCal + Qwen4 SWE-smith traces.

The Qwen4 trace dataset has one row per assistant turn, and each row repeats its
conversation so far as the prompt. To weight every conversation once, as with whole
traces, only the last turn of each task is used: it contains the entire conversation
seen by the model, followed by the final completion.
"""

import os
import random
from collections import defaultdict

from datasets import Dataset, concatenate_datasets, load_dataset
from transformers import AutoTokenizer

from llmcompressor.args import DatasetArguments
from llmcompressor.transformers.data import TextGenerationDataset

MODEL_ID = "Qwen/Qwen4-35B-A3B"
TRACES_ID = "inference-optimization/qwen4-35b-a3b-swesmith-traces"
TOKENS_PER_SOURCE = 2_500_000
OUT = os.path.join(os.environ.get("WORK_DIR", "mone_qwen4"), "calib_mix")

# `tokenizer-compat` is a standard tokenizers serialization of Qwen4's (remote code)
# tiktoken tokenizer, with the same vocabulary and chat template
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, subfolder="tokenizer-compat")


def take_tokens(ds: Dataset, budget: int, seed: int = 0) -> tuple[Dataset, int]:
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


def describe(name: str, ds: Dataset):
    lengths = list(map(len, ds["input_ids"]))
    print(f"{name}: {len(ds)} samples, {sum(lengths)} tokens, max {max(lengths)}")


# RazorCal, rendered with the Qwen4 chat template (tools forwarded); no truncation
args = DatasetArguments(dataset="razorcal", pad_to_max_length=False)
razorcal = TextGenerationDataset.load_from_registry(
    "razorcal", dataset_args=args, split="train", processor=tokenizer
)()
razorcal = razorcal.select_columns(["input_ids"])
describe("razorcal", razorcal)
razorcal, rc_tokens = take_tokens(razorcal, TOKENS_PER_SOURCE)

# Qwen4 SWE-smith traces: exact token ids returned by vLLM, last turn of each task
traces = load_dataset(TRACES_ID, split="train")
describe("swesmith (all turns)", traces)
last_turn = {}
for index, (row_id, task) in enumerate(zip(traces["id"], traces["primary_id"])):
    turn = int(row_id.rsplit("_", 1)[1])
    if task not in last_turn or turn > last_turn[task][0]:
        last_turn[task] = (turn, index)
turns_per_task = defaultdict(int)
for task in traces["primary_id"]:
    turns_per_task[task] += 1
assert all(turn + 1 == turns_per_task[task] for task, (turn, _) in last_turn.items())
swe = traces.select(sorted(index for _, index in last_turn.values()))
swe = swe.select_columns(["input_ids"])
describe("swesmith (last turns)", swe)
swe, swe_tokens = take_tokens(swe, TOKENS_PER_SOURCE)

mix = concatenate_datasets([razorcal.cast(swe.features), swe])
describe("mix", mix)
print(
    f"MIX razorcal: {len(razorcal)} samples / {rc_tokens} tokens; "
    f"swesmith: {len(swe)} samples / {swe_tokens} tokens; "
    f"total {rc_tokens + swe_tokens}"
)
mix.save_to_disk(OUT)
