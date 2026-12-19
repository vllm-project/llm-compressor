"""RTN and block-wise QAD with MXFP4 weights and dynamic FP8 activations."""

import argparse
import random
import re
from copy import deepcopy
from pathlib import Path

import torch
from compressed_tensors.quantization.quant_scheme import MXFP4xFP8, QuantizationScheme
from datasets import Dataset, load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

from llmcompressor import oneshot
from llmcompressor.modifiers.qad import QADModifier
from llmcompressor.modifiers.quantization import QuantizationModifier
from llmcompressor.utils import load_context

SEED = 42


def calibration_dataset(tokenizer, samples, length):
    rows = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")[
        "text"
    ]
    starts = [
        i
        for i, row in enumerate(rows)
        if re.fullmatch(r"= (?![=]).*? (?<![=] )=", row.strip())
    ]
    articles = list(zip(starts, starts[1:] + [len(rows)]))
    rng = random.Random(SEED)
    rng.shuffle(articles)
    windows = []
    for first, last in articles:
        ids = tokenizer.encode("".join(rows[first:last]), add_special_tokens=False)
        if len(ids) < length:
            continue
        offset = rng.randrange(len(ids) - length + 1)
        windows.append(ids[offset : offset + length])
        if len(windows) == samples:
            return Dataset.from_dict(
                {"input_ids": windows, "attention_mask": [[1] * length] * samples}
            )
    raise ValueError("WikiText has too few articles for the requested calibration set")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--max-seq-length", type=int, default=128)
    args = parser.parse_args()
    if args.samples < 2 or args.max_seq_length < 1:
        parser.error(
            "--samples must be at least 2 and --max-seq-length must be positive"
        )
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError(f"Output directory is not empty: {args.output}")

    set_seed(SEED)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    dataset = calibration_dataset(tokenizer, args.samples, args.max_seq_length)
    with load_context():
        model = AutoModelForCausalLM.from_pretrained(
            args.model, dtype=torch.bfloat16, attn_implementation="eager"
        )
    scheme = QuantizationScheme(targets=["Linear"], **deepcopy(MXFP4xFP8))
    scheme.weights.observer = "memoryless_minmax"
    oneshot(
        model=model,
        processor=tokenizer,
        dataset=dataset,
        recipe=[
            QuantizationModifier(config_groups={"group_0": scheme}, ignore=["lm_head"]),
            QADModifier(num_epochs=1, lr=2e-6, reobserve_weights=False, seed=SEED),
        ],
        pipeline="sequential",
        sequential_targets=["Qwen3DecoderLayer"],
        sequential_targets_per_subgraph=1,
        propagate_error=False,
        log_sequential_error=False,
        sequential_offload_device="cpu",
        batch_size=1,
        num_calibration_samples=args.samples,
        max_seq_length=args.max_seq_length,
        shuffle_calibration_samples=False,
    )
    model.save_pretrained(
        args.output,
        save_compressed=True,
        max_shard_size="4GB",
        save_original_format=False,
    )
    tokenizer.save_pretrained(args.output)


if __name__ == "__main__":
    main()
