# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Score checkpoints in separate processes, then fit RATIO penalties on CPU."""

import argparse
import itertools
import json
from pathlib import Path

import torch
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from llmcompressor.entrypoints.ratio import (
    RatioTokenScores,
    calibrate_ratio,
    collect_token_scores,
    resolve_candidate_tokens,
)


def _read_samples(path):
    with open(path) as file:
        for line in file:
            if line.strip():
                yield json.loads(line)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    collect = commands.add_parser("collect", help="Score one checkpoint")
    collect.add_argument("--model", required=True)
    collect.add_argument("--tokenizer", required=True, help="Base model tokenizer")
    collect.add_argument("--data", required=True, help="Tokenized reference JSONL")
    collect.add_argument(
        "--tokens", required=True, help="Reviewed candidate strings JSON"
    )
    collect.add_argument("--output", required=True)
    collect.add_argument("--device-map", default="auto")
    collect.add_argument("--input-device", help="Input device for offloaded embeddings")
    collect.add_argument(
        "--dtype", choices=["auto", "float32", "float16", "bfloat16"], default="auto"
    )
    collect.add_argument("--chunk-size", type=int, default=128)
    collect.add_argument("--position-stride", type=int, default=1)
    collect.add_argument("--max-samples", type=int)
    collect.add_argument("--trust-remote-code", action="store_true")
    fit = commands.add_parser(
        "fit", help="Fit paired score artifacts without loading models"
    )
    fit.add_argument("--reference", required=True)
    fit.add_argument("--quantized", nargs="+", required=True)
    fit.add_argument("--output", required=True)
    fit.add_argument("--min-events", type=int, default=16)
    fit.add_argument("--min-probability", type=float, default=1e-4)
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        parser.error(f"Output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)

    if args.command == "collect":
        if args.max_samples is not None and args.max_samples < 1:
            parser.error("--max-samples must be positive")
        if args.chunk_size < 1 or args.position_stride < 1:
            parser.error("--chunk-size and --position-stride must be positive")
        if not Path(args.data).is_file():
            parser.error(f"Reference data does not exist: {args.data}")
        tokenizer = AutoTokenizer.from_pretrained(
            args.tokenizer, trust_remote_code=args.trust_remote_code
        )
        with open(args.tokens) as file:
            tokens = json.load(file)
        if not isinstance(tokens, list):
            parser.error("--tokens must contain a JSON list of token strings")
        token_ids = resolve_candidate_tokens(tokenizer, tokens)
        dtype = "auto" if args.dtype == "auto" else getattr(torch, args.dtype)
        model = AutoModelForCausalLM.from_pretrained(
            args.model,
            device_map=args.device_map,
            dtype=dtype,
            trust_remote_code=args.trust_remote_code,
        )
        samples = _read_samples(args.data)
        if args.max_samples is not None:
            samples = itertools.islice(samples, args.max_samples)
        scores = collect_token_scores(
            model,
            tokenizer,
            tqdm(samples, total=args.max_samples, desc="Scoring trajectories"),
            token_ids,
            chunk_size=args.chunk_size,
            position_stride=args.position_stride,
            input_device=args.input_device,
            model_name=args.model,
        )
        scores.save(output)
        print(
            f"Saved {scores.log_probs.shape[0]} positions × "
            f"{len(token_ids)} tokens to {output}"
        )
    else:
        calibration = calibrate_ratio(
            RatioTokenScores.load(args.reference),
            [RatioTokenScores.load(path) for path in args.quantized],
            min_events=args.min_events,
            min_probability=args.min_probability,
        )
        calibration.save(output)
        print(
            f"Saved {len(calibration.penalties)} calibrated token penalties to {output}"
        )


if __name__ == "__main__":
    main()
