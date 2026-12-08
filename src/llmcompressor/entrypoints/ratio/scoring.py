# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import hashlib
import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import torch
from loguru import logger
from safetensors import safe_open
from safetensors.torch import save_file

from llmcompressor.entrypoints.model_free.overthink import _token_to_id


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def tokenizer_fingerprint(tokenizer) -> str:
    """Bind token IDs to an exact vocabulary, including added tokens."""
    vocab = sorted(tokenizer.get_vocab().items())
    return hashlib.sha256(json.dumps(vocab, ensure_ascii=True).encode()).hexdigest()


def resolve_candidate_tokens(tokenizer, tokens: Iterable[str]) -> list[int]:
    """Use the same single-token and leading-space semantics as OverthinkPenalizer."""
    token_ids = set()
    for token in tokens:
        if not isinstance(token, str) or not token:
            raise ValueError("Candidates must be nonempty token strings")
        token_id = _token_to_id(tokenizer, token)
        if token_id is None:
            logger.warning(f"Skipping RATIO candidate {token!r}: not a single token")
        else:
            token_ids.add(token_id)
    if not token_ids:
        raise ValueError("No candidate tokens resolve to single vocabulary entries")
    return sorted(token_ids)


@dataclass
class RatioTokenScores:
    """Candidate log probabilities at shared, teacher-forced response positions.

    Save one artifact per checkpoint. This allows large reference and quantized
    models to be scored in separate processes, without simultaneous residency.
    """

    token_ids: list[int]
    log_probs: torch.Tensor
    tokenizer_sha256: str
    prefix_sha256: str
    model_name: str = ""

    def __post_init__(self):
        if (
            not self.token_ids
            or any(not _is_int(t) or t < 0 for t in self.token_ids)
            or self.token_ids != sorted(set(self.token_ids))
        ):
            raise ValueError(
                "token_ids must be nonempty, sorted, unique vocabulary IDs"
            )
        if (
            self.log_probs.ndim != 2
            or self.log_probs.shape[0] == 0
            or self.log_probs.shape[1] != len(self.token_ids)
            or not self.log_probs.is_floating_point()
            or not torch.isfinite(self.log_probs).all()
            or (self.log_probs > 0).any()
        ):
            raise ValueError(
                "log_probs must be a finite, nonpositive [positions, tokens] array"
            )
        for digest in (self.tokenizer_sha256, self.prefix_sha256):
            if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                raise ValueError(
                    "Score artifacts require SHA256 tokenizer/prefix bindings"
                )

    def save(self, path: str | Path):
        save_file(
            {"log_probs": self.log_probs.detach().cpu().float().contiguous()},
            str(path),
            metadata={
                "format": "ratio-token-scores-v1",
                "token_ids": json.dumps(self.token_ids),
                "tokenizer_sha256": self.tokenizer_sha256,
                "prefix_sha256": self.prefix_sha256,
                "model_name": self.model_name,
            },
        )

    @classmethod
    def load(cls, path: str | Path) -> "RatioTokenScores":
        with safe_open(path, framework="pt", device="cpu") as file:
            metadata = file.metadata() or {}
            if metadata.get("format") != "ratio-token-scores-v1":
                raise ValueError("Unsupported RATIO score artifact format")
            return cls(
                token_ids=json.loads(metadata["token_ids"]),
                log_probs=file.get_tensor("log_probs"),
                tokenizer_sha256=metadata["tokenizer_sha256"],
                prefix_sha256=metadata["prefix_sha256"],
                model_name=metadata["model_name"],
            )


@torch.inference_mode()
def collect_token_scores(
    model: torch.nn.Module,
    tokenizer,
    samples: Iterable[dict],
    token_ids: list[int],
    *,
    chunk_size: int = 128,
    position_stride: int = 1,
    input_device: str | torch.device | None = None,
    model_name: str = "",
) -> RatioTokenScores:
    """Score one checkpoint on already-tokenized reference trajectories.

    Each sample contains ``input_ids`` (prompt followed by reference response),
    ``response_start`` (index of its first response token), and optionally
    ``response_end`` (exclusive; defaults to the sequence length). Only response
    targets are scored: target position t uses logits after input position t-1.
    Use response_end to exclude final answers from reasoning-only calibration.

    KV caching preserves the complete prefix across chunks. Full-vocabulary
    logits are materialized for at most chunk_size positions at a time; only
    candidate log probabilities are retained on CPU. position_stride subsamples
    response positions without truncating their context. Scores are raw model
    probabilities, before decoding penalties, temperature, or top-p filtering.
    The model must expose a Transformers-compatible causal-LM forward and cache.
    """
    if not _is_int(chunk_size) or chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer")
    if not _is_int(position_stride) or position_stride < 1:
        raise ValueError("position_stride must be a positive integer")
    if (
        not token_ids
        or any(not _is_int(t) or t < 0 for t in token_ids)
        or len(set(token_ids)) != len(token_ids)
    ):
        raise ValueError("token_ids must contain unique, nonnegative vocabulary IDs")
    token_ids = sorted(token_ids)
    if not set(token_ids).issubset(tokenizer.get_vocab().values()):
        raise ValueError("Candidate token IDs are outside the tokenizer vocabulary")
    if input_device is None:
        input_device = model.get_input_embeddings().weight.device
    input_device = torch.device(input_device)
    if input_device.type == "meta":
        raise ValueError("Pass input_device for models with offloaded meta embeddings")

    digest = hashlib.sha256()
    digest.update(f"ratio-prefixes-v1:stride={position_stride}".encode())
    collected = []
    was_training = model.training
    model.eval()
    try:
        for sample in samples:
            ids = sample["input_ids"]
            response_start = sample["response_start"]
            response_end = sample.get("response_end", len(ids))
            if (
                not isinstance(ids, list)
                or any(not _is_int(t) or t < 0 for t in ids)
                or not _is_int(response_start)
                or not _is_int(response_end)
                or not 1 <= response_start < response_end <= len(ids)
            ):
                raise ValueError(
                    "Expected input_ids and "
                    "1 <= response_start < response_end <= length"
                )
            digest.update(
                json.dumps([ids[:response_end], response_start, response_end]).encode()
            )
            digest.update(b"\n")
            past_key_values = None
            for start in range(0, response_end - 1, chunk_size):
                end = min(start + chunk_size, response_end - 1)
                outputs = model(
                    input_ids=torch.tensor([ids[start:end]], device=input_device),
                    attention_mask=torch.ones(
                        (1, end), device=input_device, dtype=torch.long
                    ),
                    past_key_values=past_key_values,
                    use_cache=True,
                    return_dict=True,
                )
                past_key_values = outputs.past_key_values
                if past_key_values is None:
                    raise ValueError(
                        "RATIO scoring requires a model with KV-cache support"
                    )
                if outputs.logits.shape[:2] != (1, end - start):
                    raise ValueError("Expected one logit vector per input position")
                if token_ids[-1] >= outputs.logits.shape[-1]:
                    raise ValueError(
                        "Candidate token IDs are outside the model vocabulary"
                    )

                first_target = max(response_start, start + 1)
                first_target += (response_start - first_target) % position_stride
                positions = list(
                    range(first_target - start - 1, end - start, position_stride)
                )
                if positions:
                    logits = outputs.logits[0, positions].float()
                    log_probs = logits[:, token_ids] - logits.logsumexp(
                        -1, keepdim=True
                    )
                    collected.append(log_probs.cpu())
                    del logits, log_probs
                del outputs
            del past_key_values
    finally:
        model.train(was_training)
    if not collected:
        raise ValueError("No response positions were collected")
    return RatioTokenScores(
        token_ids=token_ids,
        log_probs=torch.cat(collected),
        tokenizer_sha256=tokenizer_fingerprint(tokenizer),
        prefix_sha256=digest.hexdigest(),
        model_name=model_name,
    )
