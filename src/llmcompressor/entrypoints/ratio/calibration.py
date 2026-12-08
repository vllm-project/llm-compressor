# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from statistics import median

import torch

from .scoring import RatioTokenScores, tokenizer_fingerprint


@dataclass
class RatioCalibration:
    """Portable, positive per-token penalties; inference subtracts these values.

    This experimental variant fits TSPD on a reviewed candidate list. It omits
    the paper's full QRBA discovery and reasoning-context validation workflow.
    """

    penalties: dict[int, float]
    tokenizer_sha256: str
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        if not self.penalties or any(
            not isinstance(t, int)
            or isinstance(t, bool)
            or t < 0
            or isinstance(p, bool)
            or not isinstance(p, (int, float))
            or not math.isfinite(p)
            or p <= 0
            for t, p in self.penalties.items()
        ):
            raise ValueError(
                "Penalties must map nonnegative token IDs to finite positive values"
            )
        if len(self.tokenizer_sha256) != 64 or any(
            c not in "0123456789abcdef" for c in self.tokenizer_sha256
        ):
            raise ValueError("Calibrations require a tokenizer SHA256 binding")

    def validate_tokenizer(self, tokenizer):
        if tokenizer_fingerprint(tokenizer) != self.tokenizer_sha256:
            raise ValueError(
                "RATIO calibration was fitted with a different tokenizer vocabulary"
            )
        if not set(self.penalties).issubset(tokenizer.get_vocab().values()):
            raise ValueError("Penalty token IDs are outside the tokenizer vocabulary")

    def to_logit_bias(self, tokenizer, strength: float = 1.0) -> dict[int, float]:
        """Return signed biases for vLLM SamplingParams or its OpenAI API.

        strength=1 reproduces the fitted correction. Zero disables it for an
        ablation; a strength sweep does not require rescoring checkpoints.
        """
        self.validate_tokenizer(tokenizer)
        if isinstance(strength, bool) or not math.isfinite(strength) or strength < 0:
            raise ValueError("strength must be finite and nonnegative")
        biases = {token: -strength * value for token, value in self.penalties.items()}
        if not all(math.isfinite(value) for value in biases.values()):
            raise ValueError("Scaled penalties overflowed")
        return biases

    def save(self, path: str | Path):
        payload = {
            "format": "ratio-calibration-v1",
            "method": "ratio-lite-reviewed-candidates",
            "tokenizer_sha256": self.tokenizer_sha256,
            "penalties": {str(t): p for t, p in sorted(self.penalties.items())},
            "metadata": self.metadata,
        }
        with open(path, "w") as file:
            json.dump(payload, file, indent=2, allow_nan=False)
            file.write("\n")

    @classmethod
    def load(cls, path: str | Path) -> "RatioCalibration":
        with open(path) as file:
            payload = json.load(file)
        if payload.get("format") != "ratio-calibration-v1":
            raise ValueError("Unsupported RATIO calibration format")
        penalties = payload["penalties"]
        if not isinstance(penalties, dict) or any(
            not key.isascii() or not key.isdecimal() or str(int(key)) != key
            for key in penalties
        ):
            raise ValueError("Penalty keys must be canonical nonnegative token IDs")
        return cls(
            penalties={int(t): p for t, p in penalties.items()},
            tokenizer_sha256=payload["tokenizer_sha256"],
            metadata=payload.get("metadata", {}),
        )


def _log_odds(log_probs: torch.Tensor) -> torch.Tensor:
    # Work in float64 and avoid log(0) when a float32 softmax rounded p to 1.
    log_probs = log_probs.double().clamp(max=-torch.finfo(torch.float64).eps)
    return log_probs - torch.log(-torch.expm1(log_probs))


def calibrate_ratio(
    reference: RatioTokenScores,
    quantized: list[RatioTokenScores],
    *,
    min_events: int = 16,
    min_probability: float = 1e-4,
) -> RatioCalibration:
    """Fit RATIO TSPD (paper equations 5-8) over reviewed candidate tokens.

    For each quantized model, retain sufficiently probable candidate events,
    require a positive mean log-probability shift, and take the median positive
    log-odds correction. Take the minimum strength across quantized models,
    then normalize by the median across retained tokens. These support and
    probability gates approximate selection and are NOT the paper's full QRBA.

    Passing AWQ and GPTQ score artifacts gives the paper's conservative
    cross-quantizer aggregation. Passing one quantized artifact is an explicit
    single-checkpoint simplification, recorded in the exported metadata.
    """
    if not quantized:
        raise ValueError("At least one quantized score artifact is required")
    if (
        not isinstance(min_events, int)
        or isinstance(min_events, bool)
        or min_events < 1
    ):
        raise ValueError("min_events must be a positive integer")
    if not math.isfinite(min_probability) or not 0 <= min_probability < 1:
        raise ValueError("min_probability must be in [0, 1)")
    for scores in quantized:
        if scores.tokenizer_sha256 != reference.tokenizer_sha256:
            raise ValueError("Score artifacts have different tokenizer vocabularies")
        if scores.prefix_sha256 != reference.prefix_sha256:
            raise ValueError(
                "Score artifacts must use identical reference prefixes and positions"
            )
        if (
            scores.token_ids != reference.token_ids
            or scores.log_probs.shape != reference.log_probs.shape
        ):
            raise ValueError(
                "Score artifacts must have identical token IDs and score shapes"
            )

    log_floor = math.log(min_probability) if min_probability else -math.inf
    reference_probs = reference.log_probs.detach().cpu().double()
    reference_odds = _log_odds(reference_probs)
    per_model = []
    for scores in quantized:
        quantized_probs = scores.log_probs.detach().cpu().double()
        active = torch.maximum(reference_probs, quantized_probs) >= log_floor
        shifts = quantized_probs - reference_probs
        positive = active & (shifts > 0)
        corrections = _log_odds(quantized_probs) - reference_odds
        evidence = {}
        for col, token in enumerate(reference.token_ids):
            count = int(positive[:, col].sum())
            active_count = int(active[:, col].sum())
            mean_shift = (
                float(shifts[active[:, col], col].mean()) if active_count else 0.0
            )
            raw = (
                float(corrections[positive[:, col], col].quantile(0.5))
                if count
                else 0.0
            )
            evidence[token] = {
                "active_events": active_count,
                "positive_events": count,
                "mean_log_probability_shift": mean_shift,
                "median_positive_log_odds": raw,
                "retained": count >= min_events and mean_shift > 0 and raw > 0,
            }
        per_model.append(evidence)

    strengths = {
        token: min(model[token]["median_positive_log_odds"] for model in per_model)
        for token in reference.token_ids
        if all(model[token]["retained"] for model in per_model)
    }
    if not strengths:
        raise ValueError(
            "No candidate tokens have sufficient positive shifts "
            "in every quantized model"
        )
    normalizer = median(strengths.values())
    return RatioCalibration(
        penalties={token: raw / normalizer for token, raw in strengths.items()},
        tokenizer_sha256=reference.tokenizer_sha256,
        metadata={
            "reference_model": reference.model_name,
            "quantized_models": [scores.model_name for scores in quantized],
            "single_quantizer": len(quantized) == 1,
            "prefix_sha256": reference.prefix_sha256,
            "num_positions": reference.log_probs.shape[0],
            "min_events": min_events,
            "min_probability": min_probability,
            "normalizer": normalizer,
            "evidence": [
                {str(token): values for token, values in model.items()}
                for model in per_model
            ],
        },
    )
