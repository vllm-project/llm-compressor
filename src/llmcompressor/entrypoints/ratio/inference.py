# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
from transformers import LogitsProcessor

from .calibration import RatioCalibration


class RatioLogitsProcessor(LogitsProcessor):
    """Subtract calibrated penalties in-place before sampling in Transformers.

    For vLLM use ``calibration.to_logit_bias(tokenizer, strength)`` with native
    ``SamplingParams(logit_bias=...)`` instead. This does not change weights or
    require a model-specific output-head bias to survive checkpoint reloads.
    """

    def __init__(self, calibration: RatioCalibration, tokenizer, strength: float = 1.0):
        self.biases = calibration.to_logit_bias(tokenizer, strength)
        self._cache = {}

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        if scores.ndim != 2 or not scores.is_floating_point():
            raise ValueError("Expected floating [batch, vocabulary] logits")
        if max(self.biases) >= scores.shape[-1]:
            raise ValueError("Penalty token IDs are outside the model vocabulary")
        key = (scores.device, scores.dtype)
        if key not in self._cache:
            self._cache[key] = (
                torch.tensor(list(self.biases), device=scores.device, dtype=torch.long),
                torch.tensor(
                    list(self.biases.values()), device=scores.device, dtype=scores.dtype
                ),
            )
        ids, biases = self._cache[key]
        scores[:, ids] += biases
        return scores
