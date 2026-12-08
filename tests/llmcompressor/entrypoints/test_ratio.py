# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import math
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from statistics import median

import pytest
import torch
from tokenizers import Tokenizer, models
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from llmcompressor.entrypoints.ratio import (
    RatioCalibration,
    RatioLogitsProcessor,
    RatioTokenScores,
    calibrate_ratio,
    collect_token_scores,
    resolve_candidate_tokens,
)
from llmcompressor.entrypoints.ratio.scoring import tokenizer_fingerprint


def _scores(probabilities, token_ids=None, **kwargs):
    probs = torch.tensor(probabilities, dtype=torch.float64)
    return RatioTokenScores(
        token_ids=token_ids or list(range(1, probs.shape[1] + 1)),
        log_probs=probs.log(),
        tokenizer_sha256="a" * 64,
        prefix_sha256="b" * 64,
        **kwargs,
    )


def _log_odds(p):
    return math.log(p / (1 - p))


def test_tspd_equations_and_cross_quantizer_minimum():
    # Token 3 is not overrepresented in both quantizers and must be rejected.
    reference = _scores([[0.10, 0.15, 0.20]] * 4, model_name="base")
    q1 = _scores(
        [
            [0.20, 0.40, 0.30],
            [0.30, 0.30, 0.30],
            [0.40, 0.25, 0.30],
            [0.05, 0.20, 0.30],
        ],
        model_name="awq",
    )
    q2 = _scores([[0.15, 0.25, 0.10]] * 4, model_name="gptq")
    result = calibrate_ratio(reference, [q1, q2], min_events=3, min_probability=0)
    strengths = []
    for col, p in enumerate([0.10, 0.15]):
        per_quantizer = []
        for scores in (q1, q2):
            corrections = [
                _log_odds(q) - _log_odds(p)
                for q in scores.log_probs[:, col].exp().tolist()
                if q > p
            ]
            per_quantizer.append(median(corrections))
        strengths.append(min(per_quantizer))
    normalizer = median(strengths)
    assert result.penalties == pytest.approx(
        {1: strengths[0] / normalizer, 2: strengths[1] / normalizer}
    )
    assert median(result.penalties.values()) == pytest.approx(1.0)
    assert not result.metadata["single_quantizer"]
    assert result.metadata["quantized_models"] == ["awq", "gptq"]
    assert result.metadata["evidence"][1]["3"]["retained"] is False


def test_log_odds_correction_uses_only_positive_events_and_even_median():
    reference = _scores([[0.1, 0.1]] * 3)
    quantized = _scores([[0.2, 0.3], [0.4, 0.3], [0.05, 0.3]])
    result = calibrate_ratio(reference, [quantized], min_events=2, min_probability=0)
    expected = median(
        [_log_odds(0.2) - _log_odds(0.1), _log_odds(0.4) - _log_odds(0.1)]
    )
    evidence = result.metadata["evidence"][0]["1"]
    assert evidence["median_positive_log_odds"] == pytest.approx(expected)
    assert evidence["positive_events"] == 2
    assert result.metadata["single_quantizer"]


@pytest.mark.parametrize(
    "reference, quantized, kwargs",
    [
        ([[0.2], [0.2]], [[0.4], [0.001]], {}),  # negative mean shift
        ([[0.2], [0.2]], [[0.1], [0.1]], {}),  # no positive events
        ([[1e-12]], [[1e-6]], {"min_probability": 1e-4}),  # too improbable
        ([[0.1]], [[0.2]], {"min_events": 2}),  # insufficient support
    ],
)
def test_no_supported_candidates(reference, quantized, kwargs):
    options = {"min_events": 1, "min_probability": 0}
    options.update(kwargs)
    with pytest.raises(ValueError, match="No candidate tokens"):
        calibrate_ratio(_scores(reference), [_scores(quantized)], **options)


def test_probability_floor_and_extreme_probabilities():
    result = calibrate_ratio(
        _scores([[1e-12, 1.0]]),
        [_scores([[1e-6, 1.0]])],
        min_events=1,
        min_probability=0,
    )
    assert result.penalties == {1: 1.0}


@pytest.mark.parametrize(
    "change, message",
    [
        ({"tokenizer_sha256": "c" * 64}, "tokenizer"),
        ({"prefix_sha256": "c" * 64}, "identical reference prefixes"),
        ({"token_ids": [2, 3]}, "token IDs"),
        ({"log_probs": torch.tensor([[-1.0, -2.0], [-1.0, -2.0]])}, "score shapes"),
    ],
)
def test_misaligned_scores_are_rejected(change, message):
    reference = _scores([[0.1, 0.2]])
    quantized = replace(_scores([[0.2, 0.3]]), **change)
    with pytest.raises(ValueError, match=message):
        calibrate_ratio(reference, [quantized], min_events=1)


@pytest.mark.parametrize(
    "change",
    [
        {"token_ids": [1, 1]},
        {"token_ids": [2, 1]},
        {"token_ids": [-1, 2]},
        {"log_probs": torch.tensor([[float("nan"), -1.0]])},
        {"log_probs": torch.tensor([[0.1, -1.0]])},
        {"log_probs": torch.ones(2)},
        {"tokenizer_sha256": ""},
    ],
)
def test_invalid_scores(change):
    with pytest.raises(ValueError):
        replace(_scores([[0.1, 0.2]]), **change)


def test_score_round_trip(tmp_path):
    scores = _scores([[0.1, 0.2], [0.3, 0.4]], model_name="test-model")
    path = tmp_path / "scores.safetensors"
    scores.save(path)
    reloaded = RatioTokenScores.load(path)
    assert reloaded.token_ids == scores.token_ids
    assert reloaded.prefix_sha256 == scores.prefix_sha256
    assert reloaded.tokenizer_sha256 == scores.tokenizer_sha256
    assert reloaded.model_name == "test-model"
    torch.testing.assert_close(reloaded.log_probs, scores.log_probs.float())


@pytest.fixture
def tokenizer():
    vocab = {
        "[UNK]": 0,
        "one": 1,
        " wait": 2,
        " but": 3,
        "four": 4,
        "five": 5,
        "six": 6,
        "seven": 7,
    }
    return PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.WordLevel(vocab, unk_token="[UNK]")),
        unk_token="[UNK]",
    )


def test_candidate_resolution(tokenizer):
    assert resolve_candidate_tokens(
        tokenizer, [" wait", "_wait", " but", " unknown"]
    ) == [2, 3]
    with pytest.raises(ValueError, match="No candidate tokens"):
        resolve_candidate_tokens(tokenizer, [" unknown"])


def test_artifact_and_generation_adapter(tokenizer, tmp_path):
    calibration = RatioCalibration({2: 0.5, 3: 1.5}, tokenizer_fingerprint(tokenizer))
    path = tmp_path / "ratio.json"
    calibration.save(path)
    reloaded = RatioCalibration.load(path)
    assert reloaded.to_logit_bias(tokenizer, strength=2) == {2: -1, 3: -3}
    # Native vLLM and Transformers receive the same signed, additive correction.
    processor = RatioLogitsProcessor(reloaded, tokenizer, strength=2)
    logits = torch.tensor([[10.0, -4.0, 20.0, -5.0, 1.0, 2.0, 3.0, 4.0]])
    expected = logits.clone()
    expected[:, 2] -= 1
    expected[:, 3] -= 3
    assert torch.equal(processor(torch.ones(1, 1, dtype=torch.long), logits), expected)
    assert torch.equal(
        RatioLogitsProcessor(reloaded, tokenizer, strength=0)(None, logits), expected
    )
    with pytest.raises(ValueError, match="outside the model vocabulary"):
        processor(None, torch.zeros(1, 3))
    tokenizer.add_tokens(["new-token"])
    with pytest.raises(ValueError, match="different tokenizer"):
        reloaded.to_logit_bias(tokenizer)


@pytest.mark.parametrize("strength", [-1.0, float("nan"), float("inf"), True])
def test_invalid_inference_strength(tokenizer, strength):
    calibration = RatioCalibration({2: 1.0}, tokenizer_fingerprint(tokenizer))
    with pytest.raises(ValueError, match="strength"):
        calibration.to_logit_bias(tokenizer, strength)


@pytest.mark.parametrize(
    "penalties", [{}, {-1: 1.0}, {2: -1}, {2: 0}, {2: float("nan")}, {2: True}]
)
def test_invalid_penalties(penalties):
    with pytest.raises(ValueError, match="Penalties"):
        RatioCalibration(penalties, "a" * 64)


@pytest.fixture
def tiny_model():
    torch.manual_seed(13)
    return LlamaForCausalLM(
        LlamaConfig(
            vocab_size=8,
            hidden_size=16,
            intermediate_size=24,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            bos_token_id=1,
            eos_token_id=0,
            pad_token_id=0,
        )
    ).eval()


@pytest.mark.parametrize("chunk_size", [1, 3, 128])
@pytest.mark.parametrize("position_stride", [1, 2])
def test_chunked_scoring_matches_full_prefix(
    tiny_model, tokenizer, chunk_size, position_stride
):
    samples = [
        {"input_ids": [1, 5, 2, 6, 3, 4, 2], "response_start": 2, "response_end": 6},
        {"input_ids": [1, 7, 5, 2], "response_start": 1},
    ]
    expected = []
    with torch.no_grad():
        for sample in samples:
            end = sample.get("response_end", len(sample["input_ids"]))
            logits = tiny_model(torch.tensor([sample["input_ids"][:end]])).logits[0]
            positions = range(sample["response_start"] - 1, end - 1, position_stride)
            expected.append(logits[list(positions)].float().log_softmax(-1)[:, [2, 3]])
    tiny_model.train()
    scores = collect_token_scores(
        tiny_model,
        tokenizer,
        samples,
        [3, 2],
        chunk_size=chunk_size,
        position_stride=position_stride,
    )
    torch.testing.assert_close(
        scores.log_probs, torch.cat(expected), atol=1e-6, rtol=1e-6
    )
    assert tiny_model.training
    assert scores.log_probs.device.type == "cpu"
    assert not scores.log_probs.requires_grad
    # Chunking changes memory use, not the definition of a reference position.
    second = collect_token_scores(
        tiny_model,
        tokenizer,
        samples,
        [2, 3],
        chunk_size=2,
        position_stride=position_stride,
    )
    assert scores.prefix_sha256 == second.prefix_sha256


def test_response_boundaries_bind_artifacts(tiny_model, tokenizer):
    ids = [1, 5, 2, 6, 3, 4]
    a = collect_token_scores(
        tiny_model,
        tokenizer,
        [{"input_ids": ids, "response_start": 1, "response_end": 5}],
        [2],
    )
    b = collect_token_scores(
        tiny_model,
        tokenizer,
        [{"input_ids": ids, "response_start": 2, "response_end": 6}],
        [2],
    )
    assert a.log_probs.shape == b.log_probs.shape
    with pytest.raises(ValueError, match="identical reference prefixes"):
        calibrate_ratio(a, [b], min_events=1)


def test_scorer_restores_training_on_error(tiny_model, tokenizer):
    tiny_model.train()
    with pytest.raises(ValueError, match="response_start"):
        collect_token_scores(
            tiny_model, tokenizer, [{"input_ids": [1, 2], "response_start": 0}], [2]
        )
    assert tiny_model.training


def test_generate_uses_calibrated_penalty(tiny_model, tokenizer):
    ids = torch.tensor([[1, 5]])
    with torch.no_grad():
        original = tiny_model(ids).logits[:, -1]
    top = int(original.argmax(-1))
    calibration = RatioCalibration({top: 100.0}, tokenizer_fingerprint(tokenizer))
    weights = {name: value.clone() for name, value in tiny_model.state_dict().items()}
    output = tiny_model.generate(
        ids,
        attention_mask=torch.ones_like(ids),
        do_sample=False,
        max_new_tokens=1,
        logits_processor=[RatioLogitsProcessor(calibration, tokenizer)],
    )
    expected = original.clone()
    expected[:, top] -= 100
    assert output[0, -1] == expected.argmax(-1)
    assert output[0, -1] != top
    assert all(
        torch.equal(value, weights[name])
        for name, value in tiny_model.state_dict().items()
    )


def test_cli_collect_and_fit(tiny_model, tokenizer, tmp_path):
    root = Path(__file__).resolve().parents[3]
    model_path = tmp_path / "model"
    tiny_model.save_pretrained(model_path)
    tokenizer.save_pretrained(model_path)
    data = tmp_path / "reference.jsonl"
    data.write_text(json.dumps({"input_ids": [1, 5, 2, 3], "response_start": 2}) + "\n")
    tokens = tmp_path / "tokens.json"
    tokens.write_text(json.dumps([" wait", " but"]))
    output = tmp_path / "collected.safetensors"
    command = [sys.executable, str(root / "examples/ratio/calibrate.py")]
    collect_command = command + [
        "collect",
        "--model",
        str(model_path),
        "--tokenizer",
        str(model_path),
        "--data",
        str(data),
        "--tokens",
        str(tokens),
        "--output",
        str(output),
        "--device-map",
        "cpu",
        "--input-device",
        "cpu",
        "--dtype",
        "float32",
        "--chunk-size",
        "1",
    ]
    env = {**os.environ, "HF_HUB_OFFLINE": "1"}
    subprocess.run(collect_command, check=True, env=env, capture_output=True, text=True)
    collected = RatioTokenScores.load(output)
    assert collected.log_probs.shape == (2, 2)
    # Simulated paired probabilities make fitting deterministic, independent of
    # the tiny model's random initialization or a GPU quantization backend.
    reference = replace(collected, log_probs=torch.tensor([[0.1, 0.1]] * 2).log())
    quantized = replace(collected, log_probs=torch.tensor([[0.2, 0.3]] * 2).log())
    ref_path, q_path = tmp_path / "base.safetensors", tmp_path / "quantized.safetensors"
    reference.save(ref_path)
    quantized.save(q_path)
    calibration_path = tmp_path / "ratio.json"
    subprocess.run(
        command
        + [
            "fit",
            "--reference",
            str(ref_path),
            "--quantized",
            str(q_path),
            "--output",
            str(calibration_path),
            "--min-events",
            "1",
        ],
        check=True,
        env=env,
        capture_output=True,
        text=True,
    )
    calibration = RatioCalibration.load(calibration_path)
    assert set(calibration.to_logit_bias(tokenizer)) == {2, 3}
    repeated = subprocess.run(collect_command, env=env, capture_output=True, text=True)
    assert repeated.returncode != 0
    assert "Output already exists" in repeated.stderr
