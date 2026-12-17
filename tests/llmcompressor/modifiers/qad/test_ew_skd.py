# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from llmcompressor.modifiers.qad.ew_skd import (
    EWScaleKDConfig,
    TopKTeacherCache,
    calibrate_entropy_threshold,
    collect_trainable_parameters,
    compute_teacher_entropy,
    entropy_weighted_scale_kd,
    entropy_weights,
    kl_topk_loss,
)


class _ToyQuantLinear(nn.Module):
    """Minimal frozen-code quantized linear layer with trainable float weight_scale."""

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.register_buffer(
            "weight_int",
            torch.randint(-7, 8, (out_features, in_features), dtype=torch.int8),
        )
        self.weight_scale = nn.Parameter(
            torch.full((out_features, 1), 0.1, dtype=torch.float32)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight_int.float() * self.weight_scale
        return F.linear(x, w)


class _ToyBaseModel(nn.Module):
    def __init__(self, vocab_size: int, hidden_size: int) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.proj = _ToyQuantLinear(hidden_size, hidden_size)
        self.norm = nn.LayerNorm(hidden_size)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.norm(self.proj(self.embed(input_ids)))


class _ToyCausalLM(nn.Module):
    def __init__(self, vocab_size: int = 32, hidden_size: int = 16) -> None:
        super().__init__()
        self.base_model = _ToyBaseModel(vocab_size, hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def get_input_embeddings(self) -> nn.Module:
        return self.base_model.embed

    def get_output_embeddings(self) -> nn.Module:
        return self.lm_head


@pytest.mark.unit
def test_kl_topk_matches_full_kl_when_k_equals_vocab():
    torch.manual_seed(0)
    t_logits = torch.randn(12, 24)
    s_logits = torch.randn(12, 24, requires_grad=True)

    cache = TopKTeacherCache.from_logits(t_logits, top_k=24)
    assert torch.isneginf(cache.log_rest).all()

    s_logp = torch.log_softmax(s_logits, dim=-1)
    kl_cached = kl_topk_loss(
        cache.top_logprobs, cache.top_indices, cache.log_rest, s_logp
    )

    t_prob = torch.softmax(t_logits, dim=-1)
    t_logp = torch.log_softmax(t_logits, dim=-1)
    kl_exact = (t_prob * (t_logp - s_logp)).sum(dim=-1)

    torch.testing.assert_close(kl_cached, kl_exact, atol=1e-5, rtol=1e-5)

    # Identical distributions yield zero KL
    kl_zero = kl_topk_loss(
        cache.top_logprobs, cache.top_indices, cache.log_rest, t_logp
    )
    torch.testing.assert_close(kl_zero, torch.zeros_like(kl_zero), atol=1e-5, rtol=1e-5)


@pytest.mark.unit
def test_kl_topk_tail_bucket_non_negative_and_lower_bound():
    torch.manual_seed(1)
    t_logits = torch.randn(16, 40)
    s_logits = torch.randn(16, 40)

    cache = TopKTeacherCache.from_logits(t_logits, top_k=8)
    assert (~torch.isneginf(cache.log_rest)).all()

    s_logp = torch.log_softmax(s_logits, dim=-1)
    t_logp = torch.log_softmax(t_logits, dim=-1)
    t_prob = t_logp.exp()

    kl_approx = kl_topk_loss(
        cache.top_logprobs, cache.top_indices, cache.log_rest, s_logp
    )
    kl_exact = (t_prob * (t_logp - s_logp)).sum(dim=-1)

    assert (kl_approx >= -1e-6).all()
    # By log-sum inequality, collapsed tail-bucket KL is a lower bound on full KL
    assert (kl_approx <= kl_exact + 1e-5).all()


@pytest.mark.unit
def test_entropy_weights_normalization_ratio_and_scope():
    # 20% strictly above threshold 1.0, 80% below
    ent = torch.tensor([0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.5, 2.0])

    # Default alpha=0 returns all ones
    w0 = entropy_weights(ent, entropy_weight=0.0, entropy_threshold=1.0)
    torch.testing.assert_close(w0, torch.ones_like(ent))

    # alpha=2.0 -> 3:1 ratio and mean == 1.0
    w2 = entropy_weights(
        ent, entropy_weight=2.0, entropy_threshold=1.0, high_entropy_fraction=0.2
    )
    assert torch.isclose(w2.mean(), torch.tensor(1.0), atol=1e-6)
    assert torch.isclose(w2[-1] / w2[0], torch.tensor(3.0), atol=1e-6)

    # Scope mask restricts boosting strictly to masked positions (e.g. <think>)
    mask = torch.zeros(10, dtype=torch.bool)
    mask[8] = True  # only index 8 is inside <think>; index 9 is outside
    ws = entropy_weights(
        ent,
        entropy_weight=2.0,
        entropy_threshold=1.0,
        high_entropy_fraction=0.2,
        scope_mask=mask,
    )
    assert torch.isclose(ws[8] / ws[0], torch.tensor(3.0), atol=1e-6)
    assert torch.isclose(ws[9], ws[0], atol=1e-6)


@pytest.mark.unit
def test_calibrate_entropy_threshold_and_teacher_entropy():
    # Uniform over 8 classes -> entropy == ln(8)
    logits = torch.zeros(4, 8)
    cache = TopKTeacherCache.from_logits(logits, top_k=8)
    ent = compute_teacher_entropy(cache.top_logprobs, cache.log_rest)
    expected = torch.full((4,), float(torch.log(torch.tensor(8.0))))
    torch.testing.assert_close(ent, expected, atol=1e-5, rtol=1e-5)

    vals = torch.linspace(0.0, 10.0, steps=101)
    tau = calibrate_entropy_threshold(vals, quantile=0.8)
    assert abs(tau - 8.0) < 1e-4


@pytest.mark.unit
def test_teacher_cache_roundtrip(tmp_path):
    torch.manual_seed(2)
    cache = TopKTeacherCache.from_logits(torch.randn(10, 20), top_k=6)

    pt_path = tmp_path / "cache.pt"
    cache.save(pt_path)
    loaded = TopKTeacherCache.load(pt_path)
    torch.testing.assert_close(loaded.top_logprobs, cache.top_logprobs)
    torch.testing.assert_close(loaded.top_indices, cache.top_indices)
    torch.testing.assert_close(loaded.log_rest, cache.log_rest)


@pytest.mark.unit
@pytest.mark.parametrize("entropy_weight", [0.0, 2.0])
def test_entropy_weighted_scale_kd_updates_scales_only_and_reduces_kl(entropy_weight):
    torch.manual_seed(42)
    student = _ToyCausalLM(vocab_size=32, hidden_size=16)

    # Snapshot frozen parameters
    init_codes = student.base_model.proj.weight_int.clone()
    init_embed = student.base_model.embed.weight.clone()
    init_head = student.lm_head.weight.clone()
    init_scale = student.base_model.proj.weight_scale.detach().clone()

    # Synthetic teacher cache: 2 sequences predicting 6 tokens each (12 total)
    seq1 = [1, 2, 3, 4, 5, 6, 7, 8]
    seq2 = [3, 1, 4, 1, 5, 9, 2, 6]
    sequences = [(seq1, 2, 0), (seq2, 2, 6)]
    teacher_logits = torch.randn(12, 32)
    cache = TopKTeacherCache.from_logits(teacher_logits, top_k=12)

    scope_masks = [
        torch.tensor([True, True, True, False, False, False]),
        torch.tensor([True, True, False, False, False, False]),
    ]

    cfg = EWScaleKDConfig(
        num_steps=15,
        lr=5e-2,
        chunk_size=4,
        entropy_weight=entropy_weight,
        trainable=("scales",),
    )
    metrics = entropy_weighted_scale_kd(
        student, sequences, cache, config=cfg, scope_masks=scope_masks
    )

    assert (
        metrics["num_trainable_params"] == student.base_model.proj.weight_scale.numel()
    )
    assert metrics["final_kl"] < metrics["initial_kl"]

    # Frozen weights must remain untouched
    assert torch.equal(student.base_model.proj.weight_int, init_codes)
    assert torch.equal(student.base_model.embed.weight, init_embed)
    assert torch.equal(student.lm_head.weight, init_head)
    assert not student.lm_head.weight.requires_grad

    # Scale parameter must have moved
    assert not torch.equal(student.base_model.proj.weight_scale.detach(), init_scale)


@pytest.mark.unit
def test_collect_trainable_parameters_groups():
    model = _ToyCausalLM(vocab_size=16, hidden_size=8)
    scale_only = collect_trainable_parameters(model, trainable=("scales",))
    assert len(scale_only) == 1

    scale_and_norm = collect_trainable_parameters(model, trainable=("scales", "norms"))
    assert len(scale_and_norm) == 3  # weight_scale + norm.weight + norm.bias

    with pytest.raises(ValueError, match="Unsupported trainable groups"):
        collect_trainable_parameters(model, trainable=("unknown",))
