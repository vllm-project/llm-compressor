"""
Tests for meta-tensor memory profiling in the sequential pipeline's planner:
blocking triton launches on meta tensors, abandoning profiles of modules which loop
over tokens, caching profiles (including failures)
across token budgets, and estimating linearized experts as a unit.
"""

from unittest.mock import patch

import pytest
import torch
from transformers import LlamaConfig, Qwen3MoeConfig
from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeExperts

import llmcompressor.pipelines.sequential.memory as memory
from llmcompressor.modeling.restructures.moe.linear_experts import LinearExperts2D


@pytest.fixture(autouse=True)
def clear_caches():
    memory._clear_caches()
    yield
    memory._clear_caches()


def _model_with_config(config) -> torch.nn.Module:
    model = torch.nn.Module()
    model.config = config
    return model


def _llama_config() -> LlamaConfig:
    config = LlamaConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=100,
    )
    config._attn_implementation = "sdpa"
    return config


@pytest.mark.unit
def test_blocked_triton_launches_raise_and_restore():
    triton = pytest.importorskip("triton")
    import triton.language as tl
    from triton.runtime.jit import JITFunction

    @triton.jit
    def kernel(x_ptr, BLOCK: tl.constexpr):
        pass

    real = JITFunction.run
    with memory._blocked_triton_launches():
        with pytest.raises(RuntimeError, match="Cannot launch triton kernel `kernel`"):
            kernel[(1,)](torch.empty(4, device="meta"), BLOCK=4)
    assert JITFunction.run is real


@pytest.mark.unit
def test_failed_profiles_are_cached_across_token_counts():
    model = _model_with_config(_llama_config())
    module = torch.nn.Linear(64, 64, device="meta")

    with patch.object(memory, "_run_module_profile", return_value=None) as run:
        for num_tokens in (16, 32, 64):
            assert memory._profile_module_scratch(model, module, num_tokens) is None
    assert run.call_count == 1


@pytest.mark.unit
def test_successful_profiles_are_cached_per_token_count_and_shape():
    model = _model_with_config(_llama_config())
    first = torch.nn.Linear(64, 64, device="meta")
    same_shape = torch.nn.Linear(64, 64, device="meta")

    with patch.object(memory, "_run_module_profile", return_value=128) as run:
        assert memory._profile_module_scratch(model, first, 16) == 128
        assert memory._profile_module_scratch(model, same_shape, 16) == 128
        assert memory._profile_module_scratch(model, first, 32) == 128
    # identical shapes share a profile; each token count is profiled once
    assert run.call_count == 2


@pytest.mark.unit
def test_weight_storages_are_cached_per_planning_pass():
    model = torch.nn.Linear(8, 8, device="meta")
    first = memory._get_weight_storages(model)
    assert model.weight.untyped_storage()._cdata in first
    assert memory._get_weight_storages(model) is first

    memory._clear_caches()
    assert memory._get_weight_storages(model) is not first


def _linear_experts(num_experts: int) -> tuple[LinearExperts2D, Qwen3MoeConfig]:
    config = Qwen3MoeConfig(
        hidden_size=64,
        moe_intermediate_size=32,
        num_experts=num_experts,
        num_experts_per_tok=2,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=100,
    )
    with torch.device("meta"):
        experts = LinearExperts2D.get_linear_experts_cls(Qwen3MoeExperts)(config)
    return experts, config


@pytest.mark.unit
def test_linear_experts_scratch_does_not_scale_with_num_experts():
    num_tokens = 256
    estimates = {}
    for num_experts in (4, 16):
        experts, config = _linear_experts(num_experts)
        model = _model_with_config(config)
        covered = set()
        estimates[num_experts] = memory._estimate_module_scratch(
            model, experts, num_tokens, config, set(), covered
        )
        # the experts and their projections are accounted for by the unit estimate
        assert set(experts.modules()) <= covered

    assert estimates[4] == estimates[16] > 0
    # at least the output accumulator and gathered inputs
    assert estimates[4] >= 2 * num_tokens * 64 * torch.bfloat16.itemsize


@pytest.mark.unit
def test_profiles_which_loop_over_tokens_are_abandoned():
    # ex. the torch fallback of a chunked linear attention kernel
    class TokenLoop(torch.nn.Module):
        def forward(self, hidden_states):
            output = torch.zeros_like(hidden_states)
            for index in range(hidden_states.shape[1]):
                output[:, index] = hidden_states[:, index] * 2
            return output

    model = _model_with_config(_llama_config())
    with patch.object(memory, "_PROFILE_OP_LIMIT", 1_000):
        assert memory._run_module_profile(model, TokenLoop(), 10_000) is None
        # modules within the limit are still profiled
        assert memory._run_module_profile(model, TokenLoop(), 16) is not None
