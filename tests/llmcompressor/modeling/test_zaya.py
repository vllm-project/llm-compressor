# SPDX-License-Identifier: Apache-2.0
"""Contract and vLLM parity tests for Zaya (ZAYA1 hybrid MoE decoder)."""

from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from compressed_tensors.modeling.kvcache import (
    QuantizedKVCache,
    initialize_hooked_kv_cache,
)
from compressed_tensors.quantization import (
    QuantizationArgs,
    QuantizationScheme,
    initialize_module_for_quantization,
    is_cached_attention_module,
)
from transformers import AutoTokenizer
from transformers.cache_utils import DynamicCache

from llmcompressor.modeling.restructures.moe.context import moe_calibration_context
from llmcompressor.modeling.restructures.moe.helpers import FusedExpertsProtocol
from llmcompressor.modeling.restructures.moe.linearize import (
    get_linearized_moes,
    repack_moe,
)
from llmcompressor.modeling.zaya import ZayaConfig, ZayaForCausalLM
from llmcompressor.pipelines.sequential.helpers import trace_subgraphs
from llmcompressor.utils import load_context
from llmcompressor.utils.pytorch.module import get_no_split_params
from tests.testing_utils import requires_gpu

# The tiny config uses a synthetic vocab; a real tokenizer is only needed for
# the vLLM parity test (vocab must then match the tiny config's vocab_size).
TOKENIZER_ID = "Zyphra-staging/Zaya1.5-8B-Diffusion-Final"


def _get_device() -> str:
    if torch.accelerator.is_available():
        return torch.accelerator.current_accelerator().type
    return "cpu"


def _make_tiny_config() -> ZayaConfig:
    """A small config exercising CCA, the EDA router, and the skip expert."""
    return ZayaConfig(
        architectures=["ZayaForCausalLM"],
        vocab_size=1024,
        hidden_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        moe_intermediate_size=64,
        num_experts=4,
        num_experts_per_tok=1,
        router_hidden_size=32,
        max_position_embeddings=256,
        dtype=torch.bfloat16,
    )


def _init_deterministic_model(config: ZayaConfig, std: float = 0.02) -> ZayaForCausalLM:
    torch.manual_seed(0)
    model = ZayaForCausalLM(config)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "norm" in name.lower() and param.ndim == 1:
                param.fill_(1.0)
            elif "bias" in name.lower():
                param.zero_()
            else:
                torch.nn.init.normal_(param, mean=0.0, std=std)
    return model.to(dtype=torch.bfloat16).eval()


def _save_tiny_checkpoint(save_dir: Path) -> ZayaConfig:
    config = _make_tiny_config()
    model = _init_deterministic_model(config)
    model.save_pretrained(save_dir)
    return config


@torch.no_grad()
def test_zaya_roundtrip_and_dynamic_cache(tmp_path: Path):
    """Verify save/load round-trip, DynamicCache parity, and QuantizedKVCache."""
    _save_tiny_checkpoint(tmp_path)
    device = _get_device()

    with load_context(ZayaForCausalLM):
        model = ZayaForCausalLM.from_pretrained(
            tmp_path, dtype=torch.bfloat16, device_map=device
        ).eval()

    # 1. All attention layers must qualify for QuantizedKVCache hooking
    attn_modules = [m for m in model.modules() if is_cached_attention_module(m)]
    assert len(attn_modules) == model.config.num_hidden_layers

    # 2. Uncached prefill must match cached prefill + decode
    input_ids = torch.randint(0, model.config.vocab_size, (1, 12), device=device)
    full_logits = model(input_ids=input_ids, use_cache=False).logits

    cache = DynamicCache(config=model.config)
    prefill_out = model(
        input_ids=input_ids[:, :-1], past_key_values=cache, use_cache=True
    )
    decode_out = model(
        input_ids=input_ids[:, -1:],
        past_key_values=prefill_out.past_key_values,
        use_cache=True,
    )

    assert torch.any(full_logits != 0)
    torch.testing.assert_close(
        decode_out.logits[:, -1, :],
        full_logits[:, -1, :],
        atol=2e-2,
        rtol=2e-2,
    )

    # 3. QuantizedKVCache hooks and k_scale/v_scale attach cleanly
    kv_scheme = QuantizationScheme(
        targets=["re:.*self_attn$"],
        input_activations=QuantizationArgs(
            num_bits=8,
            type="float",
            strategy="tensor",
            dynamic=False,
            symmetric=True,
        ),
    )
    for attn in attn_modules:
        initialize_hooked_kv_cache(model, attn)
        initialize_module_for_quantization(attn, scheme=kv_scheme)
        assert isinstance(attn.kv_cache, QuantizedKVCache)
        assert hasattr(attn, "k_scale")
        assert hasattr(attn, "v_scale")


@torch.no_grad()
def test_zaya_moe_linearization(tmp_path: Path):
    """Verify @use_experts_implementation linearization, calibration, repack."""
    _save_tiny_checkpoint(tmp_path)
    device = _get_device()

    plain_model = ZayaForCausalLM.from_pretrained(
        tmp_path, dtype=torch.bfloat16, device_map=device
    ).eval()
    fused_experts = [
        m for m in plain_model.modules() if isinstance(m, FusedExpertsProtocol)
    ]
    assert len(fused_experts) > 0, "Expected @use_experts_implementation modules"

    input_ids = torch.randint(0, plain_model.config.vocab_size, (1, 16), device=device)
    ref_logits = plain_model(input_ids=input_ids, use_cache=False).logits
    del plain_model

    with load_context(ZayaForCausalLM):
        lin_model = ZayaForCausalLM.from_pretrained(
            tmp_path, dtype=torch.bfloat16, device_map=device
        ).eval()

    assert len(get_linearized_moes(lin_model)) > 0
    lin_logits = lin_model(input_ids=input_ids, use_cache=False).logits
    with moe_calibration_context():
        calib_logits = lin_model(input_ids=input_ids, use_cache=False).logits

    assert F.mse_loss(lin_logits.float(), ref_logits.float()) < 1e-2
    assert F.mse_loss(calib_logits.float(), ref_logits.float()) < 1e-2

    repack_moe(lin_model)
    assert len(get_linearized_moes(lin_model)) == 0


def test_zaya_sequential_tracing(tmp_path: Path):
    """Verify model can be traced into sequential subgraphs on meta/CPU."""
    _save_tiny_checkpoint(tmp_path)
    model = ZayaForCausalLM.from_pretrained(
        tmp_path, dtype=torch.bfloat16, device_map="cpu"
    ).eval()

    sample = {
        "input_ids": torch.randint(0, model.config.vocab_size, (1, 16)),
        "attention_mask": torch.ones((1, 16), dtype=torch.long),
    }
    targets = get_no_split_params(model)
    subgraphs = trace_subgraphs(
        model,
        sample,
        sequential_targets=targets,
        ignore=["lm_head"],
    )
    assert len(subgraphs) == model.config.num_hidden_layers + 1


@requires_gpu(1)
@torch.no_grad()
def test_zaya_vllm_parity(tmp_path: Path):
    """Verify Custom Modeling Package matches vLLM outputs on identical weights.

    Requires an install of vLLM that supports ``ZayaForCausalLM`` (the Zyphra
    fork https://github.com/Zyphra/vllm-zaya-diffusion); skips cleanly on stock
    vLLM. The tiny config is built with the real tokenizer's vocab so prompts
    encode into valid token ids for both runtimes.
    """
    vllm = pytest.importorskip("vllm")
    if "ZayaForCausalLM" not in vllm.ModelRegistry.get_supported_archs():
        pytest.skip("installed vLLM does not support ZayaForCausalLM (needs fork)")

    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_ID)
    config = _make_tiny_config()
    config.vocab_size = len(tokenizer)
    config.eos_token_id = tokenizer.eos_token_id
    config.pad_token_id = tokenizer.pad_token_id or tokenizer.eos_token_id
    # A non-degenerate init (larger std) spreads the logits so an argmax match is
    # a real signal rather than an artifact of a near-uniform distribution.
    model = _init_deterministic_model(config, std=0.3)
    model.save_pretrained(tmp_path)
    tokenizer.save_pretrained(tmp_path)
    prompts = [
        "The capital of France is",
        "Actions speak louder than",
    ]

    # 1. Reference outputs from vLLM
    llm = vllm.LLM(
        model=str(tmp_path),
        dtype="bfloat16",
        enforce_eager=True,
        tensor_parallel_size=1,
        gpu_memory_utilization=0.4,
        max_model_len=128,
    )
    sampling_params = vllm.SamplingParams(
        temperature=0.0,
        max_tokens=8,
        prompt_logprobs=1,
        logprobs=1,
    )
    vllm_outputs = llm.generate(prompts, sampling_params)
    del llm
    torch.accelerator.empty_cache()

    # 2. Outputs from Custom Modeling Package
    device = _get_device()
    with load_context(ZayaForCausalLM):
        tokenizer = AutoTokenizer.from_pretrained(tmp_path)
        hf_model = ZayaForCausalLM.from_pretrained(
            tmp_path, dtype=torch.bfloat16, device_map=device
        ).eval()

    for prompt, vllm_out in zip(prompts, vllm_outputs):
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        prompt_ids = inputs["input_ids"][0].tolist()

        # Teacher-forced prefill logits for the whole prompt: [seq_len, vocab].
        hf_logits = hf_model(**inputs, use_cache=False).logits[0].float()
        hf_logprobs = F.log_softmax(hf_logits, dim=-1)

        # (a) First decode step: the token sampled after the full prefill must
        # match vLLM's, with a close logprob.
        last_logprobs = hf_logprobs[-1]
        first_gen = vllm_out.outputs[0]
        vllm_first_token = first_gen.token_ids[0]
        vllm_first_lp = first_gen.logprobs[0][vllm_first_token].logprob
        assert last_logprobs.argmax().item() == vllm_first_token
        assert abs(last_logprobs[vllm_first_token].item() - vllm_first_lp) < 5e-2

        # (b) Teacher-forced prefill parity across every prompt position. This
        # avoids the autoregressive compounding that makes multi-step greedy
        # decoding of a random-weight model diverge under bf16; each position is
        # compared independently against vLLM's prompt_logprobs. The tolerance
        # respects the bf16 noise floor: logits here are O(20-30) and bf16 has
        # ~2^-8 relative precision, so per-logprob kernel noise is ~0.1 nat. That
        # is still orders of magnitude below the 10+ nat error a genuine modeling
        # bug produces (the pre-fix RoPE bug shifted these by >12 nats).
        vllm_prompt_logprobs = vllm_out.prompt_logprobs
        assert vllm_prompt_logprobs is not None
        for pos in range(1, len(prompt_ids)):
            token = prompt_ids[pos]
            vllm_lp = vllm_prompt_logprobs[pos][token].logprob
            hf_lp = hf_logprobs[pos - 1, token].item()
            assert abs(hf_lp - vllm_lp) < 2e-1
