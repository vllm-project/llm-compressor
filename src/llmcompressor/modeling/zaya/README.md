# ZAYA1 Custom Modeling Package

transformers-compatible modeling for the **ZAYA1** hybrid MoE decoder, used by
`llmcompressor` for calibration and quantization (`oneshot`, `load_context`,
KV-cache quantization, MoE linearization).

- **Checkpoint:** `Zyphra-staging/Zaya1.5-8B-Diffusion-Final`
  (`model_type = "zaya"`, `architectures = ["ZayaForCausalLM"]`).
- **Source architecture:** Zyphra vLLM fork
  [`vllm-zaya-diffusion`](https://github.com/Zyphra/vllm-zaya-diffusion),
  `vllm/model_executor/models/zaya.py` (commit `027eaaa`) and its helpers
  `vllm/model_executor/layers/mamba/cca.py`,
  `vllm/model_executor/models/zaya_eda_rms_norm.py`, and
  `zaya_router_finalize.py`.

## Architecture

40 hybrid layers, `hidden_size=2048`, 8 query / 2 KV heads, `head_dim=128`,
16 top-1 experts (`moe_intermediate_size=2048`), router/EDA width 256,
vocab 262272, partial RoPE (64 of 128 head dims, `theta=5e6`), no sliding
window.

Each layer is: `input_layernorm` → **CCA attention** →
`post_attention_residual_scale` → `post_attention_layernorm` → **top-1 MoE**
→ `post_mlp_residual_scale`. The residual stream is kept in **fp32** across the
whole model; norms take the fp32 residual and emit BF16.

- **CCA (`self_attn.qkv_proj`)** — Compressed Convolutional Attention replaces
  the plain q/k/v projection: a causal depthwise conv then a causal per-head
  grouped conv over concatenated raw q/k (`cca_time0 = cca_time1 = 2`), a
  residual q/k mean fold, L2 normalisation of q/k to `sqrt(head_dim)` with a
  learned per-KV-head key temperature (`self_attn.qk_norm.temp`), and a value
  whose second half is the *previous* token's `v_proj_delayed` projection. It is
  stateful: the last 2 raw q/k rows and the last delayed-value projection are
  carried across forward calls.
- **Router (`mlp.gate`)** — a small MLP over a per-layer router state that is
  mixed into the next layer (EDA, layers ≥ 1). It classifies over
  `num_experts + 1` classes; the last is a *skip* expert that contributes
  nothing. Numerics follow the vLLM reference: BF16-rounded probabilities
  before the fp32 balancing-bias argmax (lowest-index tie-break).

## Adaptations from the vLLM source

- Unwrapped all parallel/custom linear layers (`MergedColumnParallelLinear`,
  `ReplicatedLinear`, `VocabParallelEmbedding`, `ParallelLMHead`) to
  `torch.nn.Linear` / `nn.Embedding`, matching the on-disk checkpoint tensor
  names (`qkv_proj.{q_proj,k_proj,v_proj_current,v_proj_delayed}`, not vLLM's
  packed `qkv_current_proj`).
- Replaced the vLLM paged-KV `Attention` + fused CCA/router Triton kernels with
  standard PyTorch attention + the pure-PyTorch reference math. The stateful CCA
  conv/recurrent state is carried on the `past_key_values` object (separate from
  the standard attention KV cache that `DynamicCache` / `QuantizedKVCache`
  manages).
- Replaced vLLM `FusedMoE` with `ZayaExperts` (3D `gate_up_proj` / `down_proj`
  decorated with `@use_experts_implementation`) plus `ZayaRouter`. The skip
  expert is dispatched as expert 0 with weight 0 so the experts module only sees
  valid expert ids and linearizes cleanly.
- Dropped serving-only code (TP all-reduce, `IntermediateTensors`,
  `SupportsPP`/`HasInnerState`/`IsHybrid`, paged-KV metadata) and the TiDAR
  speculative-diffusion draft heads (`diffusion_output_layer`,
  `diffusion_markov_head`), which are unused for causal-LM calibration. Logits
  come from the tied embedding (`tie_word_embeddings=True`).

## Usage

```python
from llmcompressor.modeling.zaya import ZayaForCausalLM
from llmcompressor.utils import load_context

with load_context(ZayaForCausalLM):
    model = ZayaForCausalLM.from_pretrained(MODEL_ID, dtype="bfloat16")
```

Loading is explicit; this package does not register itself with `AutoConfig` /
`AutoModelForCausalLM` on import.
