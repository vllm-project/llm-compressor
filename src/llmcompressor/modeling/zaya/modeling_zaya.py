# SPDX-License-Identifier: Apache-2.0
"""transformers-compatible modeling for the ZAYA1 hybrid MoE decoder.

Ported from the vLLM reference implementation
(``vllm/model_executor/models/zaya.py`` and
``vllm/model_executor/layers/mamba/cca.py`` in
https://github.com/Zyphra/vllm-zaya-diffusion) into a Custom Modeling Package
for ``llmcompressor`` calibration and quantization. See ``README.md`` for the
provenance and the list of adaptations (TP removal, paged-KV / fused-kernel
removal, ``DynamicCache`` integration, ``@use_experts_implementation`` MoE).

The numerics follow the vLLM pure-PyTorch reference paths exactly: an fp32
residual stream, fp32 statistics inside RMSNorm, the two trained BF16 rounding
points in the router EDA mix, and BF16-rounded router probabilities before the
balancing-bias argmax.
"""

from collections.abc import Callable

import torch
import torch.nn.functional as F
from torch import nn
from transformers.activations import ACT2FN
from transformers.cache_utils import Cache, DynamicCache
from transformers.generation import GenerationMixin
from transformers.integrations.moe import use_experts_implementation
from transformers.masking_utils import create_causal_mask
from transformers.modeling_outputs import (
    BaseModelOutputWithPast,
    CausalLMOutputWithPast,
)
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS, PreTrainedModel

from .configuration_zaya import ZayaConfig

__all__ = ["ZayaConfig", "ZayaForCausalLM", "ZayaModel", "ZayaPreTrainedModel"]

# L2 normalisation epsilon of the CCA reference implementation.
_QK_NORM_EPS = 1e-12


class ZayaRMSNorm(nn.Module):
    """RMSNorm with fp32 statistics, matching vLLM's native RMSNorm order.

    The normalised value is rounded to the weight dtype before the weight
    multiply (BF16 result at the output), and fp32 inputs (the residual stream)
    are accepted directly.
    """

    def __init__(self, hidden_size: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        x = hidden_states.float()
        variance = x.pow(2).mean(dim=-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.variance_epsilon)
        return x.to(self.weight.dtype) * self.weight


class ZayaRotaryEmbedding(nn.Module):
    """Partial (neox-style) rotary embedding.

    Only ``partial_rotary_factor * head_dim`` dimensions are rotated; the rest
    pass through unchanged. All ZAYA1 layers share one theta
    (``rope_parameters["hybrid"]``), so a single cache suffices.
    """

    def __init__(self, config: ZayaConfig, device=None):
        super().__init__()
        self.rotary_dim = int(config.head_dim * config.partial_rotary_factor)
        self.base = config.rope_parameters["hybrid"]["rope_theta"]
        inv_freq = self._compute_inv_freq(device)
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _compute_inv_freq(self, device=None) -> torch.Tensor:
        return 1.0 / (
            self.base
            ** (
                torch.arange(0, self.rotary_dim, 2, dtype=torch.float32, device=device)
                / self.rotary_dim
            )
        )

    @torch.no_grad()
    def forward(
        self, x: torch.Tensor, position_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # position_ids: [batch, seq]
        # ``inv_freq`` is a non-persistent buffer, so it is absent from the
        # checkpoint and left as uninitialised (finite but garbage) memory when
        # ``from_pretrained`` materialises the model from meta tensors. Recompute
        # it from the stored theta/dim each call so correctness never depends on
        # the buffer having been initialised.
        inv_freq = self._compute_inv_freq(x.device)
        freqs = position_ids[..., None].float() * inv_freq[None, None, :]
        emb = torch.cat((freqs, freqs), dim=-1)  # [batch, seq, rotary_dim]
        return emb.cos().to(x.dtype), emb.sin().to(x.dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb_partial(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    rotary_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply neox-style RoPE to the first ``rotary_dim`` dims of q and k.

    ``q``/``k`` are ``[batch, heads, seq, head_dim]``; ``cos``/``sin`` are
    ``[batch, seq, rotary_dim]``.
    """
    cos = cos.unsqueeze(1)  # [batch, 1, seq, rotary_dim]
    sin = sin.unsqueeze(1)

    q_rot, q_pass = q[..., :rotary_dim], q[..., rotary_dim:]
    k_rot, k_pass = k[..., :rotary_dim], k[..., rotary_dim:]

    q_rot = q_rot * cos + _rotate_half(q_rot) * sin
    k_rot = k_rot * cos + _rotate_half(k_rot) * sin

    return torch.cat((q_rot, q_pass), dim=-1), torch.cat((k_rot, k_pass), dim=-1)


class ZayaCCA(nn.Module):
    """Compressed Convolutional Attention q/k/v projection (checkpoint name
    ``self_attn.qkv_proj``).

    Replaces a plain q/k/v projection with: a causal depthwise conv followed by
    a causal per-head grouped conv over the concatenated raw q/k projections
    (with a residual path back to the raw projections), an L2 normalisation of
    q and k to ``sqrt(head_dim)`` with a learned per-KV-head key temperature,
    and a value whose second half is the *previous* token's ``v_proj_delayed``
    projection.

    The layer is stateful. The last ``conv_state_len`` raw q/k rows and the
    last delayed-value projection are carried across forward calls through the
    ``past_key_values`` object (separate from the standard attention KV cache),
    mirroring the vLLM Mamba-style state.
    """

    def __init__(self, config: ZayaConfig):
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.num_kv_groups = self.num_heads // self.num_kv_heads

        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.delayed_size = self.kv_size // 2
        self.conv_dim = self.q_size + self.kv_size

        self.depthwise_kernel_size = config.cca_time0
        self.grouped_kernel_size = config.cca_time1
        self.conv_state_len = (self.depthwise_kernel_size - 1) + (
            self.grouped_kernel_size - 1
        )

        bias = config.attention_bias
        self.q_proj = nn.Linear(config.hidden_size, self.q_size, bias=bias)
        self.k_proj = nn.Linear(config.hidden_size, self.kv_size, bias=bias)
        self.v_proj_current = nn.Linear(
            config.hidden_size, self.delayed_size, bias=bias
        )
        self.v_proj_delayed = nn.Linear(
            config.hidden_size, self.delayed_size, bias=bias
        )

        self.conv_qk_depthwise = nn.Conv1d(
            self.conv_dim,
            self.conv_dim,
            kernel_size=self.depthwise_kernel_size,
            groups=self.conv_dim,
        )
        self.conv_qk_grouped = nn.Conv1d(
            self.conv_dim,
            self.conv_dim,
            kernel_size=self.grouped_kernel_size,
            groups=self.num_heads + self.num_kv_heads,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        temp: torch.Tensor,
        rotary_dim: int,
        past_key_values: Cache | None,
        layer_idx: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, seq_len, _ = hidden_states.shape
        dtype = hidden_states.dtype
        state_len = self.conv_state_len

        qk = torch.cat(
            (self.q_proj(hidden_states), self.k_proj(hidden_states)), dim=-1
        )  # [B, T, conv_dim]
        v_current = self.v_proj_current(hidden_states)  # [B, T, delayed_size]
        v_delayed_raw = self.v_proj_delayed(hidden_states)  # [B, T, delayed_size]

        # Recurrent state (conv history + last delayed value), carried on the
        # cache object separately from the standard attention KV cache.
        conv_hist = None
        prev_delayed = None
        if past_key_values is not None:
            conv_store = past_key_values.__dict__.setdefault("zaya_conv_states", {})
            delayed_store = past_key_values.__dict__.setdefault(
                "zaya_delayed_states", {}
            )
            conv_hist = conv_store.get(layer_idx)
            prev_delayed = delayed_store.get(layer_idx)

        if conv_hist is None:
            conv_hist = qk.new_zeros(bsz, state_len, self.conv_dim)
        if prev_delayed is None:
            prev_delayed = v_delayed_raw.new_zeros(bsz, self.delayed_size)

        # Causal conv: prepend the state_len history rows and run both convs
        # with no internal padding, so the output length is exactly seq_len.
        conv_in = torch.cat((conv_hist, qk), dim=1)  # [B, state_len + T, conv_dim]
        conv_out = self.conv_qk_grouped(self.conv_qk_depthwise(conv_in.transpose(1, 2)))
        conv_qk = conv_out.transpose(1, 2)  # [B, T, conv_dim]

        if past_key_values is not None:
            conv_store[layer_idx] = conv_in[:, -state_len:, :].detach()
            delayed_store[layer_idx] = v_delayed_raw[:, -1, :].detach()

        # Residual path and the q/k mean fold of the reference implementation.
        # Query head ``kv * num_kv_groups + g`` pairs with KV head ``kv``.
        q_raw = qk[..., : self.q_size].view(
            bsz, seq_len, self.num_kv_heads, self.num_kv_groups, self.head_dim
        )
        k_raw = qk[..., self.q_size :].view(
            bsz, seq_len, self.num_kv_heads, 1, self.head_dim
        )
        q_residual = 0.5 * (q_raw.float() + k_raw.float())
        k_residual = q_residual.mean(dim=3)
        q = conv_qk[..., : self.q_size].view_as(q_residual).float() + q_residual
        k = conv_qk[..., self.q_size :].view_as(k_residual).float() + k_residual
        q = q.reshape(bsz, seq_len, self.num_heads, self.head_dim)

        # L2 normalise to sqrt(head_dim); keys get the per-KV-head temperature.
        scale = self.head_dim**0.5
        q = q * (scale * torch.rsqrt(q.square().sum(-1, keepdim=True) + _QK_NORM_EPS))
        k = k * (scale * torch.rsqrt(k.square().sum(-1, keepdim=True) + _QK_NORM_EPS))
        k = k * temp.float()[None, None, :, None]
        q = q.to(dtype).transpose(1, 2)  # [B, num_heads, T, head_dim]
        k = k.to(dtype).transpose(1, 2)  # [B, num_kv_heads, T, head_dim]
        q, k = apply_rotary_pos_emb_partial(q, k, cos, sin, rotary_dim)

        # Delayed value: previous token of the same request, or the cached last
        # delayed projection (zero input for a fresh sequence).
        value_delayed = torch.cat(
            (prev_delayed.unsqueeze(1), v_delayed_raw[:, :-1, :]), dim=1
        )
        value = torch.cat((v_current, value_delayed), dim=-1)  # [B, T, kv_size]
        value = value.view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(
            1, 2
        )  # [B, num_kv_heads, T, head_dim]

        return q, k, value


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return hidden_states
    return torch.repeat_interleave(hidden_states, dim=1, repeats=n_rep)


def eager_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    **kwargs,
):
    key = repeat_kv(key, module.num_key_value_groups)
    value = repeat_kv(value, module.num_key_value_groups)

    scores = torch.matmul(query, key.transpose(2, 3)) * scaling
    if attention_mask is not None:
        scores = scores + attention_mask[:, :, :, : key.shape[-2]]

    probs = F.softmax(scores, dim=-1, dtype=torch.float32).to(query.dtype)
    probs = F.dropout(probs, p=dropout, training=module.training)
    out = torch.matmul(probs, value).transpose(1, 2).contiguous()
    return out, probs


class ZayaAttention(nn.Module):
    """Attention over CCA-produced q/k/v (checkpoint name ``self_attn``).

    Exposes ``qkv_proj`` so ``compressed_tensors`` recognises it as a cached
    attention module and attaches ``QuantizedKVCache`` to its ``.update(...)``.
    """

    def __init__(self, config: ZayaConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        # transformers attention interfaces (sdpa/flash) read this name
        self.num_key_value_groups = self.num_kv_groups
        self.rotary_dim = int(config.head_dim * config.partial_rotary_factor)
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = config.attention_dropout

        self.qkv_proj = ZayaCCA(config)
        # Per-KV-head key temperature (``self_attn.qk_norm.temp``).
        self.qk_norm = nn.Module()
        self.qk_norm.temp = nn.Parameter(torch.zeros(self.num_kv_heads))
        self.o_proj = nn.Linear(
            self.num_heads * self.head_dim,
            config.hidden_size,
            bias=config.attention_bias,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None = None,
        past_key_values: Cache | None = None,
        cache_position: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        bsz, seq_len, _ = hidden_states.shape
        cos, sin = position_embeddings

        query, key, value = self.qkv_proj(
            hidden_states,
            cos,
            sin,
            self.qk_norm.temp,
            self.rotary_dim,
            past_key_values,
            self.layer_idx,
        )

        if past_key_values is not None:
            cache_kwargs = {"cache_position": cache_position}
            key, value = past_key_values.update(
                key, value, self.layer_idx, cache_kwargs
            )

        attention_interface: Callable = eager_attention_forward
        if self.config._attn_implementation != "eager":
            attention_interface = ALL_ATTENTION_FUNCTIONS[
                self.config._attn_implementation
            ]

        attn_output, _ = attention_interface(
            self,
            query,
            key,
            value,
            attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            **kwargs,
        )
        attn_output = attn_output.reshape(bsz, seq_len, -1).contiguous()
        return self.o_proj(attn_output)


class ZayaResidualScaling(nn.Module):
    """Learned affine scaling of a block output and of the fp32 residual."""

    def __init__(self, hidden_size: int):
        super().__init__()
        self.hidden_states_scale = nn.Parameter(torch.ones(hidden_size))
        self.hidden_states_bias = nn.Parameter(torch.zeros(hidden_size))
        self.residual_scale = nn.Parameter(torch.ones(hidden_size))
        self.residual_bias = nn.Parameter(torch.zeros(hidden_size))

    def forward(
        self, hidden_states: torch.Tensor, residual: torch.Tensor
    ) -> torch.Tensor:
        hidden_states = (
            hidden_states.float() + self.hidden_states_bias.float()
        ) * self.hidden_states_scale.float()
        residual = (residual.float() + self.residual_bias.float()) * (
            self.residual_scale.float()
        )
        return hidden_states + residual


class ZayaRouterMLP(nn.Module):
    def __init__(self, hidden_size: int, num_classes: int, eps: float):
        super().__init__()
        self.norm = ZayaRMSNorm(hidden_size, eps=eps)
        self.fc1 = nn.Linear(hidden_size, hidden_size, bias=True)
        self.fc2 = nn.Linear(hidden_size, hidden_size, bias=True)
        self.out_proj = nn.Linear(hidden_size, num_classes, bias=False)
        self.act_fn = nn.GELU()

    def forward_normed(self, normed: torch.Tensor) -> torch.Tensor:
        hidden_states = self.act_fn(self.fc1(normed))
        hidden_states = self.act_fn(self.fc2(hidden_states))
        return self.out_proj(hidden_states)


class ZayaRouter(nn.Module):
    """Top-1 router over a per-layer router state (checkpoint name ``mlp.gate``).

    Classifies over ``num_experts + 1`` classes; the last class is a *skip*
    expert that contributes nothing. The skip route is dispatched as expert 0
    with a zero weight so the experts module only ever sees valid expert ids.
    Every layer but the first mixes in the previous layer's router state.
    """

    def __init__(self, config: ZayaConfig, layer_idx: int):
        super().__init__()
        self.num_experts = config.num_experts
        self.top_k = config.num_experts_per_tok
        self.router_hidden_size = config.router_hidden_size

        self.down_proj = nn.Linear(
            config.hidden_size, self.router_hidden_size, bias=True
        )
        self.use_eda = layer_idx != 0
        if self.use_eda:
            self.router_states_scale = nn.Parameter(torch.ones(self.router_hidden_size))
        self.router_mlp = ZayaRouterMLP(
            self.router_hidden_size, self.num_experts + 1, config.rms_norm_eps
        )
        self.register_buffer(
            "balancing_biases",
            torch.zeros(self.num_experts + 1, dtype=torch.float32),
        )
        self.balancing_biases[-1] = -1.0

    def forward(
        self, hidden_states: torch.Tensor, router_states: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        down = self.down_proj(hidden_states)
        if self.use_eda and router_states is not None:
            # Two trained BF16 rounding points: the product, then the sum.
            router_hidden = down + router_states * self.router_states_scale
        else:
            router_hidden = down

        normed = self.router_mlp.norm(router_hidden)
        router_logits = self.router_mlp.forward_normed(normed)

        # Finalize top-1 (BF16-rounded probs, then the fp32 balancing-bias add).
        router_probs = torch.softmax(router_logits, dim=-1)
        biased = router_probs.float() + self.balancing_biases

        # Argmax with the fused kernel's lowest-index tie-break.
        num_classes = router_logits.shape[-1]
        max_val = biased.max(dim=-1, keepdim=True).values
        ids = torch.arange(num_classes, device=biased.device)
        router_indices = torch.where(biased == max_val, ids, num_classes).min(dim=-1)[0]

        weights = torch.gather(
            router_probs.float(), 1, router_indices[:, None]
        ).squeeze(1)
        skip = router_indices == self.num_experts
        dispatch_ids = router_indices.masked_fill(skip, 0)
        dispatch_weights = weights.masked_fill(skip, 0.0)
        return dispatch_weights[:, None], dispatch_ids[:, None], router_hidden


@use_experts_implementation
class ZayaExperts(nn.Module):
    """Fused 3D top-1 experts (checkpoint name ``mlp.experts``).

    ``load_context`` unfuses these into ``LinearExperts2D`` modules for
    per-expert calibration; ``repack_moe`` rebuilds this fused form.
    """

    def __init__(self, config: ZayaConfig):
        super().__init__()
        self.num_experts = config.num_experts
        self.hidden_dim = config.hidden_size
        self.intermediate_dim = config.moe_intermediate_size
        self.gate_up_proj = nn.Parameter(
            torch.empty(self.num_experts, 2 * self.intermediate_dim, self.hidden_dim)
        )
        self.down_proj = nn.Parameter(
            torch.empty(self.num_experts, self.hidden_dim, self.intermediate_dim)
        )
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        final_hidden_states = torch.zeros_like(hidden_states)
        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts)
            expert_mask = expert_mask.permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

        for expert_idx in expert_hit:
            expert_idx = expert_idx[0]
            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
            current_state = hidden_states[token_idx]
            gate_up = F.linear(current_state, self.gate_up_proj[expert_idx])
            gate, up = gate_up.chunk(2, dim=-1)
            current_hidden_states = self.act_fn(gate) * up
            current_hidden_states = F.linear(
                current_hidden_states, self.down_proj[expert_idx]
            )
            current_hidden_states = (
                current_hidden_states * top_k_weights[token_idx, top_k_pos, None]
            )
            final_hidden_states.index_add_(
                0, token_idx, current_hidden_states.to(final_hidden_states.dtype)
            )
        return final_hidden_states


class ZayaSparseMoeBlock(nn.Module):
    def __init__(self, config: ZayaConfig, layer_idx: int):
        super().__init__()
        self.gate = ZayaRouter(config, layer_idx)
        self.experts = ZayaExperts(config)

    def forward(
        self, hidden_states: torch.Tensor, router_states: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len, hidden_dim = hidden_states.shape
        flat = hidden_states.view(-1, hidden_dim)
        dispatch_weights, dispatch_ids, next_router_states = self.gate(
            flat, router_states
        )
        out = self.experts(flat, dispatch_ids, dispatch_weights)
        return out.view(bsz, seq_len, hidden_dim), next_router_states


class ZayaDecoderLayer(nn.Module):
    def __init__(self, config: ZayaConfig, layer_idx: int):
        super().__init__()
        self.input_layernorm = ZayaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = ZayaAttention(config, layer_idx)
        self.post_attention_residual_scale = ZayaResidualScaling(config.hidden_size)
        self.post_attention_layernorm = ZayaRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.mlp = ZayaSparseMoeBlock(config, layer_idx)
        self.post_mlp_residual_scale = ZayaResidualScaling(config.hidden_size)

    def forward(
        self,
        hidden_states: torch.Tensor,
        router_states: torch.Tensor | None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None = None,
        past_key_values: Cache | None = None,
        cache_position: torch.Tensor | None = None,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # The residual stream is kept in fp32 across the whole model.
        residual = hidden_states
        hidden_states = self.input_layernorm(residual)
        hidden_states = self.self_attn(
            hidden_states,
            position_embeddings,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            cache_position=cache_position,
            **kwargs,
        )
        residual = self.post_attention_residual_scale(hidden_states, residual)
        hidden_states = self.post_attention_layernorm(residual)
        hidden_states, router_states = self.mlp(hidden_states, router_states)
        hidden_states = self.post_mlp_residual_scale(hidden_states, residual)
        return hidden_states, router_states


class ZayaPreTrainedModel(PreTrainedModel):
    config_class = ZayaConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["ZayaDecoderLayer"]
    _skip_keys_device_placement = ["past_key_values"]
    _supports_flash_attn = True
    _supports_sdpa = True
    _is_stateful = True

    def _init_weights(self, module):
        # Disk offloading attempts to initialize meta tensors; skip it (the
        # params are loaded from the checkpoint or set deterministically by
        # tests).
        return


class ZayaModel(ZayaPreTrainedModel):
    def __init__(self, config: ZayaConfig):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size

        self.embed_tokens = nn.Embedding(
            config.vocab_size, config.hidden_size, self.padding_idx
        )
        self.input_hidden_states_scale = nn.Parameter(torch.ones(config.hidden_size))
        self.input_hidden_states_bias = nn.Parameter(torch.zeros(config.hidden_size))
        self.layers = nn.ModuleList(
            [
                ZayaDecoderLayer(config, layer_idx)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )
        self.norm = ZayaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = ZayaRotaryEmbedding(config)
        self.gradient_checkpointing = False
        self.post_init()

    def get_input_embeddings(self):
        return self.embed_tokens

    def set_input_embeddings(self, value):
        self.embed_tokens = value

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        use_cache: bool | None = None,
        cache_position: torch.LongTensor | None = None,
        **kwargs,
    ) -> BaseModelOutputWithPast:
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Specify exactly one of input_ids or inputs_embeds")

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        if use_cache and past_key_values is None:
            past_key_values = DynamicCache(config=self.config)

        if cache_position is None:
            past_seen = (
                past_key_values.get_seq_length() if past_key_values is not None else 0
            )
            cache_position = torch.arange(
                past_seen,
                past_seen + inputs_embeds.shape[1],
                device=inputs_embeds.device,
            )
        if position_ids is None:
            position_ids = cache_position.unsqueeze(0)

        causal_mask = create_causal_mask(
            config=self.config,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            cache=past_key_values,
            position_ids=position_ids,
        )

        # The residual stream is kept in fp32 across the whole model.
        hidden_states = (
            inputs_embeds.float() + self.input_hidden_states_bias.float()
        ) * self.input_hidden_states_scale.float()

        position_embeddings = self.rotary_emb(inputs_embeds, position_ids)

        router_states = None
        for decoder_layer in self.layers:
            hidden_states, router_states = decoder_layer(
                hidden_states,
                router_states,
                position_embeddings,
                attention_mask=causal_mask,
                past_key_values=past_key_values,
                cache_position=cache_position,
                **kwargs,
            )

        hidden_states = self.norm(hidden_states)
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values,
        )


class ZayaForCausalLM(ZayaPreTrainedModel, GenerationMixin):
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}

    def __init__(self, config: ZayaConfig):
        super().__init__(config)
        self.model = ZayaModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(
            config.hidden_size, config.vocab_size, bias=config.lm_head_bias
        )
        self.post_init()

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def set_input_embeddings(self, value):
        self.model.embed_tokens = value

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.lm_head = new_embeddings

    def get_decoder(self):
        return self.model

    def set_decoder(self, decoder):
        self.model = decoder

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        cache_position: torch.LongTensor | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        **kwargs,
    ) -> CausalLMOutputWithPast:
        outputs: BaseModelOutputWithPast = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            cache_position=cache_position,
            **kwargs,
        )

        hidden_states = outputs.last_hidden_state
        slice_indices = (
            slice(-logits_to_keep, None)
            if isinstance(logits_to_keep, int)
            else logits_to_keep
        )
        logits = self.lm_head(hidden_states[:, slice_indices, :])

        loss = None
        if labels is not None:
            loss = self.loss_function(logits, labels, self.vocab_size, **kwargs)

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
        )
