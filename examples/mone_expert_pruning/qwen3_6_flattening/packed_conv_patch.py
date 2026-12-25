"""Run-script patch: segment-aware causal conv for packed Gated DeltaNet inputs.

transformers' torch fallback for `causal_conv1d_fn` ignores packing, so the conv
leaks (kernel_size - 1) tokens across packed sequence boundaries. Route packed
calls through fla's triton causal conv, which supports `cu_seqlens`.
"""

import torch
import transformers.models.qwen3_5_moe.modeling_qwen3_5_moe as qwen3_5_moe
from fla.modules.convolution import causal_conv1d as fla_causal_conv1d

_original = qwen3_5_moe.causal_conv1d_fn


def causal_conv1d_fn(hidden_states, weight, bias=None, activation=None, **kwargs):
    cu_seqlens = kwargs.get("cu_seq_lens_q")
    if cu_seqlens is None:
        return _original(hidden_states, weight, bias, activation=activation)
    out, _ = fla_causal_conv1d(
        x=hidden_states.transpose(1, 2).contiguous(),
        weight=weight,
        bias=bias,
        activation=activation,
        cu_seqlens=cu_seqlens.to(torch.int32),
    )
    return out.transpose(1, 2)


qwen3_5_moe.causal_conv1d_fn = causal_conv1d_fn
