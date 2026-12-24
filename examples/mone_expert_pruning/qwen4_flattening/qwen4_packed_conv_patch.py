"""Run-script patch: segment-aware causal convolutions for packed Qwen4-MoE inputs.

transformers' torch fallback for `causal_conv1d_fn`, used when the `causal_conv1d`
package is not installed, cannot keep packed samples apart. Qwen4-MoE calls it both
for Gated DeltaNet layers and for the dilated short convolution of its PLE layers.

This replacement is a depthwise causal convolution written as a sum over kernel taps.
Each tap is masked wherever it would read a token from a different packed sample.
Sample ids come from `seq_idx`, or from `cu_seq_lens_q` if `seq_idx` isn't given.
Without packing, the result is the same as the reference implementation.
"""

import torch
import transformers.models.qwen4_moe.modeling_qwen4_moe as qwen4_moe
from transformers.activations import ACT2FN

_original = qwen4_moe.causal_conv1d_fn


def _sample_ids(seq_len: int, kwargs: dict) -> torch.Tensor | None:
    seq_idx = kwargs.get("seq_idx")
    if seq_idx is not None:
        # shape (batch_size, seq_len)
        return seq_idx[:, -seq_len:]

    cu_seq_lens = kwargs.get("cu_seq_lens_q")
    if cu_seq_lens is not None:
        positions = torch.arange(seq_len, device=cu_seq_lens.device)
        return torch.searchsorted(cu_seq_lens[1:], positions, right=True)[None]

    return None


def causal_conv1d_fn(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    activation: str | None = None,
    dilation: int = 1,
    **kwargs,
) -> torch.Tensor:
    """
    :param hidden_states: inputs of shape (batch_size, channels, seq_len)
    :param weight: depthwise weights of shape (channels, kernel_size)
    :return: outputs of shape (batch_size, channels, seq_len)
    """
    seq_len = hidden_states.shape[-1]
    sample_ids = _sample_ids(seq_len, kwargs)
    if sample_ids is None:
        kwargs.pop("seq_idx", None)
        return _original(hidden_states, weight, bias, activation, dilation, **kwargs)

    kernel_size = weight.shape[-1]
    inputs = hidden_states.to(weight.dtype)
    sample_ids = sample_ids.to(hidden_states.device)
    output = torch.zeros_like(inputs, dtype=torch.float32)
    for tap in range(kernel_size):
        shift = (kernel_size - 1 - tap) * dilation
        if shift >= seq_len:
            continue
        if shift == 0:
            shifted = inputs
        else:
            shifted = torch.nn.functional.pad(inputs[..., :-shift], (shift, 0))
            # only read from earlier tokens of the same sample
            same = sample_ids[:, shift:] == sample_ids[:, :-shift]
            same = torch.nn.functional.pad(same, (shift, 0), value=False)
            shifted = shifted * same[:, None, :].to(shifted.dtype)
        output += shifted * weight[None, :, tap, None]

    if bias is not None:
        output += bias[None, :, None]
    output = output.to(weight.dtype)
    if activation is not None:
        output = ACT2FN[activation](output)
    return output.to(hidden_states.dtype)


qwen4_moe.causal_conv1d_fn = causal_conv1d_fn
