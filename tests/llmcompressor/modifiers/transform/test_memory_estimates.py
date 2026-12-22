"""
Unit tests for the sequential memory estimates of the rotation modifiers
(``SpinQuantModifier`` and ``QuIPModifier``) and the shared online-rotation
scratch helper they use.
"""

import pytest
import torch
from compressed_tensors.transform import (
    HadamardTransform,
    TransformArgs,
    TransformScheme,
)

from llmcompressor.modifiers.transform.quip import QuIPModifier
from llmcompressor.modifiers.transform.spinquant import SpinQuantModifier
from llmcompressor.modifiers.transform.utils import estimate_online_rotation_scratch

TOKENS = 10


def _hadamard(size: int) -> torch.nn.Parameter:
    return torch.nn.Parameter(torch.eye(size))


def _attach(module: torch.nn.Module, name: str, location: str, precision=torch.float32):
    """Attach a hadamard transform to ``module`` as ``name``."""
    scheme = TransformScheme(type="hadamard", precision=precision)
    transform = HadamardTransform(
        _hadamard(8),
        None,
        scheme,
        TransformArgs(targets=[], location=location),
        type(module),
    )
    module.register_module(name, transform)
    return transform


def test_estimate_online_rotation_scratch_counts_activation_copies():
    # an online input rotation on a Linear rotates its [tokens, in_features]
    # input: an upcast copy and the rotated result at the transform precision,
    # plus a downcast copy at the value's dtype
    linear = torch.nn.Linear(8, 16)
    _attach(linear, "v_input", "input")

    assert estimate_online_rotation_scratch(linear, TOKENS) == TOKENS * 8 * (
        2 * torch.float32.itemsize + torch.float32.itemsize
    )

    # the downcast copy is sized by the value's dtype, not the transform's
    bf16 = torch.nn.Linear(8, 16, dtype=torch.bfloat16)
    _attach(bf16, "v_input", "input")

    assert estimate_online_rotation_scratch(bf16, TOKENS) == TOKENS * 8 * (
        2 * torch.float32.itemsize + torch.bfloat16.itemsize
    )


def test_estimate_online_rotation_scratch_ignores_fused_transforms():
    # weight-side (fused) transforms run offline, so they allocate nothing at
    # forward time
    linear = torch.nn.Linear(8, 16)
    _attach(linear, "v_weight_input", "weight_input")

    assert estimate_online_rotation_scratch(linear, TOKENS) == 0

    # modules without any attached transform
    assert estimate_online_rotation_scratch(torch.nn.Linear(8, 16), TOKENS) == 0


def test_estimate_online_rotation_scratch_attention_locations():
    # q_attn and k_cache rotations are sized by the projections producing the
    # rotated query and key states, not by the (smaller) transform weight
    attention = torch.nn.Module()
    attention.q_proj = torch.nn.Linear(8, 8)
    attention.k_proj = torch.nn.Linear(8, 4)
    _attach(attention, "r3_q_attn", "q_attn")
    _attach(attention, "r3_k_cache", "k_cache")

    q_bytes = TOKENS * 8 * (2 * torch.float32.itemsize + torch.float32.itemsize)
    k_bytes = TOKENS * 4 * (2 * torch.float32.itemsize + torch.float32.itemsize)
    assert estimate_online_rotation_scratch(attention, TOKENS) == q_bytes + k_bytes

    # attention modules whose projections cannot be found are skipped
    bare = torch.nn.Module()
    _attach(bare, "r3_q_attn", "q_attn")
    assert estimate_online_rotation_scratch(bare, TOKENS) == 0


@pytest.mark.unit
@pytest.mark.parametrize(
    "modifier", [SpinQuantModifier(), QuIPModifier()], ids=["spinquant", "quip"]
)
def test_rotation_modifiers_estimate_sequential_memory(modifier):
    linear = torch.nn.Linear(8, 16)
    _attach(linear, "rotation_input", "input")

    scratch = TOKENS * 8 * (2 * torch.float32.itemsize + torch.float32.itemsize)

    # rotation weights are model parameters, which the weight estimates of the
    # sequential pipeline already account for
    assert modifier.estimate_sequential_memory(linear, TOKENS) == (0, scratch)
    assert modifier.estimate_sequential_memory(torch.nn.Linear(8, 16), TOKENS) == (
        0,
        0,
    )
