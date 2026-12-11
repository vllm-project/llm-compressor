# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Unit tests for the format oracle.

In-process rather than by subprocess: these assert arithmetic against the
upstream source they mirror, so they are cheap and should stay cheap. The
behavioural tests in ``test_cli_invocation.py`` run the real command.
"""

import math

import pytest

from llmcompressor_cli._formats import (
    CANONICAL_FORMATS,
    NO_SCALE_EXPECTED,
    UNKNOWN_EXPECTATION,
    expected_scale_shapes,
    is_qparam_name,
    known_formats,
    logical_last_dim,
    packed_last_dim,
    shapes_equivalent,
)

# ------------------------------------------------------------- formats ----


def test_known_formats_is_read_live_and_includes_mixed_precision():
    formats, live = known_formats()
    assert live is True, "compressed_tensors should be importable in CI"
    # The compressor registry has no entry for these, but they are real formats
    # -- mixed-precision is what model_free_ptq writes when a run produces more
    # than one -- so the format enum, not the registry, is the oracle.
    assert "mixed-precision" in formats
    assert "sparse-bitmask" in formats
    assert "sparse-24-bitmask" in formats
    assert "marlin-24" in formats
    assert len(formats) >= 13


def test_known_formats_matches_the_upstream_enum_exactly():
    from compressed_tensors.config import CompressionFormat

    formats, _ = known_formats()
    assert formats == frozenset(m.value for m in CompressionFormat)


def test_the_built_in_format_list_is_the_upstream_enum():
    """``CANONICAL_FORMATS`` is what the format check compares against when
    ``CompressionFormat`` cannot be imported, so a member it lacks would be
    refused as unknown there, and a member it invents would be accepted."""
    from compressed_tensors.config import CompressionFormat

    assert len(set(CANONICAL_FORMATS)) == len(CANONICAL_FORMATS)
    assert set(CANONICAL_FORMATS) == {m.value for m in CompressionFormat}


def test_known_formats_falls_back_to_the_built_in_list(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "compressed_tensors.config", None)
    formats, live = known_formats()
    assert live is False
    assert formats == frozenset(CANONICAL_FORMATS)


# ------------------------------------------------------ packing factors ----


@pytest.mark.parametrize(
    "fmt,stored,num_bits,expected,exact",
    [
        # Two fp4 nibbles per uint8.
        ("nvfp4-pack-quantized", 32, 4, 64, True),
        ("mxfp4-pack-quantized", 32, 4, 64, True),
        # Four fp6 values per three bytes; decompress uses n * 4 // 3.
        ("mxfp6-pack-quantized", 48, 6, 64, True),
        # Naive family stores the payload unpacked.
        ("mxfp8-quantized", 64, 8, 64, True),
        ("float-quantized", 64, 8, 64, True),
        ("int-quantized", 64, 8, 64, True),
        # pack-quantized: ceil(K * num_bits / 32) int32 words. Inverting that
        # is lossy, so `exact` is False and a mismatch must never fail.
        ("pack-quantized", 8, 4, 64, False),
        ("pack-quantized", 16, 8, 64, False),
    ],
)
def test_logical_last_dim(fmt, stored, num_bits, expected, exact):
    assert logical_last_dim(fmt, stored, num_bits) == (expected, exact)


def test_pack_quantized_factor_is_eight_not_two_for_four_bits():
    """pack-quantized packs 8 int4 values per int32 word.

    A nibble factor of 2 is right only for the uint8 packers; applied to W4A16
    it would make K four times too small and report a valid scale grid as a
    geometry mismatch.
    """
    k, _ = logical_last_dim("pack-quantized", 512, 4)
    assert k == 4096
    assert k != 1024  # the nibble factor's answer


def test_pack_quantized_agrees_with_the_upstream_formula():
    for k in (64, 128, 4096, 11008):
        for num_bits in (2, 4, 8):
            packed_cols = math.ceil(k * num_bits / 32)
            recovered, exact = logical_last_dim("pack-quantized", packed_cols, num_bits)
            assert exact is False
            # Upper bound, and never smaller than the truth.
            assert recovered >= k


def test_logical_last_dim_without_num_bits_is_unknown():
    assert logical_last_dim("pack-quantized", 8, None) == (None, False)


@pytest.mark.parametrize("k", [64, 70, 128, 4096])
@pytest.mark.parametrize("num_bits", [4, 8])
def test_packed_last_dim_matches_upstream_pack_to_int32(k, num_bits):
    torch = pytest.importorskip("torch")
    from compressed_tensors.compressors import pack_to_int32

    packed = pack_to_int32(torch.zeros(2, k, dtype=torch.int8), num_bits)
    assert packed_last_dim("pack-quantized", k, num_bits) == packed.shape[-1]


@pytest.mark.parametrize("k", [32, 64, 4096])
def test_packed_last_dim_matches_upstream_fp4_packer(k):
    torch = pytest.importorskip("torch")
    from compressed_tensors.compressors import pack_fp4_to_uint8

    packed = pack_fp4_to_uint8(torch.zeros(2, k))
    for fmt in ("nvfp4-pack-quantized", "mxfp4-pack-quantized"):
        assert packed_last_dim(fmt, k, 4) == packed.shape[-1]


def test_packed_last_dim_inverts_logical_last_dim_where_exact():
    for fmt, k in (
        ("nvfp4-pack-quantized", 64),
        ("mxfp4-pack-quantized", 4096),
        ("mxfp6-pack-quantized", 64),
    ):
        stored = packed_last_dim(fmt, k, None)
        assert logical_last_dim(fmt, stored, None) == (k, True)


def test_packed_last_dim_is_none_for_unpacked_formats():
    for fmt in ("float-quantized", "int-quantized", "mxfp8-quantized"):
        assert packed_last_dim(fmt, 64, 8) is None
    assert packed_last_dim("pack-quantized", 64, None) is None


# -------------------------------------------------------- qparam names ----


@pytest.mark.parametrize(
    "leaf,expected",
    [
        ("weight_scale", True),
        ("weight_scale_inv", True),  # fp8-block spelling
        ("weight_zero_point", True),
        ("weight_global_scale", True),
        ("input_scale", True),
        ("input_global_scale", True),
        ("k_scale", True),
        ("v_scale", True),
        ("q_scale", True),
        ("output_scale", True),
        # NOT qparams:
        ("weight", False),
        ("weight_packed", False),  # payload: 0xFF is ordinary packed data
        ("weight_shape", False),  # an int tensor holding a shape
        ("bias", False),
    ],
)
def test_is_qparam_name(leaf, expected):
    assert is_qparam_name(leaf) is expected


def test_qparam_predicate_is_a_superset_of_upstreams():
    """Mirrors is_quantization_param and adds only weight_scale_inv."""
    from compressed_tensors.utils.safetensors_load import is_quantization_param

    for leaf in ("weight_scale", "k_scale", "weight_zero_point", "input_scale"):
        assert is_quantization_param(leaf) is True
        assert is_qparam_name(leaf) is True
    # The one deliberate addition: upstream's predicate misses this spelling.
    assert is_quantization_param("weight_scale_inv") is False
    assert is_qparam_name("weight_scale_inv") is True
    # And the one deliberate subtraction, which upstream also excludes.
    assert is_quantization_param("weight_shape") is False
    assert is_qparam_name("weight_shape") is False


# ------------------------------------------------------ scale geometry ----


def test_group_scale_shape_matches_initialize_py():
    weights = {"strategy": "group", "group_size": 32}
    assert expected_scale_shapes(weights, (8, 64)) == [(8, 2)]
    # strategy_cdiv rounds up and warns rather than raising, so initialization
    # registers a ceil-sized grid for a K that group_size does not divide.
    assert expected_scale_shapes(weights, (8, 70)) == [(8, 3)]


def test_channel_scale_shape_uses_the_second_to_last_dim():
    assert expected_scale_shapes({"strategy": "channel"}, (8, 64)) == [(8, 1)]
    # Upstream requires at least 2 observed dims and raises otherwise.
    assert expected_scale_shapes({"strategy": "channel"}, (8,)) is UNKNOWN_EXPECTATION


def test_tensor_scale_shape_is_one_element_not_scalar():
    assert expected_scale_shapes({"strategy": "tensor"}, (8, 64)) == [(1,)]


def test_block_scale_shape_indexes_from_the_end():
    weights = {"strategy": "block", "block_structure": [128, 128]}
    assert expected_scale_shapes(weights, (256, 128)) == [(2, 1)]
    # Legacy string spelling, which upstream still accepts.
    legacy = {"strategy": "block", "block_structure": "128x128"}
    assert expected_scale_shapes(legacy, (256, 128)) == [(2, 1)]


def test_attn_head_scale_shape_is_three_dimensional():
    # Upstream's own comment documents the observed shape as
    # (batch_size, num_attention_heads, seq_len, head_dim) and takes [-3],
    # i.e. the head count.
    weights = {"strategy": "attn_head"}
    assert expected_scale_shapes(weights, (1, 32, 64, 128)) == [(32, 1, 1)]
    # Fewer than 3 observed dims is upstream's ValueError, so we cannot form
    # an expectation and must skip rather than pass.
    assert expected_scale_shapes(weights, (8, 64)) is UNKNOWN_EXPECTATION


@pytest.mark.parametrize(
    "weights",
    [
        {"strategy": "block", "block_structure": None},  # block with no structure
        {"strategy": "group", "group_size": None},  # group with no size
        {"strategy": "token"},  # upstream raises for static token
        {"strategy": "a_strategy_added_next_year"},
        {},
    ],
)
def test_unformable_expectations_are_explicit(weights):
    """Must be UNKNOWN, never an empty list.

    An empty list would read as "no problems found", letting a geometry check
    that compared zero modules report that every module matched.
    """
    assert expected_scale_shapes(weights, (8, 64)) is UNKNOWN_EXPECTATION


def test_fully_dynamic_expects_no_scale_at_all():
    """initialize_qparams returns before registering a scale when dynamic."""
    weights = {"strategy": "group", "group_size": 32, "dynamic": True}
    assert expected_scale_shapes(weights, (8, 64)) is NO_SCALE_EXPECTED


@pytest.mark.parametrize(
    "preset,shape,strategy",
    [
        ("FP8", (8, 64), "tensor"),
        ("FP8_DYNAMIC", (8, 64), "channel"),
        ("FP8_BLOCK", (256, 384), "block"),
        ("NVFP4A16", (8, 64), "tensor_group"),
        ("MXFP8", (8, 64), "group"),
        ("MXFP4", (8, 64), "group"),
        ("W4A16", (8, 256), "group"),
        ("W8A16", (8, 256), "group"),
    ],
)
def test_expected_shapes_agree_with_upstream_initialize(preset, shape, strategy):
    """Cross-check every weight strategy a preset uses against the real
    thing: initialize a live module and compare the scale it registers."""
    torch = pytest.importorskip("torch")
    from compressed_tensors.quantization import preset_name_to_scheme
    from compressed_tensors.quantization.lifecycle.initialize import (
        initialize_module_for_quantization,
    )

    scheme = preset_name_to_scheme(preset, ["Linear"])
    assert scheme.weights.strategy == strategy
    module = torch.nn.Linear(shape[1], shape[0], bias=False)
    initialize_module_for_quantization(module, scheme)
    actual = tuple(module.weight_scale.shape)
    weights = scheme.weights.model_dump(mode="json")
    ours = expected_scale_shapes(weights, shape)
    assert ours not in (UNKNOWN_EXPECTATION, NO_SCALE_EXPECTED), preset
    assert any(
        shapes_equivalent(actual, a) for a in ours
    ), f"{preset}: upstream registered {actual}, we expected {ours}"


# --------------------------------------------------------- equivalence ----


@pytest.mark.parametrize(
    "got,want,same",
    [
        ((8, 2), (8, 2), True),
        # A squeezed grid does not load: vLLM's channel and group parameters
        # assert an exact shape.
        ((8, 1), (8,), False),
        ((8, 1, 1), (8, 1), False),
        ((8, 2, 1), (8, 2), False),
        # The one tolerated spelling: a per-tensor value as () or (1,).
        ((1,), (), True),
        ((), (1,), True),
        ((1, 1), (1,), False),
        ((8, 2), (2, 8), False),  # transposed is NOT equivalent
        ((1, 8), (8, 1), False),
        ((8, 4), (8, 2), False),
    ],
)
def test_shapes_equivalent(got, want, same):
    assert shapes_equivalent(got, want) is same


# --------------------------------------------------------- non-finite scan ----


@pytest.mark.parametrize(
    "dtype,width,nonfinite_codes,finite_code",
    [
        ("U8", 1, [b"\xff", b"\xff"], b"\x7f"),
        ("F8_E4M3", 1, [b"\x7f", b"\xff"], b"\x38"),
        ("F8_E5M2", 1, [b"\x7c", b"\xfe"], b"\x3c"),
        ("F16", 2, [b"\x00\x7c", b"\x01\xfc"], b"\x00\x3c"),
        ("BF16", 2, [b"\x80\x7f", b"\xc1\xff"], b"\x80\x3f"),
        ("F32", 4, [b"\x00\x00\x80\x7f", b"\x00\x00\xc0\xff"], b"\x00\x00\x80\x3f"),
        (
            "F64",
            8,
            [b"\x00" * 6 + b"\xf0\x7f", b"\x00" * 6 + b"\xf8\xff"],
            b"\x00" * 6 + b"\xf0\x3f",
        ),
    ],
)
def test_vectorised_and_pure_python_scans_agree(
    dtype, width, nonfinite_codes, finite_code
):
    """Both paths find the same non-finite elements -- Inf and NaN, either
    sign -- and leave every finite one alone."""
    from llmcompressor_cli.validate import (
        _NONFINITE_BITS,
        _nonfinite_python,
        _nonfinite_torch,
    )

    count = 64
    planted = {3: 0, 17: 1, 40: 0, 63: 1}
    elements = [finite_code] * count
    for index, which in planted.items():
        elements[index] = nonfinite_codes[which]
    blob = b"".join(elements)
    assert len(blob) == count * width

    _, mask = _NONFINITE_BITS[dtype]
    expected = (sorted(planted)[:2], len(planted))
    assert _nonfinite_torch(blob, width, mask, 2) == expected
    assert _nonfinite_python(blob, width, mask, 2) == expected


def test_a_healthy_scale_tensor_has_no_hits():
    from llmcompressor_cli.validate import _nonfinite_indices

    assert _nonfinite_indices(b"\x80\x3f" * 1000, "BF16", 4) == ([], 0)
    assert _nonfinite_indices(b"", "BF16", 4) == ([], 0)
    assert _nonfinite_indices(b"\x00" * 8, "U16", 4) == ([], 0)  # undecodable
