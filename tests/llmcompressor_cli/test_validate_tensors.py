# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""What each quantized module, and each attention module, must carry.

Covers the required-tensor check, the payload dtype check, the qparam shapes
checked beside the weight-scale geometry, stacked MoE experts and the
kv-cache scales. Most tests call :func:`llmcompressor_cli.validate.validate`
in-process, which keeps them cheap; the few that assert the exit status and
the rendering run the real command.

The rules are cross-checked against compressed-tensors itself wherever it can
produce the artifact: a module initialised and compressed by upstream's own
compressor, and an expert stack written by upstream's own
``MoEExpertPacker``, must pass every check here.
"""

import json
import struct
from pathlib import Path

import pytest

from llmcompressor_cli._config import _resolve_locally, resolve_args
from llmcompressor_cli._formats import (
    UNKNOWN_EXPECTATION,
    expected_scale_shapes,
    payload_dtype_rule,
    qparam_leaves,
    shapes_equivalent,
    stored_shapes,
)
from llmcompressor_cli.validate import validate

from .conftest import (
    LAYOUTS,
    VALID_LAYOUTS,
    Layout,
    build_config,
    dense_module,
    quantized_module,
    write_safetensors,
)
from .test_cli_invocation import EXIT_INVALID_ARTIFACT, EXIT_OK, run

P = "model.layers.0.mlp.down_proj"
_BF16_ONE = b"\x80\x3f"
_F32_ONE = struct.pack("<f", 1.0)

# A float-quantized per-tensor layout, the one FP8 and W8A16-per-tensor write.
FP8_TENSOR = Layout(
    name="fp8_tensor",
    fmt="float-quantized",
    payload_leaf="weight",
    payload_dtype="F8_E4M3",
    stored_cols=lambda k: k,
    scale_leaf="weight_scale",
    scale_dtype="BF16",
    scale_shape=lambda n, k: (1,),
    weights={
        "num_bits": 8,
        "type": "float",
        "symmetric": True,
        "strategy": "tensor",
        "group_size": None,
        "dynamic": False,
    },
)

STATIC_KV = {
    "num_bits": 8,
    "type": "float",
    "symmetric": True,
    "strategy": "tensor",
    "dynamic": False,
}


def write_checkpoint(root, tensors, config):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    write_safetensors(root / "model.safetensors", tensors)
    (root / "config.json").write_text(json.dumps(config))
    return root


def config_with(layout, **group_fields):
    """``build_config`` for ``layout`` with extra fields on its one group."""
    config = build_config(layout=layout, ignore=[])
    config["quantization_config"]["config_groups"]["group_0"].update(group_fields)
    return config


def check(result, fragment):
    found = [c for c in result.checks if fragment in c.name]
    assert len(found) == 1, (fragment, [c.name for c in result.checks])
    return found[0]


def scalar(dtype="F32", shape=(1,)):
    count = 1
    for dim in shape:
        count *= dim
    unit = {"F32": _F32_ONE, "BF16": _BF16_ONE}[dtype]
    return (dtype, tuple(shape), unit * count)


# =====================================================================
# Activation qparams are what initialize_qparams registers
# =====================================================================

_ACTIVATION_ARGS = [
    # The NVFP4 preset's input: tensor_group, dynamic "local".
    {
        "num_bits": 4,
        "type": "float",
        "symmetric": True,
        "strategy": "tensor_group",
        "group_size": 16,
        "dynamic": "local",
    },
    # Static per-tensor fp8 with `dynamic` omitted: the default is False.
    {"num_bits": 8, "type": "float", "symmetric": True, "strategy": "tensor"},
    {"num_bits": 8, "type": "int", "symmetric": False, "strategy": "tensor"},
    {"num_bits": 8, "type": "float", "strategy": "token", "dynamic": True},
    {
        "num_bits": 4,
        "type": "float",
        "strategy": "group",
        "group_size": 32,
        "dynamic": False,
    },
    {
        "num_bits": 4,
        "type": "float",
        "strategy": "tensor_group",
        "group_size": 16,
        "dynamic": False,
    },
    {"num_bits": 8, "type": "float", "strategy": "group", "group_size": 32},
    {},
]


@pytest.mark.parametrize("args", _ACTIVATION_ARGS)
def test_activation_qparams_match_upstream_initialization(args):
    """``qparam_leaves`` names exactly what ``initialize_module_for_quantization``
    registers for the input. ``force_zero_point=False`` is the state a
    compressed checkpoint ends in: compression drops a symmetric zero point."""
    torch = pytest.importorskip("torch")
    from compressed_tensors.quantization import QuantizationScheme
    from compressed_tensors.quantization.lifecycle.initialize import (
        initialize_module_for_quantization,
    )

    scheme = QuantizationScheme(targets=["Linear"], input_activations=args)
    module = torch.nn.Linear(64, 8, bias=False)
    initialize_module_for_quantization(module, scheme, force_zero_point=False)
    registered = {n for n, _ in module.named_parameters() if n.startswith("input_")}
    assert set(qparam_leaves("input", resolve_args(args))) == registered, args


@pytest.mark.parametrize(
    "args",
    [STATIC_KV, dict(STATIC_KV, symmetric=False), dict(STATIC_KV, dynamic=True)],
)
def test_kv_qparams_match_upstream_initialization(args):
    """The kv-cache path initialises with ``force_zero_point=False`` under the
    bases ``k`` and ``v``."""
    torch = pytest.importorskip("torch")
    from compressed_tensors.quantization import QuantizationArgs
    from compressed_tensors.quantization.lifecycle.initialize import (
        initialize_qparams,
    )

    module = torch.nn.Module()
    for base in ("k", "v"):
        initialize_qparams(
            module,
            base,
            QuantizationArgs.model_validate(args),
            observed_shape=(8, None, 64),
            observed_dtype=torch.bfloat16,
            force_zero_point=False,
        )
        registered = {
            n for n, _ in module.named_parameters() if n.startswith(f"{base}_")
        }
        assert set(qparam_leaves(base, resolve_args(args))) == registered


@pytest.mark.parametrize(
    "args",
    [
        *_ACTIVATION_ARGS,
        {"num_bits": 8, "group_size": 128},
        {"num_bits": 8, "group_size": -1},
        {"strategy": "TENSOR", "type": "FLOAT", "dynamic": "LOCAL"},
        {"strategy": "token"},  # static token: refused
        {"strategy": "group"},  # group without a size: refused
        {"strategy": "tensor", "dynamic": "local"},  # local needs tensor_group
        {"strategy": "a_strategy_added_next_year"},
        {"dynamic": "sometimes"},
        {"strategy": "block"},  # block without a block_structure: refused
        {"block_structure": [128, 128]},  # a structure without block: refused
        {"strategy": "block", "block_structure": [128]},
        {"strategy": "block", "block_structure": "128x128"},
        {"strategy": "channel", "group_size": 128},  # a size needs group
        {"strategy": "channel", "group_size": -2},
        {"strategy": "channel", "dynamic": True},  # not a dynamic strategy
        {"type": "float", "num_bits": 16},  # no zero-point dtype for it
    ],
)
def test_the_local_resolution_agrees_with_quantization_args(args):
    """Without compressed_tensors the defaults and refusals are the same, on
    every field a qparam derivation reads."""
    pytest.importorskip("compressed_tensors")
    upstream = resolve_args(args)
    local = _resolve_locally(args)
    if upstream is None:
        assert local is None, args
        return
    assert local is not None, args
    for key in ("num_bits", "type", "symmetric", "group_size", "strategy", "dynamic"):
        assert local[key] == upstream[key], (args, key)


# =====================================================================
# Every format, compressed by upstream's own compressor, passes
# =====================================================================

_COMPRESSED = [
    ("FP8", "float-quantized"),
    ("FP8_DYNAMIC", "float-quantized"),
    ("FP8_BLOCK", "float-quantized"),
    ("W8A8", "int-quantized"),
    ("W8A8", "naive-quantized"),
    ("W4A16", "pack-quantized"),
    ("W4A16_ASYM", "pack-quantized"),
    ("W8A16", "pack-quantized"),
    ("NVFP4A16", "nvfp4-pack-quantized"),
    ("NVFP4", "nvfp4-pack-quantized"),
    ("MXFP4A16", "mxfp4-pack-quantized"),
    ("MXFP6A16", "mxfp6-pack-quantized"),
    ("MXFP8A16", "mxfp8-quantized"),
    ("FP8", "dense"),
]


def _compressed_by_upstream(root, preset, fmt, rows=256, cols=256):
    """One Linear initialised, given healthy qparams, and compressed exactly as
    compressed-tensors does, written as a checkpoint."""
    torch = pytest.importorskip("torch")
    from compressed_tensors.compressors import BaseCompressor
    from compressed_tensors.quantization import preset_name_to_scheme
    from compressed_tensors.quantization.lifecycle.initialize import (
        initialize_module_for_quantization,
    )
    from safetensors.torch import save_file

    try:
        scheme = preset_name_to_scheme(preset, ["Linear"])
    except Exception:
        pytest.skip(f"compressed-tensors here has no {preset} preset")
    torch.manual_seed(0)
    module = torch.nn.Linear(cols, rows, bias=False).to(torch.bfloat16)
    initialize_module_for_quantization(module, scheme)
    with torch.no_grad():
        for name, param in module.named_parameters():
            if name.endswith("zero_point"):
                param.zero_()
            elif name.endswith("_scale"):
                param.fill_(0.01 if name == "weight_scale" else 1.0)
    state = {n: p.detach() for n, p in module.named_parameters()}
    compressed = BaseCompressor.get_value_from_registry(fmt).compress(state, scheme)
    root = Path(root)
    root.mkdir(parents=True)
    save_file(
        {f"{P}.{k}": v.contiguous() for k, v in compressed.items()},
        str(root / "model.safetensors"),
    )
    group = scheme.model_dump(mode="json")
    group.pop("format", None)
    config = {
        "architectures": ["LlamaForCausalLM"],
        "quantization_config": {
            "quant_method": "compressed-tensors",
            "format": fmt,
            "quantization_status": "compressed",
            "config_groups": {"group_0": group},
            "ignore": [],
        },
    }
    (root / "config.json").write_text(json.dumps(config))
    return root, compressed


@pytest.mark.parametrize("preset,fmt", _COMPRESSED)
def test_a_module_compressed_by_upstream_passes(preset, fmt, tmp_path):
    root, _ = _compressed_by_upstream(tmp_path / preset, preset, fmt)
    result = validate(root, dequantize=False)
    assert result.ok, (preset, fmt, result.problems)
    for fragment in (
        "tensors their format requires",
        "store their payload in the dtype",
        "geometry",
    ):
        assert check(result, fragment).status == "ok", (preset, fragment)


@pytest.mark.parametrize("preset,fmt", _COMPRESSED)
def test_the_payload_dtype_rule_is_what_each_compressor_writes(preset, fmt, tmp_path):
    torch = pytest.importorskip("torch")
    from compressed_tensors.quantization import preset_name_to_scheme

    _, compressed = _compressed_by_upstream(tmp_path / preset, preset, fmt)
    tags = {
        torch.float8_e4m3fn: "F8_E4M3",
        torch.int8: "I8",
        torch.int32: "I32",
        torch.uint8: "U8",
        torch.bfloat16: "BF16",
    }
    weights = preset_name_to_scheme(preset, ["Linear"]).weights
    leaf, accepted, _, _ = payload_dtype_rule(fmt, weights.model_dump(mode="json"))
    assert tags[compressed[leaf].dtype] in accepted, (preset, fmt)


# =====================================================================
# [15] [21] the activation side of the required tensors
# =====================================================================

NVFP4_INPUT = {
    "num_bits": 4,
    "type": "float",
    "symmetric": True,
    "strategy": "tensor_group",
    "group_size": 16,
    "dynamic": "local",
}


def test_nvfp4_w4a4_without_input_global_scale_fails(tmp_path):
    """``initialize_qparams`` registers ``input_global_scale`` for tensor_group
    before its ``dynamic == "local"`` return, so the standard NVFP4 preset's
    checkpoint must carry it."""
    root = write_checkpoint(
        tmp_path / "w4a4",
        quantized_module(P, layout="nvfp4"),
        config_with("nvfp4", input_activations=NVFP4_INPUT),
    )
    proc = run("validate", str(root))
    assert proc.returncode == EXIT_INVALID_ARTIFACT, proc.stdout
    assert "missing ['input_global_scale']" in proc.stdout


def test_nvfp4_w4a4_with_input_global_scale_passes(tmp_path):
    tensors = quantized_module(P, layout="nvfp4")
    tensors[f"{P}.input_global_scale"] = scalar()
    root = write_checkpoint(
        tmp_path / "w4a4",
        tensors,
        config_with("nvfp4", input_activations=NVFP4_INPUT),
    )
    result = validate(root)
    assert result.ok, result.problems


def test_a_static_group_input_needs_input_scale_not_a_global_scale(tmp_path):
    """``MXFP4PackedCompressor.compression_param_names`` lists
    ``input_global_scale`` for any non-dynamic input, but a static group
    strategy registers ``input_scale`` and no global scale."""
    static_group = {
        "num_bits": 4,
        "type": "float",
        "symmetric": True,
        "strategy": "group",
        "group_size": 32,
        "dynamic": False,
    }
    tensors = quantized_module(P, layout="mxfp4")
    tensors[f"{P}.input_scale"] = scalar("BF16", (2,))
    root = write_checkpoint(
        tmp_path / "mx",
        tensors,
        config_with("mxfp4", input_activations=static_group),
    )
    result = validate(root, dequantize=False)
    assert check(result, "tensors their format requires").status == "ok"
    tensors.pop(f"{P}.input_scale")
    root = write_checkpoint(
        tmp_path / "mx-missing",
        tensors,
        config_with("mxfp4", input_activations=static_group),
    )
    assert "missing ['input_scale']" in "\n".join(
        validate(root, dequantize=False).problems
    )


def test_an_input_scheme_that_omits_dynamic_is_static(tmp_path):
    """QuantizationArgs defaults ``dynamic`` to False, so a block without the
    key registers ``input_scale``."""
    no_dynamic = {
        "num_bits": 8,
        "type": "float",
        "symmetric": True,
        "strategy": "tensor",
    }
    config = config_with("fp8_channel", input_activations=no_dynamic)
    tensors = quantized_module(P, layout="fp8_channel")
    proc = run("validate", str(write_checkpoint(tmp_path / "bare", tensors, config)))
    assert proc.returncode == EXIT_INVALID_ARTIFACT, proc.stdout
    assert "missing ['input_scale']" in proc.stdout

    tensors[f"{P}.input_scale"] = scalar("BF16")
    result = validate(write_checkpoint(tmp_path / "scaled", tensors, config))
    assert result.ok, result.problems


# =====================================================================
# [17] the payload dtype
# =====================================================================


def _bf16_payload():
    tensors = quantized_module(P, layout="fp8_channel")
    tensors[f"{P}.weight"] = ("BF16", (8, 64), _BF16_ONE * 512)
    return tensors, build_config(layout="fp8_channel", ignore=[])


def _f32_packed():
    tensors = quantized_module(P, layout="w4a16_pack")
    tensors[f"{P}.weight_packed"] = ("F32", (8, 8), _F32_ONE * 64)
    return tensors, build_config(layout="w4a16_pack", ignore=[])


def _fp8_under_dense():
    tensors = quantized_module(P, layout="fp8_channel")
    return tensors, build_config(layout="fp8_channel", fmt="dense", ignore=[])


@pytest.mark.parametrize(
    "label,build,expected",
    [
        ("decompressed", _bf16_payload, "weight is BF16, but float-quantized"),
        ("float-words", _f32_packed, "weight_packed is F32, but pack-quantized"),
        ("fp8-dense", _fp8_under_dense, "weight is F8_E4M3, but dense"),
    ],
)
def test_a_payload_in_another_dtype_fails(label, build, expected, tmp_path):
    tensors, config = build()
    proc = run("validate", str(write_checkpoint(tmp_path / label, tensors, config)))
    assert proc.returncode == EXIT_INVALID_ARTIFACT, proc.stdout
    assert expected in proc.stdout


@pytest.mark.parametrize("layout", VALID_LAYOUTS)
def test_every_fixture_layout_has_its_formats_payload_dtype(layout, tmp_path):
    tensors = quantized_module(P, layout=layout)
    config = build_config(layout=layout, ignore=[])
    result = validate(write_checkpoint(tmp_path / layout, tensors, config))
    assert check(result, "store their payload in the dtype").status == "ok", layout


def test_a_dense_checkpoint_keeps_a_float_payload(tmp_path):
    """``save_compressed=False`` writes the fake-quantized float weight beside
    its scale under the dense format."""
    tensors = quantized_module(P, layout="fp8_channel")
    tensors[f"{P}.weight"] = ("BF16", (8, 64), _BF16_ONE * 512)
    config = build_config(layout="fp8_channel", fmt="dense", ignore=[])
    result = validate(write_checkpoint(tmp_path / "dense", tensors, config))
    assert check(result, "store their payload in the dtype").status == "ok"


def test_another_fp8_encoding_is_undecided_not_a_failure(tmp_path):
    tensors = quantized_module(P, layout="fp8_channel")
    tensors[f"{P}.weight"] = ("F8_E5M2", (8, 64), b"\x3c" * 512)
    config = build_config(layout="fp8_channel", ignore=[])
    result = validate(write_checkpoint(tmp_path / "e5m2", tensors, config))
    payload = check(result, "store their payload in the dtype")
    assert payload.status == "skip", payload
    assert "F8_E5M2" in payload.detail
    assert result.ok, result.problems


def test_a_format_with_no_rule_is_a_skip(tmp_path):
    """``pytorch_dtype`` raises for a 4-bit float, so the naive compressor has
    no dtype to compare against."""
    weights = dict(LAYOUTS["mxfp8"].weights, num_bits=4)
    tensors = quantized_module(P, layout="mxfp8")
    config = build_config(layout="mxfp8", fmt="naive-quantized", ignore=[])
    config["quantization_config"]["config_groups"]["group_0"]["weights"] = weights
    result = validate(write_checkpoint(tmp_path / "fp4", tensors, config))
    assert check(result, "store their payload in the dtype").status == "skip"


# =====================================================================
# [18] only the per-tensor spelling is tolerated
# =====================================================================


@pytest.mark.parametrize(
    "got,want,same",
    [
        ((8,), (8, 1), False),
        ((8, 1, 1), (8, 1), False),
        ((8, 2, 1), (8, 2), False),
        ((1, 1), (1,), False),
        ((), (1,), True),
        ((1,), (), True),
        ((4, 16, 1), (4, 16, 1), True),
    ],
)
def test_shapes_equivalent_tolerates_only_the_per_tensor_spelling(got, want, same):
    assert shapes_equivalent(got, want) is same


def test_a_squeezed_channel_scale_fails(tmp_path):
    tensors = quantized_module(P, layout="fp8_channel")
    tensors[f"{P}.weight_scale"] = ("BF16", (8,), _BF16_ONE * 8)
    config = build_config(layout="fp8_channel", ignore=[])
    proc = run("validate", str(write_checkpoint(tmp_path / "sq", tensors, config)))
    assert proc.returncode == EXIT_INVALID_ARTIFACT, proc.stdout
    assert "weight_scale is [8], channel" in proc.stdout


def test_a_scalar_per_tensor_scale_still_passes(tmp_path):
    tensors = quantized_module(P, layout=FP8_TENSOR)
    tensors[f"{P}.weight_scale"] = ("BF16", (), _BF16_ONE)
    config = build_config(layout=FP8_TENSOR, ignore=[])
    result = validate(write_checkpoint(tmp_path / "scalar", tensors, config))
    assert check(result, "geometry").status == "ok", result.problems


# =====================================================================
# [22] packed rows and the qparams beside weight_scale
# =====================================================================


def _validate_one(tmp_path, label, tensors, layout, **group_fields):
    config = config_with(layout, **group_fields)
    return validate(write_checkpoint(tmp_path / label, tensors, config))


def test_packed_rows_that_contradict_weight_shape_fail(tmp_path):
    tensors = quantized_module(P, layout="w4a16_pack")
    tensors[f"{P}.weight_packed"] = ("I32", (4, 8), b"\x00" * 128)
    result = _validate_one(tmp_path, "rows", tensors, "w4a16_pack")
    assert not result.ok
    assert any("gives it leading dimension(s) [8]" in p for p in result.problems)


def test_a_weight_shape_of_another_rank_fails(tmp_path):
    tensors = quantized_module(P, layout="w4a16_pack")
    tensors[f"{P}.weight_shape"] = ("I64", (3,), struct.pack("<3q", 1, 8, 64))
    result = _validate_one(tmp_path, "rank", tensors, "w4a16_pack")
    assert not result.ok
    assert any("has 3 dimension(s)" in p for p in result.problems)


@pytest.mark.parametrize(
    "label,shape,values",
    [("scalar", (), (8,)), ("stacked", (1, 2), (8, 64))],
)
def test_a_weight_shape_that_is_not_1d_beside_a_2d_payload_fails(
    label, shape, values, tmp_path
):
    """vLLM loads ``weight_shape`` into a ``(2,)`` int64 parameter that asserts
    the loaded shape, and only a stacked expert payload has a 2-D one."""
    tensors = quantized_module(P, layout="w4a16_pack")
    blob = struct.pack(f"<{len(values)}q", *values)
    tensors[f"{P}.weight_shape"] = ("I64", shape, blob)
    result = _validate_one(tmp_path, label, tensors, "w4a16_pack")
    assert check(result, "format requires").status == "FAIL"
    assert any(
        f"weight_shape is a {list(shape)} tensor" in p for p in result.problems
    ), result.problems


def test_a_global_scale_of_two_elements_fails(tmp_path):
    tensors = quantized_module(P, layout="nvfp4")
    tensors[f"{P}.weight_global_scale"] = scalar("F32", (2,))
    proc = run(
        "validate",
        str(
            write_checkpoint(
                tmp_path / "global", tensors, build_config(layout="nvfp4", ignore=[])
            )
        ),
    )
    assert proc.returncode == EXIT_INVALID_ARTIFACT, proc.stdout
    assert "weight_global_scale is [2]" in proc.stdout


def test_a_static_per_tensor_input_scale_must_be_one_element(tmp_path):
    static = {"num_bits": 8, "type": "float", "strategy": "tensor", "dynamic": False}
    tensors = quantized_module(P, layout="fp8_channel")
    tensors[f"{P}.input_scale"] = scalar("BF16", (8,))
    result = _validate_one(
        tmp_path, "input", tensors, "fp8_channel", input_activations=static
    )
    assert any("input_scale is [8]" in p for p in result.problems), result.problems


def _asymmetric_pack(zero_point_shape):
    tensors = quantized_module(P, layout="w4a16_pack")
    count = zero_point_shape[0] * zero_point_shape[1]
    tensors[f"{P}.weight_zero_point"] = ("I32", zero_point_shape, b"\x00" * 4 * count)
    return tensors


def test_a_packed_zero_point_is_packed_along_its_rows(tmp_path):
    """``PackedQuantizationCompressor`` packs a group zero point with
    ``pack_to_int32(..., packed_dim=0)``: 8 rows of int4 fit one int32 row."""
    weights = dict(LAYOUTS["w4a16_pack"].weights, symmetric=False)
    good = _validate_one(
        tmp_path, "zp-good", _asymmetric_pack((1, 2)), "w4a16_pack", weights=weights
    )
    assert good.ok, good.problems
    bad = _validate_one(
        tmp_path, "zp-bad", _asymmetric_pack((8, 2)), "w4a16_pack", weights=weights
    )
    assert any("weight_zero_point is [8, 2]" in p for p in bad.problems)


# =====================================================================
# [37] stacked MoE experts
# =====================================================================


def _per_expert_checkpoint(root, layout, experts=4):
    tensors = {}
    for e in range(experts):
        for proj, (rows, cols) in {
            "gate_proj": (8, 64),
            "up_proj": (8, 64),
            "down_proj": (64, 64),
        }.items():
            tensors.update(
                quantized_module(
                    f"model.layers.0.mlp.experts.{e}.{proj}",
                    layout=layout,
                    rows=rows,
                    hidden=cols,
                )
            )
    return write_checkpoint(root, tensors, build_config(layout=layout, ignore=[]))


@pytest.mark.parametrize(
    "layout", ["fp8_channel", "fp8_block", "w4a16_pack", "nvfp4", "mxfp4", FP8_TENSOR]
)
def test_experts_stacked_by_upstreams_packer_pass(layout, tmp_path):
    """compressed-tensors' own ``MoEExpertPacker`` writes one 3-D tensor per
    projection, gate and up fused, every qparam stacked alongside."""
    pytest.importorskip("torch")
    packer = pytest.importorskip(
        "compressed_tensors.entrypoints.convert.converters.moe_expert_packer"
    )
    from compressed_tensors.entrypoints.convert.convert_checkpoint import (
        convert_checkpoint,
    )

    label = layout if isinstance(layout, str) else layout.name
    source = _per_expert_checkpoint(tmp_path / f"{label}-src", layout)
    out = tmp_path / label
    convert_checkpoint(
        str(source),
        str(out),
        converter=packer.MoEExpertPacker.from_pretrained(str(source)),
        max_workers=1,
        device="cpu",
    )
    result = validate(out, dequantize=False)
    assert result.ok, (label, result.problems)
    assert check(result, "geometry").status == "ok"


def test_stacked_shapes_follow_the_packers_stack_and_fuse():
    group = {"strategy": "group", "group_size": 32}
    rule = lambda s: expected_scale_shapes(group, s)  # noqa: E731
    assert stored_shapes(rule, (4, 64, 64), "down_proj") == [(4, 64, 2)]
    assert stored_shapes(rule, (4, 16, 64), "gate_up_proj") == [(4, 16, 2)]
    # gate and up are blocked separately, then concatenated.
    block = {"strategy": "block", "block_structure": [128, 128]}
    rule = lambda s: expected_scale_shapes(block, s)  # noqa: E731
    assert stored_shapes(rule, (4, 16, 64), "gate_up_proj") == [(4, 1, 1), (4, 2, 1)]
    assert stored_shapes(rule, (4, 16, 64), "down_proj") == [(4, 1, 1)]
    one = lambda s: [(1,)]  # noqa: E731
    assert stored_shapes(one, (4, 16, 64), "gate_up_proj") == [(4, 1), (4, 2)]
    assert stored_shapes(one, (8, 64), "down_proj") == [(1,)]
    # No upstream path writes any other rank.
    assert stored_shapes(one, (2, 4, 16, 64), "down_proj") is UNKNOWN_EXPECTATION


def test_a_stacked_scale_missing_its_trailing_dimension_fails(tmp_path):
    tensors = {
        f"{P}.weight": ("F8_E4M3", (4, 64, 64), b"\x38" * (4 * 64 * 64)),
        f"{P}.weight_scale": ("BF16", (4, 64), _BF16_ONE * 256),
    }
    result = _validate_one(tmp_path, "squeezed", tensors, "fp8_channel")
    assert any("weight_scale is [4, 64]" in p for p in result.problems)


def test_a_rank_four_payload_is_never_compared_against_a_2d_grid(tmp_path):
    tensors = {
        f"{P}.weight": ("F8_E4M3", (2, 2, 8, 64), b"\x38" * (2 * 2 * 8 * 64)),
        f"{P}.weight_scale": ("BF16", (2, 2, 8, 1), _BF16_ONE * 32),
    }
    result = _validate_one(tmp_path, "rank4", tensors, "fp8_channel")
    assert check(result, "geometry").status == "skip"


def test_a_stacked_weight_shape_is_not_read_as_one_shape(tmp_path):
    """``MoEExpertPacker`` stacks ``weight_shape`` into ``[E, 2]``, one shape
    per expert, so its eight values are not one eight-dimensional shape."""
    tensors = {
        f"{P}.weight_packed": ("I32", (4, 64, 8), b"\x00" * (4 * 64 * 8 * 4)),
        f"{P}.weight_scale": ("BF16", (4, 64, 2), _BF16_ONE * 512),
        f"{P}.weight_shape": ("I64", (4, 2), struct.pack("<8q", *([64, 64] * 4))),
    }
    result = _validate_one(tmp_path, "stacked", tensors, "w4a16_pack")
    assert result.ok, result.problems
    assert check(result, "geometry").status == "ok"


# =====================================================================
# [20] the kv-cache scales
# =====================================================================


def _attention(prefix, *, scales=True):
    tensors = {}
    for proj in ("q_proj", "k_proj", "v_proj"):
        tensors.update(quantized_module(f"{prefix}.{proj}"))
    if scales:
        tensors[f"{prefix}.k_scale"] = scalar()
        tensors[f"{prefix}.v_scale"] = scalar()
    return tensors


def _kv_checkpoint(tmp_path, label, tensors, kv=STATIC_KV):
    config = build_config(ignore=[])
    config["quantization_config"]["kv_cache_scheme"] = kv
    return write_checkpoint(tmp_path / label, tensors, config)


KV_CHECK = "kv_cache_scheme"


def test_a_static_kv_scheme_without_any_kv_scale_fails(tmp_path):
    tensors = {}
    for layer in range(2):
        tensors.update(_attention(f"model.layers.{layer}.self_attn", scales=False))
    proc = run("validate", str(_kv_checkpoint(tmp_path, "none", tensors)))
    assert proc.returncode == EXIT_INVALID_ARTIFACT, proc.stdout
    assert "model.layers.*.self_attn: none of 2 attention module(s)" in proc.stdout


def test_a_static_kv_scheme_with_its_scales_passes(tmp_path):
    tensors = {}
    for layer in range(2):
        tensors.update(_attention(f"model.layers.{layer}.self_attn"))
    proc = run("validate", str(_kv_checkpoint(tmp_path, "all", tensors)))
    assert proc.returncode == EXIT_OK, proc.stdout
    assert "2 attention module(s) carry k_scale, v_scale" in proc.stdout


def test_one_layer_missing_its_kv_scales_fails_by_name(tmp_path):
    tensors = {}
    for layer in range(3):
        tensors.update(_attention(f"model.layers.{layer}.self_attn", scales=layer != 1))
    result = validate(_kv_checkpoint(tmp_path, "one", tensors), dequantize=False)
    assert check(result, KV_CHECK).status == "FAIL"
    assert any(
        p.startswith("model.layers.1.self_attn: missing") for p in result.problems
    )


def test_a_half_present_kv_pair_fails(tmp_path):
    tensors = _attention("model.layers.0.self_attn")
    tensors.pop("model.layers.0.self_attn.v_scale")
    result = validate(_kv_checkpoint(tmp_path, "half", tensors), dequantize=False)
    assert any("missing ['v_scale']" in p for p in result.problems), result.problems


def test_an_attention_stack_that_takes_no_cache_is_not_a_failure(tmp_path):
    """An attention module whose forward takes no cache -- typically a vision
    tower's -- has k_proj/v_proj, but ``is_cached_attention_module`` rejects
    it, so no scale is registered on it."""
    tensors = {}
    for layer in range(2):
        tensors.update(_attention(f"model.layers.{layer}.self_attn"))
        tensors.update(
            _attention(f"vision_tower.layers.{layer}.self_attn", scales=False)
        )
    result = validate(_kv_checkpoint(tmp_path, "vision", tensors), dequantize=False)
    kv = check(result, KV_CHECK)
    assert kv.status == "ok", result.problems
    assert "2 not decided" in kv.name
    assert result.ok


def test_a_dynamic_kv_scheme_needs_no_scale(tmp_path):
    tensors = _attention("model.layers.0.self_attn", scales=False)
    kv = dict(STATIC_KV, dynamic=True)
    result = validate(_kv_checkpoint(tmp_path, "dyn", tensors, kv), dequantize=False)
    assert check(result, KV_CHECK).status == "skip"
    assert result.ok


def test_a_kv_scheme_omitting_dynamic_is_static(tmp_path):
    tensors = _attention("model.layers.0.self_attn", scales=False)
    kv = {k: v for k, v in STATIC_KV.items() if k != "dynamic"}
    result = validate(_kv_checkpoint(tmp_path, "omit", tensors, kv), dequantize=False)
    assert check(result, KV_CHECK).status == "FAIL"


def test_the_projection_output_scale_spelling_is_undecided(tmp_path):
    """vLLM's Fp8 and Quark configs remap ``k_proj.output_scale`` to the
    attention module's ``k_scale`` and its compressed-tensors config does not,
    while compressed-tensors' kv-cache path never writes it."""
    tensors = _attention("model.layers.0.self_attn", scales=False)
    for proj in ("k_proj", "v_proj"):
        tensors[f"model.layers.0.self_attn.{proj}.output_scale"] = scalar()
    result = validate(_kv_checkpoint(tmp_path, "legacy", tensors), dequantize=False)
    kv = check(result, KV_CHECK)
    assert kv.status == "skip", kv
    assert "on a projection" in kv.detail


def test_the_fused_kv_scale_spelling_is_undecided(tmp_path):
    """vLLM's base ``get_cache_scale_mapper`` remaps the deprecated
    ``<attn>.kv_scale`` to ``k_scale``; compressed-tensors never writes it."""
    tensors = _attention("model.layers.0.self_attn", scales=False)
    tensors["model.layers.0.self_attn.kv_scale"] = scalar()
    result = validate(_kv_checkpoint(tmp_path, "fused", tensors), dequantize=False)
    kv = check(result, KV_CHECK)
    assert kv.status == "skip", kv
    assert "kv_scale" in kv.detail
    assert result.ok, result.problems


def test_no_identifiable_attention_module_is_a_skip(tmp_path):
    tensors = dense_module(P)
    tensors.update(quantized_module("model.layers.0.self_attn.c_attn"))
    result = validate(_kv_checkpoint(tmp_path, "c-attn", tensors), dequantize=False)
    assert check(result, KV_CHECK).status == "skip"


def test_no_kv_scheme_records_no_kv_check(tmp_path):
    tensors = _attention("model.layers.0.self_attn", scales=False)
    config = build_config(ignore=[])
    result = validate(write_checkpoint(tmp_path / "nokv", tensors, config))
    assert not [c for c in result.checks if KV_CHECK in c.name]
