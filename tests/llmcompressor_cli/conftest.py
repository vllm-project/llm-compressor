# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Synthetic compressed checkpoints, written by hand.

Written with ``struct`` and ``json`` rather than by running a quantization, for
three reasons: it needs no GPU and no model download, it is kilobytes so the
whole suite is fast, and -- most importantly -- it lets a test construct a
checkpoint that is *wrong in one specific way*, which is the only way to prove
a validator actually fails.

The fixture is parametrised over formats because the CLI is format-sensitive:
:data:`LAYOUTS` carries the on-disk geometry of each family the library emits,
taken from each compressor's ``compress`` and checked against real
``model_free_ptq`` and ``oneshot`` output.
"""

import json
import struct
from dataclasses import dataclass, field
from pathlib import Path

import pytest

# E4M3: sign(1) exponent(4) mantissa(3), bias 7. 0x38 is 0 0111 000 -> 1.0.
PAYLOAD_BYTE = 0x38
# E8M0 scales are a uint8 exponent biased by 127, so 127 is 2**0 == 1.0.
SCALE_BYTE = 127
# The all-ones code is non-finite in every scale dtype used here.
SCALE_NAN_BYTE = 0xFF

GROUP_SIZE = 32
HIDDEN = 64  # K, two groups of 32
ROWS = 8  # N
LAYERS = 2

_BF16_ONE = b"\x80\x3f"
_F32_ONE = struct.pack("<f", 1.0)


def write_safetensors(path, tensors):
    """Write a real safetensors file from ``{name: (dtype, shape, bytes)}``."""
    header = {}
    offset = 0
    blobs = []
    for name, (dtype, shape, blob) in tensors.items():
        header[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [offset, offset + len(blob)],
        }
        offset += len(blob)
        blobs.append(blob)
    raw = json.dumps(header, separators=(",", ":")).encode("utf-8")
    # safetensors requires the data section to start 8-byte aligned.
    pad = (8 - (len(raw) % 8)) % 8
    raw += b" " * pad
    Path(path).write_bytes(struct.pack("<Q", len(raw)) + raw + b"".join(blobs))
    return header


def _int64_tensor(values):
    blob = b"".join(struct.pack("<q", int(v)) for v in values)
    return ("I64", (len(values),), blob)


# --------------------------------------------------------------------------
# format layouts
# --------------------------------------------------------------------------


@dataclass
class Layout:
    """How one compression format lays a quantized module out on disk.

    :param payload_leaf: ``weight`` for the naive family, ``weight_packed``
        for every packing compressor.
    :param payload_dtype: safetensors tag of the payload.
    :param stored_cols: logical K -> stored last dimension. The inverse of
        each compressor's packing.
    :param scale_leaf: ``weight_scale``, or ``weight_scale_inv`` for the
        DeepSeek-style fp8-block spelling.
    :param scale_dtype: safetensors tag of the scale.
    :param scale_shape: ``(N, K) -> scale shape``, mirroring the strategy
        ladder in ``compressed_tensors.quantization.lifecycle.initialize``.
    :param weights: the ``config_groups[*].weights`` block this layout implies.
    :param extra: additional per-module tensors the compressor emits.
    :param emits_weight_shape: whether ``weight_shape`` is written, which is
        what makes a lossy packing invertible.
    """

    name: str
    fmt: str
    payload_leaf: str
    payload_dtype: str
    stored_cols: object
    scale_leaf: str
    scale_dtype: str
    scale_shape: object
    weights: dict
    extra: dict = field(default_factory=dict)
    emits_weight_shape: bool = False


def _group_scale(group_size):
    def shape(n, k):
        return (n, -(-k // group_size))

    return shape


def _block_scale(rows, cols):
    def shape(n, k):
        return (-(-n // rows), -(-k // cols))

    return shape


LAYOUTS = {
    # NaiveQuantizationCompressor family: payload stored unpacked.
    "mxfp8": Layout(
        name="mxfp8",
        fmt="mxfp8-quantized",
        payload_leaf="weight",
        payload_dtype="F8_E4M3",
        stored_cols=lambda k: k,
        scale_leaf="weight_scale",
        scale_dtype="U8",
        scale_shape=_group_scale(32),
        weights={
            "num_bits": 8,
            "type": "float",
            "symmetric": True,
            "strategy": "group",
            "group_size": 32,
            "block_structure": None,
            "dynamic": False,
            "scale_dtype": "torch.uint8",
        },
    ),
    # float-quantized, per-channel: one scale per output row.
    "fp8_channel": Layout(
        name="fp8_channel",
        fmt="float-quantized",
        payload_leaf="weight",
        payload_dtype="F8_E4M3",
        stored_cols=lambda k: k,
        scale_leaf="weight_scale",
        scale_dtype="BF16",
        scale_shape=lambda n, k: (n, 1),
        weights={
            "num_bits": 8,
            "type": "float",
            "symmetric": True,
            "strategy": "channel",
            "group_size": None,
            "block_structure": None,
            "dynamic": False,
        },
    ),
    # float-quantized, block: the layout model_free_ptq's FP8_BLOCK writes.
    "fp8_block": Layout(
        name="fp8_block",
        fmt="float-quantized",
        payload_leaf="weight",
        payload_dtype="F8_E4M3",
        stored_cols=lambda k: k,
        scale_leaf="weight_scale",
        scale_dtype="BF16",
        scale_shape=_block_scale(128, 128),
        weights={
            "num_bits": 8,
            "type": "float",
            "symmetric": True,
            "strategy": "block",
            "group_size": None,
            "block_structure": [128, 128],
            "dynamic": False,
        },
    ),
    # The DeepSeek-style fp8-block spelling. Real producers of it declare a
    # non-compressed-tensors quant_method; under a compressed-tensors format,
    # as here, it cannot be loaded.
    "fp8_block_inv": Layout(
        name="fp8_block_inv",
        fmt="float-quantized",
        payload_leaf="weight",
        payload_dtype="F8_E4M3",
        stored_cols=lambda k: k,
        scale_leaf="weight_scale_inv",
        scale_dtype="F32",
        scale_shape=_block_scale(128, 128),
        weights={
            "num_bits": 8,
            "type": "float",
            "symmetric": True,
            "strategy": "block",
            "group_size": None,
            "block_structure": [128, 128],
            "dynamic": False,
        },
    ),
    # PackedQuantizationCompressor: ceil(K * num_bits / 32) int32 words, plus
    # a weight_shape tensor because that packing is not invertible.
    "w4a16_pack": Layout(
        name="w4a16_pack",
        fmt="pack-quantized",
        payload_leaf="weight_packed",
        payload_dtype="I32",
        stored_cols=lambda k: -(-(k * 4) // 32),
        scale_leaf="weight_scale",
        scale_dtype="BF16",
        scale_shape=_group_scale(32),
        weights={
            "num_bits": 4,
            "type": "int",
            "symmetric": True,
            "strategy": "group",
            "group_size": 32,
            "block_structure": None,
            "dynamic": False,
        },
        emits_weight_shape=True,
    ),
    # MXFP4PackedCompressor: two fp4 nibbles per uint8.
    "mxfp4": Layout(
        name="mxfp4",
        fmt="mxfp4-pack-quantized",
        payload_leaf="weight_packed",
        payload_dtype="U8",
        stored_cols=lambda k: k // 2,
        scale_leaf="weight_scale",
        scale_dtype="U8",
        scale_shape=_group_scale(32),
        weights={
            "num_bits": 4,
            "type": "float",
            "symmetric": True,
            "strategy": "group",
            "group_size": 32,
            "block_structure": None,
            "dynamic": False,
            "scale_dtype": "torch.uint8",
        },
    ),
    # MXFP6PackedCompressor: four fp6 values per three bytes.
    "mxfp6": Layout(
        name="mxfp6",
        fmt="mxfp6-pack-quantized",
        payload_leaf="weight_packed",
        payload_dtype="U8",
        stored_cols=lambda k: k * 3 // 4,
        scale_leaf="weight_scale",
        scale_dtype="U8",
        scale_shape=_group_scale(32),
        weights={
            "num_bits": 6,
            "type": "float",
            "symmetric": True,
            "strategy": "group",
            "group_size": 32,
            "block_structure": None,
            "dynamic": False,
            "scale_dtype": "torch.uint8",
        },
    ),
    # NVFP4PackedCompressor: nibble packing, fp8 scale, and a global scale.
    "nvfp4": Layout(
        name="nvfp4",
        fmt="nvfp4-pack-quantized",
        payload_leaf="weight_packed",
        payload_dtype="U8",
        stored_cols=lambda k: k // 2,
        scale_leaf="weight_scale",
        scale_dtype="F8_E4M3",
        scale_shape=_group_scale(16),
        weights={
            "num_bits": 4,
            "type": "float",
            "symmetric": True,
            "strategy": "tensor_group",
            "group_size": 16,
            "block_structure": None,
            "dynamic": False,
            "scale_dtype": "torch.float8_e4m3fn",
        },
        extra={"weight_global_scale": ("F32", (1,), _F32_ONE)},
    ),
}

#: Every layout the fixture can write.
ALL_LAYOUTS = tuple(LAYOUTS)

#: The layouts compressed-tensors can load. ``fp8_block_inv`` is excluded: no
#: compressed-tensors compressor reads ``weight_scale_inv``, so under a
#: compressed-tensors format that layout is a defect, and is tested as one.
VALID_LAYOUTS = tuple(name for name in LAYOUTS if name != "fp8_block_inv")

# The byte pattern that encodes a healthy 1.0 in each dtype. A single repeated
# byte will not do: 0x7F is a valid E8M0 exponent (2**0) but NaN in E4M3.
_HEALTHY_BYTES = {
    "U8": bytes([SCALE_BYTE]),
    "I8": b"\x01",
    "F8_E4M3": bytes([PAYLOAD_BYTE]),
    "F8_E5M2": b"\x3c",
    "F16": b"\x00\x3c",
    "BF16": _BF16_ONE,
    "I32": struct.pack("<i", 1),
    "F32": _F32_ONE,
    "I64": struct.pack("<q", 1),
    "F64": struct.pack("<d", 1.0),
}

_WIDTHS = {
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "BF16": 2,
    "F16": 2,
    "I32": 4,
    "F32": 4,
    "I64": 8,
    "F64": 8,
}


def _fill(dtype, shape, byte=None):
    """``count`` elements of ``dtype``.

    ``byte is None`` or ``byte == SCALE_BYTE`` means "a healthy 1.0 in this
    dtype"; any other value is repeated verbatim, which is how a test asks for
    a deliberately broken tensor.
    """
    count = 1
    for dim in shape:
        count *= dim
    if byte is None or byte == SCALE_BYTE:
        return _HEALTHY_BYTES[dtype] * count
    return bytes([byte]) * (count * _WIDTHS[dtype])


def quantized_module(
    prefix,
    *,
    layout="mxfp8",
    rows=ROWS,
    hidden=HIDDEN,
    scale_byte=SCALE_BYTE,
):
    """One module's worth of tensors in ``layout``'s on-disk shape."""
    spec = LAYOUTS[layout] if isinstance(layout, str) else layout
    cols = spec.stored_cols(hidden)
    payload_byte = None if spec.payload_leaf == "weight" else PAYLOAD_BYTE
    tensors = {
        f"{prefix}.{spec.payload_leaf}": (
            spec.payload_dtype,
            (rows, cols),
            _fill(spec.payload_dtype, (rows, cols), payload_byte),
        )
    }
    scale_shape = spec.scale_shape(rows, hidden)
    tensors[f"{prefix}.{spec.scale_leaf}"] = (
        spec.scale_dtype,
        scale_shape,
        _fill(spec.scale_dtype, scale_shape, scale_byte),
    )
    if spec.emits_weight_shape:
        tensors[f"{prefix}.weight_shape"] = _int64_tensor((rows, hidden))
    for leaf, value in spec.extra.items():
        tensors[f"{prefix}.{leaf}"] = value
    return tensors


def dense_module(prefix, *, rows=ROWS, hidden=HIDDEN, dtype="BF16"):
    return {f"{prefix}.weight": (dtype, (rows, hidden), _fill(dtype, (rows, hidden)))}


def norm_module(prefix, *, hidden=HIDDEN):
    """A 1-D weight: could never be targeted, so must not count as untouched."""
    return {f"{prefix}.weight": ("BF16", (hidden,), _fill("BF16", (hidden,)))}


def build_config(
    *,
    ignore=None,
    layout="mxfp8",
    fmt=None,
    config_groups=None,
    targets=None,
    group_size=None,
):
    """A ``config.json`` matching ``layout``."""
    spec = LAYOUTS[layout] if isinstance(layout, str) else layout
    weights = dict(spec.weights)
    if group_size is not None:
        weights["group_size"] = group_size
    groups = config_groups or {
        "group_0": {
            "targets": list(targets) if targets is not None else ["Linear"],
            "weights": weights,
            "input_activations": None,
            "output_activations": None,
        }
    }
    return {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "quantization_config": {
            "format": fmt if fmt is not None else spec.fmt,
            "quantization_status": "compressed",
            "config_groups": groups,
            "ignore": list(
                ignore
                if ignore is not None
                else [r"re:.*lm_head$", r"re:.*embed_tokens$"]
            ),
        },
    }


def make_checkpoint(
    root,
    *,
    shards=2,
    layout="mxfp8",
    ignore=None,
    extra_tensors=None,
    config=None,
    write_index=True,
    index_name="model.safetensors.index.json",
    total_size=None,
    scale_byte=SCALE_BYTE,
    targets=None,
):
    """Write a well-formed checkpoint in ``layout``, then let callers break it.

    Layout: ``LAYERS`` layers of two quantized projections each, one dense
    ``lm_head`` and one dense ``embed_tokens`` (both covered by the default
    ignore list), and one 1-D norm per layer.
    """
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)

    per_shard = [dict() for _ in range(shards)]
    for layer in range(LAYERS):
        bucket = per_shard[layer % shards]
        bucket.update(
            quantized_module(
                f"model.layers.{layer}.self_attn.q_proj",
                layout=layout,
                scale_byte=scale_byte,
            )
        )
        bucket.update(
            quantized_module(
                f"model.layers.{layer}.mlp.down_proj",
                layout=layout,
                scale_byte=scale_byte,
            )
        )
        bucket.update(norm_module(f"model.layers.{layer}.input_layernorm"))
    per_shard[0].update(dense_module("model.embed_tokens"))
    per_shard[-1].update(dense_module("lm_head"))
    if extra_tensors:
        per_shard[-1].update(extra_tensors)

    weight_map = {}
    total = 0
    for i, tensors in enumerate(per_shard):
        name = (
            f"model-{i + 1:05d}-of-{shards:05d}.safetensors"
            if shards > 1
            else "model.safetensors"
        )
        write_safetensors(root / name, tensors)
        for tensor_name, (_, _, blob) in tensors.items():
            weight_map[tensor_name] = name
            total += len(blob)

    (root / "config.json").write_text(
        json.dumps(
            config or build_config(ignore=ignore, layout=layout, targets=targets),
            indent=2,
        )
    )
    if write_index:
        (root / index_name).write_text(
            json.dumps(
                {
                    "metadata": {
                        "total_size": total if total_size is None else total_size
                    },
                    "weight_map": weight_map,
                },
                indent=2,
            )
        )
    return root


@pytest.fixture
def good_checkpoint(tmp_path):
    """A checkpoint with nothing wrong with it."""
    return make_checkpoint(tmp_path / "good")


@pytest.fixture
def source_checkpoint(tmp_path):
    """A dense bf16 'source' for the same modules, so --src has real bytes."""
    root = tmp_path / "src"
    root.mkdir(parents=True, exist_ok=True)
    tensors = {}
    for layer in range(LAYERS):
        tensors.update(dense_module(f"model.layers.{layer}.self_attn.q_proj"))
        tensors.update(dense_module(f"model.layers.{layer}.mlp.down_proj"))
        tensors.update(norm_module(f"model.layers.{layer}.input_layernorm"))
    tensors.update(dense_module("model.embed_tokens"))
    tensors.update(dense_module("lm_head"))
    write_safetensors(root / "model.safetensors", tensors)
    (root / "config.json").write_text(json.dumps({"model_type": "llama"}, indent=2))
    return root
