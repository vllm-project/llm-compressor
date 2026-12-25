# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""The one place format knowledge lives.

Every fact here is either read live out of ``compressed_tensors`` or mirrors a
named function in it, cited by name. Keeping format rules in one module, next
to their upstream sources, is what lets every verb agree about a checkpoint:
the packing factor, the scale spelling and the expected scale shape are decided
once, here, and nowhere else.

Nothing here imports ``llmcompressor``, and ``compressed_tensors`` is optional:
every lookup degrades to a documented literal fallback so the read-only verbs
still run in a serving environment.
"""

import math

__all__ = [
    "CANONICAL_FORMATS",
    "PAYLOAD_LEAVES",
    "SCALE_LEAVES",
    "SHAPE_LEAF",
    "FUSED_GROUPS",
    "UNFUSED_BY_ARCHITECTURE",
    "LEGACY_LAYOUT_FORMATS",
    "FUSED_EXPERT_LEAF",
    "KV_CACHE_PROJECTIONS",
    "NO_SCALE_EXPECTED",
    "UNKNOWN_EXPECTATION",
    "known_formats",
    "is_qparam_name",
    "logical_last_dim",
    "packed_last_dim",
    "block_structure",
    "expected_scale_shapes",
    "stored_shapes",
    "qparam_leaves",
    "payload_dtype_rule",
    "shapes_equivalent",
    "geometry_label",
]

# Mirrors compressed_tensors.config.CompressionFormat. Used only when the enum
# cannot be imported; `known_formats()` prefers the live enum, so a member
# added upstream is recognised without touching this list.
CANONICAL_FORMATS = (
    "dense",
    "sparse-bitmask",
    "sparse-24-bitmask",
    "int-quantized",
    "float-quantized",
    "naive-quantized",
    "pack-quantized",
    "marlin-24",
    "mixed-precision",
    "nvfp4-pack-quantized",
    "mxfp4-pack-quantized",
    "mxfp6-pack-quantized",
    "mxfp8-quantized",
)

# The tensor holding a quantized weight: `weight` for the naive family
# (float-quantized, int-quantized, naive-quantized, and mxfp8-quantized, which
# extends NaiveQuantizationCompressor), `weight_packed` for every packing
# compressor (PackedQuantizationCompressor, NVFP4PackedCompressor and the MX
# packers derived from it).
PAYLOAD_LEAVES = ("weight", "weight_packed")

# The weight scale every compressor in compressed_tensors reads and writes.
# `weight_scale_inv`, the DeepSeek-style fp8-block spelling, is deliberately
# absent: no compressed-tensors compressor reads it, so in a compressed-tensors
# checkpoint a module carrying it and no `weight_scale` cannot be loaded.
# Checkpoints that use it declare a non-compressed-tensors `quant_method` and
# are outside this CLI's scope.
SCALE_LEAVES = ("weight_scale",)

# Sibling modules a serving engine packs into one weight, and which therefore
# must share one quantization scheme, keyed by vLLM's name for the packed
# module. `qkv_proj` and `gate_up_proj` are vLLM's default
# `packed_modules_mapping` entries, used for every Llama-style decoder.
# `fused_qkv_a_proj` is the entry vLLM's `DeepseekV2ForCausalLM`, and every
# class derived from it (`DeepseekV3ForCausalLM` among them), adds whenever
# the config sets `q_lora_rank`; without `q_lora_rank` that attention has a
# `q_proj` and no `q_a_proj`.
FUSED_GROUPS = {
    "qkv_proj": ("q_proj", "k_proj", "v_proj"),
    "gate_up_proj": ("gate_proj", "up_proj"),
    "fused_qkv_a_proj": ("q_a_proj", "kv_a_proj_with_mqa"),
}

# Architectures (config.json's `architectures`) whose vLLM implementation
# keeps a FUSED_GROUPS set's members as separate layers although the names
# match. vLLM's `MiniCPM3Attention` builds `q_a_proj` and `kv_a_proj_with_mqa`
# as two `ReplicatedLinear` layers, and `MiniCPM3ForCausalLM`'s
# `packed_modules_mapping` lists only `gate_up_proj`.
UNFUSED_BY_ARCHITECTURE = {
    "fused_qkv_a_proj": ("MiniCPM3ForCausalLM",),
}

# The `CompressionFormat` members compressed_tensors.config.base marks as
# legacy. No compressor in `BaseCompressor`'s registry reads them, so the
# per-module layout a checkpoint declaring one carries is not one this tool
# can check; `validate` reports such modules as a skip.
LEGACY_LAYOUT_FORMATS = ("sparse-bitmask", "sparse-24-bitmask", "marlin-24")
# The module name `MoEExpertPacker` gives a fused gate/up expert stack:
# `build_output_tensors` replaces the `gate_proj` segment of the stacked name
# with it.
FUSED_EXPERT_LEAF = "gate_up_proj"

# Mirrors `_KV_CACHE_PROJECTION_NAMES` in
# compressed_tensors.quantization.lifecycle.initialize.
# `is_cached_attention_module` accepts only an attention module with one of
# these children (and an "attention" class name and a forward that takes the
# cache, which a checkpoint does not record), and `_apply_kv_cache_scheme`
# registers k/v scales on the modules it accepts.
KV_CACHE_PROJECTIONS = ("k_proj", "v_proj", "qkv_proj", "kv_b_proj")

# `weight_shape` is NOT a quantization parameter. It is an int tensor holding
# the pre-packing logical shape, written by
# `PackedQuantizationCompressor.compress` as `torch.tensor(weight.shape)`. It
# is the authoritative source for the unpacked K, and is never scanned for NaN.
SHAPE_LEAF = "weight_shape"

# The three answers `expected_scale_shapes` can give are kept distinct, because
# "no scale is expected here" and "this tool cannot say what to expect" call for
# different reports: the first is a correct artifact, the second must surface
# as a skip so that a geometry check which compared nothing never reads as a
# pass.
NO_SCALE_EXPECTED = "no-scale-expected"  # fully dynamic: upstream registers none
UNKNOWN_EXPECTATION = "unknown-expectation"  # cannot compute one -> skip


def known_formats():
    """Return ``(format_names, read_live)``.

    This *is* ``CompressionFormat``, read live when importable. It is
    deliberately the format enum and not ``BaseCompressor.registered_names()``:
    the compressor registry has no entry for several formats the ecosystem
    writes -- ``mixed-precision`` (written by ``model_free_ptq`` whenever a run
    produces more than one format, and by ``QuantizationConfig.merge``) and the
    legacy ``sparse-bitmask``, ``sparse-24-bitmask`` and ``marlin-24`` -- and a
    checkpoint declaring one of them is not malformed. Its modules are in a
    layout this tool does not read (:data:`LEGACY_LAYOUT_FORMATS`), so
    ``validate`` reports them as a skip rather than as modules that lost their
    scale.
    """
    try:
        from compressed_tensors.config import CompressionFormat

        return frozenset(member.value for member in CompressionFormat), True
    except Exception:
        return frozenset(CANONICAL_FORMATS), False


def is_qparam_name(leaf: str) -> bool:
    """Whether ``leaf`` names a quantization parameter worth scanning.

    Mirrors ``compressed_tensors.utils.safetensors_load.is_quantization_param``
    (``name.endswith("_scale") or name.endswith("zero_point")``) and adds the
    fp8-block ``weight_scale_inv`` spelling, so a NaN in one is still found even
    though no compressor reads it.

    Deliberately broader than the weight: ``input_scale``, ``k_scale``,
    ``v_scale``, ``weight_global_scale`` and ``input_global_scale`` are all
    quantization parameters the compressors and the attention initialisation
    emit, and a NaN in any of them is fatal at serve time.
    """
    if leaf == SHAPE_LEAF:
        return False
    return (
        leaf.endswith("_scale")
        or leaf.endswith("zero_point")
        or leaf == "weight_scale_inv"
    )


def logical_last_dim(fmt, stored_last_dim: int, num_bits=None):
    """Recover the unpacked last dimension (K) from the stored one.

    Returns ``(k, exact)``. ``exact`` is False when the inverse of the packing
    is lossy, in which case a geometry mismatch must not be reported as a
    defect -- ``ceil`` is not injective, so several K values pack to the same
    width.

    The packing factors, from each compressor's ``compress``:

    * ``pack-quantized``: ``ceil(K * num_bits / 32)`` int32 words
      (``PackedQuantizationCompressor``), so the factor is 8 for 4-bit and 4
      for 8-bit weights. **Lossy**, which is exactly why that compressor also
      emits ``weight_shape``; callers prefer that tensor and treat this as a
      fallback.
    * ``nvfp4-pack-quantized`` / ``mxfp4-pack-quantized``: two fp4 nibbles per
      uint8, so ``K = 2 * stored``. Exact.
    * ``mxfp6-pack-quantized``: four fp6 values per three bytes;
      ``MXFP6PackedCompressor.decompress`` unpacks to ``n * 4 // 3``. Exact.
    * everything else (the naive family, including ``mxfp8-quantized``): the
      payload is stored unpacked, so ``K = stored``.
    """
    fmt = (fmt or "").lower()
    if fmt in ("nvfp4-pack-quantized", "mxfp4-pack-quantized"):
        return stored_last_dim * 2, True
    if fmt == "mxfp6-pack-quantized":
        return stored_last_dim * 4 // 3, True
    if fmt == "pack-quantized":
        if not num_bits:
            return None, False
        # Inverse of ceil(K * num_bits / 32); the true K lies in a window of
        # width 32/num_bits - 1, so this is an upper bound, not a fact.
        return stored_last_dim * 32 // num_bits, False
    return stored_last_dim, True


def packed_last_dim(fmt, logical_k: int, num_bits=None):
    """The stored last dimension a format's compressor writes for logical K.

    The exact forward direction of :func:`logical_last_dim`, used when the
    artifact carries ``weight_shape`` and the packed width can therefore be
    checked rather than inferred. Returns None for a format that stores its
    payload unpacked or whose packing is not known here.
    """
    fmt = (fmt or "").lower()
    if fmt in ("nvfp4-pack-quantized", "mxfp4-pack-quantized"):
        return -(-logical_k // 2)
    if fmt == "mxfp6-pack-quantized":
        return -(-logical_k * 3 // 4)
    if fmt == "pack-quantized" and num_bits:
        return -(-logical_k * int(num_bits) // 32)
    return None


def block_structure(value):
    """Normalise ``block_structure`` to a tuple of ints, or None.

    ``QuantizationArgs.block_structure`` is a ``list[int]`` on the wire, and
    upstream also accepts the ``"128x128"`` string spelling, so a hand-written
    or older config can carry either. A list must hold integers already, as
    upstream's ``validate_block_structure`` requires: a float such as ``128.0``
    or ``Infinity`` is refused there, not truncated. That check is
    ``isinstance(v, int)``, which a JSON ``true`` also satisfies, so a bool is
    taken as the integer it is.
    """
    if value is None:
        return None
    if isinstance(value, str):
        parts = value.lower().split("x")
        try:
            return tuple(int(p) for p in parts)
        except ValueError:
            return None
    if not isinstance(value, (list, tuple)):
        return None
    if not all(isinstance(v, int) for v in value):
        return None
    return tuple(int(v) for v in value) or None


def expected_scale_shapes(weights: dict, observed_shape):
    """The scale shape upstream would register for this weight.

    Mirrors the strategy ladder in
    ``compressed_tensors.quantization.lifecycle.initialize``, **including its
    dimension indices**: ``[-2]`` for channel, ``[-1]`` for group,
    ``block_structure[-2]``/``[-1]`` for block and ``[-3]`` for attn_head. A
    test cross-checks this against upstream's own
    ``initialize_module_for_quantization`` on a live module.

    Returns a list of accepted shapes, or :data:`NO_SCALE_EXPECTED`, or
    :data:`UNKNOWN_EXPECTATION`. The last is the important one: it means "this
    function cannot form an expectation", and a caller must record a *skip*
    rather than fall through to a pass.
    """
    strategy = str(weights.get("strategy") or "").lower()
    dynamic = weights.get("dynamic", False)

    # Fully dynamic quantization registers no scale or zero point at all, so
    # finding none is correct.
    if dynamic is True:
        return NO_SCALE_EXPECTED

    shape = tuple(observed_shape or ())

    if strategy == "tensor":
        return [(1,)]

    if strategy == "token":
        # Upstream raises "Cannot perform static token quantization", so a
        # stored weight scale under this strategy has no upstream definition to
        # compare against.
        return UNKNOWN_EXPECTATION

    if strategy == "channel":
        if len(shape) < 2:
            return UNKNOWN_EXPECTATION
        return [(shape[-2], 1)]

    if strategy in ("group", "tensor_group"):
        group_size = weights.get("group_size")
        if not group_size or len(shape) < 1:
            return UNKNOWN_EXPECTATION
        # `strategy_cdiv` rounds up and only warns on a remainder, so a K that
        # is not a multiple of the group size is legal and yields a partial
        # final group.
        num_groups = math.ceil(shape[-1] / int(group_size))
        return [(*shape[:-1], num_groups)]

    if strategy == "block":
        block = block_structure(weights.get("block_structure"))
        if not block or len(block) < 2 or len(shape) < 2:
            return UNKNOWN_EXPECTATION
        if block[-2] <= 0 or block[-1] <= 0:
            return UNKNOWN_EXPECTATION
        return [
            (
                math.ceil(shape[-2] / block[-2]),
                math.ceil(shape[-1] / block[-1]),
            )
        ]

    if strategy == "attn_head":
        # Upstream documents the observed shape as
        # (batch_size, num_attention_heads, seq_len, head_dim).
        if len(shape) < 3:
            return UNKNOWN_EXPECTATION
        return [(shape[-3], 1, 1)]

    # An unrecognised strategy, including any added upstream later, cannot be
    # checked here and must surface as a skip rather than a pass.
    return UNKNOWN_EXPECTATION


def shapes_equivalent(got, want) -> bool:
    """Whether a stored qparam shape matches an expected one.

    Exact match, plus one tolerance: a per-tensor value stored as ``()`` where
    ``(1,)`` is expected, or the reverse. That is the only spelling difference
    vLLM's parameter loaders accept -- ``BasevLLMParameter._is_1d_and_scalar``
    lets a 0-d tensor load into a one-element 1-D parameter, and
    ``PerTensorScaleParameter._load_into_shard_id`` takes either -- while the
    column- and row-parallel loaders assert an exact shape, so a squeezed grid
    such as ``(N,)`` for ``(N, 1)`` does not load.
    """
    got, want = tuple(got), tuple(want)
    return got == want or {got, want} <= {(), (1,)}


def stored_shapes(per_projection, logical_shape, module_leaf: str = ""):
    """Apply a per-weight shape rule to a module as its checkpoint stores it.

    ``per_projection`` maps one 2-D weight shape to a list of accepted qparam
    shapes or to one of the two sentinels, as :func:`expected_scale_shapes`
    does. A rank-2 weight is upstream's own case and is passed straight
    through.

    A rank-3 weight is never initialized by upstream -- the module types
    ``initialize_module_for_quantization`` quantizes, ``Linear`` and
    ``Embedding``, carry 2-D weights -- and the one rank-3 layout
    compressed-tensors writes is ``MoEExpertPacker``'s, whose ``process``
    applies ``torch.stack`` over the experts and then, for a fused gate/up
    pair, ``torch.cat`` of the two projections along dim 1, to every tensor of
    a module, its qparams included. So the expectation is the per-expert one
    with the expert count prepended and, when fused, its first dimension
    doubled. A :data:`FUSED_EXPERT_LEAF` module may also be a plain stack of
    experts that were already fused before packing, so both readings are
    accepted for it.
    Any other rank has no upstream producer and yields
    :data:`UNKNOWN_EXPECTATION`.
    """
    shape = tuple(logical_shape or ())
    if len(shape) == 2:
        return per_projection(shape)
    if len(shape) != 3:
        return UNKNOWN_EXPECTATION
    experts, rows, cols = shape
    plain = per_projection((rows, cols))
    if not isinstance(plain, list):
        return plain
    out = [(experts, *s) for s in plain]
    if module_leaf == FUSED_EXPERT_LEAF and rows and rows % 2 == 0:
        fused = per_projection((rows // 2, cols))
        if isinstance(fused, list):
            out += [(experts, 2 * s[0], *s[1:]) for s in fused if s]
    return list(dict.fromkeys(out))


def qparam_leaves(base: str, args) -> tuple:
    """The quantization parameters a compressed checkpoint stores for ``base``.

    ``args`` is one QuantizationArgs block with upstream's defaults applied
    (see ``_config.resolve_args``), and ``base`` is the prefix
    ``initialize_qparams`` registers under: ``input``, ``output``, ``k`` or
    ``v``. Mirrors that function's ladder: nothing when ``dynamic`` is True; a
    ``<base>_global_scale`` for the tensor_group strategy, registered before
    the ``dynamic == "local"`` early return; otherwise a ``<base>_scale``.

    A zero point is registered whenever ``force_zero_point`` is set, and
    compression drops it again for a symmetric scheme
    (``BaseCompressor._remove_symmetric_zp``); the kv-cache path initialises
    with ``force_zero_point=False``. Either way a stored zero point is
    required exactly when the arguments are asymmetric.
    """
    if not args:
        return ()
    dynamic = args.get("dynamic", False)
    if dynamic is True:
        return ()
    leaves = []
    if args.get("strategy") == "tensor_group":
        leaves.append(f"{base}_global_scale")
    if dynamic == "local":
        return tuple(leaves)
    leaves.append(f"{base}_scale")
    if args.get("symmetric", True) is False:
        leaves.append(f"{base}_zero_point")
    return tuple(leaves)


# Other 8-bit float encodings. A loader that allocates an F8_E4M3 parameter
# converts one into it value by value, so whether the stored values survive
# depends on their range, which a header does not record.
_OTHER_FP8 = frozenset({"F8_E5M2", "F8_E4M3FNUZ", "F8_E5M2FNUZ"})

# The float dtypes a model's own weights come in.
_FLOAT_PAYLOADS = frozenset({"BF16", "F16", "F32", "F64"})


def _pytorch_dtype_tag(args):
    """The safetensors tag of ``QuantizationArgs.pytorch_dtype()``, or None
    where that method raises (a float other than 8 bits, an unknown type)."""
    if not args:
        return None
    qtype = str(args.get("type") or "").lower()
    bits = args.get("num_bits")
    if not isinstance(bits, int) or isinstance(bits, bool):
        return None
    if qtype == "float":
        return "F8_E4M3" if bits == 8 else None
    if qtype == "int":
        return "I8" if bits <= 8 else "I16" if bits <= 16 else "I32"
    return None


def payload_dtype_rule(fmt, weights):
    """The dtype ``fmt``'s compressor stores a quantized payload in.

    Returns ``(leaf, accepted, undecided, source)``, or None for a format with
    no rule here. ``undecided`` holds dtypes that differ from what the
    compressor writes but that a loader may still read correctly, so a payload
    in one of them is neither a pass nor a failure. ``weights`` is the
    resolved weights block.

    * the naive family -- ``int-quantized``, ``float-quantized``,
      ``naive-quantized`` and ``mxfp8-quantized``, whose compressor extends
      ``NaiveQuantizationCompressor`` -- quantizes to
      ``QuantizationArgs.pytorch_dtype()``: F8_E4M3 for an 8-bit float, I8 /
      I16 / I32 for an int of up to 8 / 16 / more bits.
    * ``pack-quantized`` writes ``pack_to_int32``'s int32 words.
    * ``nvfp4-``, ``mxfp4-`` and ``mxfp6-pack-quantized`` write the uint8 of
      ``quantize_and_pack_fp4`` / ``pack_fp6_to_uint8``.
    * ``dense``: ``DenseCompressor.compress`` returns the state dict unchanged,
      so the weight is in the model's own float dtype.
    """
    fmt = (fmt or "").lower()
    if fmt == "pack-quantized":
        return "weight_packed", frozenset({"I32"}), frozenset(), "pack_to_int32"
    if fmt in ("nvfp4-pack-quantized", "mxfp4-pack-quantized"):
        return "weight_packed", frozenset({"U8"}), frozenset(), "quantize_and_pack_fp4"
    if fmt == "mxfp6-pack-quantized":
        return "weight_packed", frozenset({"U8"}), frozenset(), "pack_fp6_to_uint8"
    if fmt in (
        "int-quantized",
        "float-quantized",
        "naive-quantized",
        "mxfp8-quantized",
    ):
        tag = _pytorch_dtype_tag(weights)
        if tag is None:
            return None
        undecided = _OTHER_FP8 if tag == "F8_E4M3" else frozenset()
        return "weight", frozenset({tag}), undecided, "QuantizationArgs.pytorch_dtype"
    if fmt == "dense":
        return "weight", _FLOAT_PAYLOADS, frozenset(), "DenseCompressor.compress"
    return None


def geometry_label(weights: dict) -> str:
    """Short human label for the declared weight geometry."""
    strategy = str(weights.get("strategy") or "?").lower()
    block = block_structure(weights.get("block_structure"))
    if block:
        return f"block/{'x'.join(str(b) for b in block)}"
    group = weights.get("group_size")
    # Only the group strategies have a group size; compressed-tensors keeps
    # the -1 channel spelling verbatim, which is not a size.
    if strategy in ("group", "tensor_group") and isinstance(group, int) and group > 0:
        return f"{strategy}/{group}"
    return strategy
