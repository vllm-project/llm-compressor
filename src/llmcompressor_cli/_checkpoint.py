# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Header-only reading of a safetensors checkpoint directory.

A safetensors file begins with an 8-byte little-endian length followed by that
many bytes of JSON, which names every tensor with its dtype, shape and byte
range. So every structural fact about a checkpoint -- what tensors exist, how
big they are, whether the declared bytes match the declared shape -- is one
short read per shard away, with no tensor data touched and no torch import.

That is what lets ``llmcompressor validate`` and ``llmcompressor report``
work on a checkpoint far larger than memory without reading its payload.

A shard is accepted here only if the ``safetensors`` library itself would
open it: a header its JSON parser accepts, and integer offsets that cover the
data section contiguously from zero, with no gap, overlap or trailing byte. A
shard that passed a looser reading but that a loader then refused would be
exactly the false pass this CLI exists to prevent.
"""

import json
import math
import struct
from dataclasses import dataclass, field
from pathlib import Path, PurePath

from ._formats import PAYLOAD_LEAVES, SCALE_LEAVES, SHAPE_LEAF, is_qparam_name

__all__ = [
    "DTYPE_BITS",
    "DTYPE_BYTES",
    "SIGNED_INT_DTYPES",
    "TensorRef",
    "ModuleView",
    "CheckpointError",
    "read_header",
    "index_shard",
    "group_by_module",
    "load_config",
    "find_quantization_config",
    "find_index_path",
    "read_index",
    "find_shards",
    "read_int_tensor",
]

# Bits per element for every dtype tag the safetensors format defines. Sizes
# are in bits because the sub-byte formats (F4, F6_*) pack elements across
# byte boundaries; safetensors requires the total to be a whole number of
# bytes.
DTYPE_BITS = {
    "BOOL": 8,
    "F4": 4,
    "F6_E2M3": 6,
    "F6_E3M2": 6,
    "U8": 8,
    "I8": 8,
    "F8_E5M2": 8,
    "F8_E4M3": 8,
    "F8_E8M0": 8,
    "F8_E4M3FNUZ": 8,
    "F8_E5M2FNUZ": 8,
    "I16": 16,
    "U16": 16,
    "F16": 16,
    "BF16": 16,
    "I32": 32,
    "U32": 32,
    "F32": 32,
    "C64": 64,
    "I64": 64,
    "U64": 64,
    "F64": 64,
}

#: Bytes per element, for the dtypes whose elements are whole bytes.
DTYPE_BYTES = {k: v // 8 for k, v in DTYPE_BITS.items() if v % 8 == 0}

# Integer dtypes `read_int_tensor` can decode, with their struct codes. Used
# only for `weight_shape`, which the pack compressor writes with
# `torch.tensor(shape)` and therefore as I64 on every common build.
SIGNED_INT_DTYPES = {"I8": "b", "I16": "h", "I32": "i", "I64": "q"}

# Payload dtypes that are no evidence of quantization: the ones a dense weight
# is stored in (the 16-bit and wider floats, complex included), and BOOL,
# which no compressor writes.
_NOT_QUANTIZED_PAYLOAD_DTYPES = ("BF16", "F16", "F32", "F64", "C64", "BOOL")

# The module-name suffix `match_quantizable_tensors` skips by default.
_NORM_SUFFIX = "norm"

# The largest header the safetensors library accepts (its MAX_HEADER_SIZE).
_MAX_HEADER_BYTES = 100_000_000

# safetensors declares every shape dimension and offset a Rust `usize`, so on
# the 64-bit hosts that serve models a value must lie below 2**64.
_USIZE_LIMIT = 2**64

# The deepest nesting the safetensors library's JSON parser (serde_json, with
# its default recursion limit) accepts in a header, counting the outer object
# as one. Nesting one level deeper is refused.
_MAX_HEADER_DEPTH = 127

# The smallest integer that rounds to infinity as a double. serde_json reads
# an integer too wide for 64 bits as a double and refuses one out of range.
# Its conversion is approximate, so it also refuses some integers just below
# this bound, and some decimals that round to the largest double.
_DOUBLE_OVERFLOW_INT = 2**1024 - 2**970

# The fields of safetensors' ``TensorInfo``. serde refuses a struct field
# given twice in one object, where Python's ``json`` keeps the last value.
_TENSOR_INFO_FIELDS = frozenset({"dtype", "shape", "data_offsets"})


class CheckpointError(Exception):
    """The checkpoint itself is malformed, or unreadable for a reason that is
    about this directory rather than about the local environment.

    A file the invoking user may not read is the second kind, so a
    :class:`PermissionError` is never converted into this exception.
    """


def _is_index(value) -> bool:
    # bool is an int subclass, and a JSON `true` is not an offset.
    return (
        isinstance(value, int)
        and not isinstance(value, bool)
        and 0 <= value < _USIZE_LIMIT
    )


def _reject_constant(token):
    raise ValueError(f"{token} is not a JSON value")


def _finite_float(text):
    value = float(text)
    if math.isinf(value):
        raise ValueError(f"{text} is out of range for a double")
    return value


def _serde_int(text):
    # serde_json reads the token -0 as the float -0.0, not as an integer, so
    # safetensors refuses it as a shape dimension or an offset.
    return -0.0 if text == "-0" else int(text)


def _well_formed_entry(spec) -> bool:
    """Whether ``spec`` deserializes as safetensors' ``TensorInfo``: an
    object holding a dtype string, a shape of integers in ``[0, 2**64)`` and
    exactly two such offsets. The tag itself is not judged here, because the
    installed safetensors may know more tags than :data:`DTYPE_BITS`."""
    if not isinstance(spec, dict):
        return False
    shape, offsets = spec.get("shape"), spec.get("data_offsets")
    return (
        isinstance(spec.get("dtype"), str)
        and isinstance(shape, list)
        and all(_is_index(d) for d in shape)
        and isinstance(offsets, list)
        and len(offsets) == 2
        and all(_is_index(o) for o in offsets)
    )


def _duplicate_refusal(header, repeats) -> str:
    """The first reason safetensors refuses a key repeated in one object, or
    "". ``repeats`` holds ``(object, pairs)`` for every parsed object whose
    ``pairs`` repeat a key; Python keeps the last value of each.

    safetensors deserializes the header with serde into ``__metadata__`` plus
    a map of ``TensorInfo``. A struct field given twice is refused:
    ``__metadata__`` in the top-level object, or a ``TensorInfo`` field in a
    tensor entry. A repeated tensor name is accepted with the last entry
    winning, as here, but serde deserializes every copy, so an earlier copy
    that is not a well-formed entry is refused too. A repeated key anywhere
    else -- inside ``__metadata__``, or in a field serde ignores -- is
    accepted.
    """
    if not repeats:
        return ""
    top = next((pairs for obj, pairs in repeats if obj is header), ())
    entries = {id(v) for k, v in header.items() if k != "__metadata__"}
    entries.update(id(v) for k, v in top if k != "__metadata__")
    for obj, pairs in repeats:
        seen: set = set()
        repeated: set = set()
        for key, _ in pairs:
            (repeated if key in seen else seen).add(key)
        if obj is header:
            if "__metadata__" in repeated:
                return "the key '__metadata__' appears twice"
            # The last copy is the one kept, which index_shard checks itself.
            for key, value in pairs:
                if key in repeated and value is not obj[key]:
                    if not _well_formed_entry(value):
                        return f"an earlier entry for {key!r} is not a tensor entry"
        elif id(obj) in entries and repeated & _TENSOR_INFO_FIELDS:
            field = sorted(repeated & _TENSOR_INFO_FIELDS)[0]
            return f"a tensor entry gives {field!r} twice"
    return ""


def _serde_refusal(header, repeats=()) -> str:
    """The first reason the safetensors library refuses this parsed header
    that Python's ``json`` let through, or "".

    Three remain once parsing has succeeded: a ``\\uD800``-style escape that
    is not half of a surrogate pair, which Python decodes to a lone surrogate
    and serde_json refuses; an integer beyond the range of a double; and
    nesting deeper than :data:`_MAX_HEADER_DEPTH`. serde_json parses every
    value of a repeated key, so for an object in ``repeats`` (see
    :func:`_duplicate_refusal`) the values Python dropped are walked too.
    Walked iteratively, so a deep header cannot exhaust the Python stack here.
    """
    pairs_of = {id(obj): pairs for obj, pairs in repeats}
    stack = [(header, 1)]
    while stack:
        value, depth = stack.pop()
        if isinstance(value, str):
            try:
                value.encode("utf-8")
            except UnicodeEncodeError:
                return f"the string {value!r} holds a lone surrogate escape"
        elif isinstance(value, int):
            if abs(value) >= _DOUBLE_OVERFLOW_INT:
                return "an integer out of range for a double"
        elif isinstance(value, (dict, list)):
            if depth > _MAX_HEADER_DEPTH:
                return f"nesting deeper than {_MAX_HEADER_DEPTH} levels"
            if isinstance(value, dict):
                pairs = pairs_of.get(id(value)) if pairs_of else None
                if pairs is None:
                    stack.extend((k, depth) for k in value)
                    stack.extend((v, depth + 1) for v in value.values())
                else:
                    stack.extend((k, depth) for k, _ in pairs)
                    stack.extend((v, depth + 1) for _, v in pairs)
            else:
                stack.extend((v, depth + 1) for v in value)
    return ""


def _parse_header_json(name: str, blob: bytes) -> dict:
    """Parse a header as strictly as the safetensors library does.

    Python's ``json`` accepts more than serde_json, which is what safetensors
    parses with: it guesses UTF-16 and UTF-32 from the bytes, and it accepts
    ``NaN``/``Infinity``, numbers beyond the range of a double, lone surrogate
    escapes and very deep nesting; it reads ``-0`` as an integer, and it
    keeps the last value of a repeated key (see :func:`_duplicate_refusal`).
    A header using any of those would pass a lenient reading while the
    safetensors library, and so every loader that opens shards through it,
    refuses the shard. A UTF-8 byte order mark needs no rule of its own:
    ``json.loads`` refuses a ``str`` that begins with one.
    """
    try:
        text = blob.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise CheckpointError(f"{name}: header is not valid UTF-8 ({exc})") from exc
    repeats = []

    def build(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            repeats.append((obj, pairs))
        return obj

    try:
        header = json.loads(
            text,
            object_pairs_hook=build,
            parse_constant=_reject_constant,
            parse_float=_finite_float,
            # Only a header holding the characters -0 can hold the token, so
            # every other one keeps the parser's built-in integer conversion.
            parse_int=_serde_int if "-0" in text else int,
        )
    except (ValueError, RecursionError) as exc:
        # JSONDecodeError is a ValueError, as are the hooks' refusals and the
        # interpreter's limit on integer digits.
        raise CheckpointError(
            f"{name}: header is not valid JSON ({type(exc).__name__}: {exc})"
        ) from exc
    if not isinstance(header, dict):
        raise CheckpointError(f"{name}: header is not a JSON object")
    reason = _duplicate_refusal(header, repeats) or _serde_refusal(header, repeats)
    if reason:
        raise CheckpointError(
            f"{name}: header is JSON the safetensors library refuses: {reason}"
        )
    return header


@dataclass(frozen=True)
class TensorRef:
    """One tensor, as named by a shard header. No data is read.

    :param shard: the shard's path relative to the checkpoint root, which is
        how ``weight_map`` names it.
    :param offset: absolute byte offset of the tensor data within the shard,
        so a caller can read it without parsing the header again.
    """

    name: str
    shard: str
    dtype: str
    shape: tuple
    nbytes: int
    offset: int = 0

    @property
    def module(self) -> str:
        """``model.layers.0.mlp.down_proj`` for ``....down_proj.weight``."""
        return self.name.rsplit(".", 1)[0] if "." in self.name else ""

    @property
    def leaf(self) -> str:
        """``weight_scale`` for ``....down_proj.weight_scale``."""
        return self.name.rsplit(".", 1)[-1]

    @property
    def is_qparam(self) -> bool:
        return is_qparam_name(self.leaf)

    @property
    def dtype_known(self) -> bool:
        return self.dtype in DTYPE_BITS

    @property
    def expected_nbytes(self):
        """Bytes this shape and dtype imply; None for an unknown dtype, -1 when
        the element count does not fill a whole number of bytes.

        Shapes are validated when the header is read, so every dimension here
        is a non-negative integer.
        """
        bits = DTYPE_BITS.get(self.dtype)
        if bits is None:
            return None
        count = 1
        for dim in self.shape:
            count *= dim
        total_bits = count * bits
        return total_bits // 8 if total_bits % 8 == 0 else -1


@dataclass
class ModuleView:
    """Every tensor that shares one module prefix, keyed by leaf name."""

    name: str
    tensors: dict = field(default_factory=dict)

    @property
    def payload(self):
        for leaf in PAYLOAD_LEAVES:
            if leaf in self.tensors:
                return self.tensors[leaf]
        return None

    @property
    def scale(self):
        for leaf in SCALE_LEAVES:
            if leaf in self.tensors:
                return self.tensors[leaf]
        return None

    @property
    def shape_tensor(self):
        """``weight_shape``, the authoritative pre-packing shape, if present."""
        return self.tensors.get(SHAPE_LEAF)

    @property
    def is_packed(self) -> bool:
        return "weight_packed" in self.tensors

    @property
    def is_quantized(self) -> bool:
        return self.payload is not None and self.scale is not None

    @property
    def has_quantized_layout(self) -> bool:
        """Whether this module carries tensors only a quantized module has.

        Used to catch a module that lost its scale, which would otherwise read
        as a dense weight. Evidence is a packed payload, ``weight_shape``, any
        weight quantization parameter, or a payload in one of the table's
        integer, byte or sub-16-bit float dtypes: that is what a compressor
        writes, never a dense model. A tag missing from the table is no
        evidence either way.
        """
        if self.is_packed or SHAPE_LEAF in self.tensors:
            return True
        if any(
            leaf.startswith("weight_") and is_qparam_name(leaf) for leaf in self.tensors
        ):
            return True
        payload = self.payload
        return (
            payload is not None
            and payload.dtype in DTYPE_BITS
            and payload.dtype not in _NOT_QUANTIZED_PAYLOAD_DTYPES
        )

    @property
    def is_weight_bearing(self) -> bool:
        """Whether this module looks like something that could be quantized.

        A 2-D ``weight`` is the shape a Linear carries, so anything non-2-D
        could not be targeted even in principle. Norms are excluded by name,
        whatever their rank: ``compressed_tensors.utils.match``'s
        ``match_quantizable_tensors`` by default skips every module whose name
        ends in ``norm``, which is how ``model_free_ptq`` leaves a 2-D qk-norm
        (Cohere's ``q_norm``, shaped heads x head_dim) dense under a target
        that matches its name.
        """
        if self.name.endswith(_NORM_SUFFIX):
            return False
        payload = self.payload
        return payload is not None and len(payload.shape) == 2


def read_header(path) -> tuple:
    """Return ``(header_dict, metadata_dict, data_start)`` for a safetensors file.

    ``header_dict`` excludes the ``__metadata__`` key, so every remaining entry
    is a tensor. ``data_start`` is the byte offset at which the tensor data
    begins, which is what makes a tensor's relative ``data_offsets`` absolute.
    """
    path = Path(path)
    try:
        with open(path, "rb") as handle:
            raw_len = handle.read(8)
            if len(raw_len) != 8:
                raise CheckpointError(
                    f"{path.name}: truncated before the header length"
                )
            (length,) = struct.unpack("<Q", raw_len)
            if length == 0:
                raise CheckpointError(f"{path.name}: declares a zero-length header")
            if length > _MAX_HEADER_BYTES:
                raise CheckpointError(
                    f"{path.name}: declares a {length} byte header, over the "
                    f"{_MAX_HEADER_BYTES} byte limit safetensors enforces; the "
                    "8-byte length prefix is probably not a safetensors header"
                )
            blob = handle.read(length)
    except PermissionError:
        raise
    except OSError as exc:
        raise CheckpointError(
            f"{path}: cannot be read ({exc.strerror or exc})"
        ) from exc
    if len(blob) != length:
        raise CheckpointError(
            f"{path.name}: header truncated ({len(blob)} of {length} bytes)"
        )
    header = _parse_header_json(path.name, blob)
    metadata = header.pop("__metadata__", None)
    if metadata is None:
        metadata = {}
    elif not (
        isinstance(metadata, dict)
        and all(isinstance(k, str) and isinstance(v, str) for k, v in metadata.items())
    ):
        raise CheckpointError(
            f"{path.name}: __metadata__ must map strings to strings, as "
            "safetensors requires"
        )
    return header, metadata, 8 + length


def index_shard(path, root=None) -> list:
    """Every tensor in one shard, as :class:`TensorRef` objects.

    Raises :class:`CheckpointError` for anything the safetensors library would
    refuse: an offset or dimension that is not an integer in ``[0, 2**64)``, a
    shape whose running element count passes 2**64 (safetensors multiplies
    the dimensions in order with overflow checking, so ``[2**63, 4, 0]`` is
    refused even though it holds no element), a gap, an overlap, or a data
    section that does not end exactly at the end of the file. The last of
    these also catches a shard truncated after its header, which reads as
    perfectly well-formed to a header-only reader while its data is simply
    absent.
    """
    path = Path(path)
    header, _, data_start = read_header(path)
    if root is None:
        shard = path.name
    else:
        try:
            shard = path.relative_to(root).as_posix()
        except ValueError:
            # Not under root: find_shards never returns such a path, and a
            # direct caller's keeps its own spelling.
            shard = path.as_posix()
    entries = []
    for name, spec in header.items():
        if not isinstance(spec, dict):
            raise CheckpointError(f"{path.name}: entry {name!r} is not an object")
        offsets = spec.get("data_offsets")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or not all(_is_index(o) for o in offsets)
            or offsets[1] < offsets[0]
        ):
            raise CheckpointError(
                f"{path.name}: {name!r} has data_offsets {offsets!r}; safetensors "
                "requires two integers in [0, 2**64), the second not below the "
                "first"
            )
        shape = spec.get("shape")
        if not isinstance(shape, list) or not all(_is_index(d) for d in shape):
            raise CheckpointError(
                f"{path.name}: {name!r} has shape {shape!r}; safetensors requires "
                "a list of integers in [0, 2**64)"
            )
        count = 1
        for dim in shape:
            count *= dim
            if count >= _USIZE_LIMIT:
                raise CheckpointError(
                    f"{path.name}: {name!r} has shape {shape!r}, whose element "
                    "count overflows 64 bits while safetensors multiplies it out"
                )
        dtype = spec.get("dtype")
        if not isinstance(dtype, str):
            raise CheckpointError(f"{path.name}: {name!r} has no dtype string")
        entries.append((offsets[0], offsets[1], name, dtype, tuple(shape)))

    # Coverage, as safetensors checks it: sorted by start, each tensor begins
    # where the previous one ended, starting at zero.
    entries.sort(key=lambda e: (e[0], e[1]))
    cursor = 0
    for begin, end, name, _, _ in entries:
        if begin != cursor:
            kind = "gap before" if begin > cursor else "overlap at"
            raise CheckpointError(
                f"{path.name}: {kind} {name!r} (data_offsets start {begin}, the "
                f"previous tensor ends at {cursor}); safetensors refuses a shard "
                "whose tensors do not tile the data section"
            )
        cursor = end

    try:
        actual = path.stat().st_size
    except PermissionError:
        raise
    except OSError as exc:
        raise CheckpointError(f"{path}: cannot stat ({exc.strerror or exc})") from exc
    needed = data_start + cursor
    if actual < needed:
        raise CheckpointError(
            f"{path.name}: truncated -- the header promises {needed} bytes "
            f"({data_start} of header plus {cursor} of tensor data) but the file "
            f"is {actual} bytes, {needed - actual} short"
        )
    if actual > needed:
        raise CheckpointError(
            f"{path.name}: {actual - needed} trailing byte(s) after the last "
            "tensor; safetensors refuses a file its tensors do not fully cover"
        )

    return [
        TensorRef(
            name=name,
            shard=shard,
            dtype=dtype,
            shape=shape,
            nbytes=end - begin,
            offset=data_start + begin,
        )
        for begin, end, name, dtype, shape in entries
    ]


def read_int_tensor(root, ref: TensorRef):
    """Decode a small signed-integer tensor's values, or None.

    Used only for ``weight_shape``. Reads at the offset recorded when the
    header was parsed, so no header is parsed twice. Returns None rather than
    raising when the dtype is not a readable integer, because the caller
    always has a (lossier) fallback.
    """
    code = SIGNED_INT_DTYPES.get(ref.dtype)
    if code is None or ref.nbytes <= 0 or ref.nbytes > 4096:
        return None
    try:
        with open(Path(root) / ref.shard, "rb") as handle:
            handle.seek(ref.offset)
            blob = handle.read(ref.nbytes)
        width = DTYPE_BYTES[ref.dtype]
        count = len(blob) // width
        return tuple(struct.unpack_from(f"<{count}{code}", blob, 0))
    except Exception:
        return None


def group_by_module(refs) -> dict:
    """Group refs by module prefix. Tensors with no prefix are dropped."""
    modules: dict = {}
    for ref in refs:
        if not ref.module:
            continue
        view = modules.get(ref.module)
        if view is None:
            view = modules[ref.module] = ModuleView(name=ref.module)
        view.tensors[ref.leaf] = ref
    return modules


def load_config(root) -> dict:
    """Parse ``config.json``, raising :class:`CheckpointError` if unusable."""
    path = Path(root) / "config.json"
    if not path.is_file():
        raise CheckpointError(f"{root}: no config.json")
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise CheckpointError(f"{path}: not valid UTF-8 ({exc})") from exc
    except OSError as exc:
        raise CheckpointError(
            f"{path}: cannot be read ({exc.strerror or exc})"
        ) from exc
    try:
        config = json.loads(text)
    except (ValueError, RecursionError) as exc:
        # JSONDecodeError is a ValueError, as is the interpreter's limit on
        # integer digits; deep nesting exhausts the parser's recursion.
        raise CheckpointError(
            f"{path}: not valid JSON ({type(exc).__name__}: {exc})"
        ) from exc
    if not isinstance(config, dict):
        raise CheckpointError(f"{path}: not a JSON object")
    return config


def find_quantization_config(config: dict):
    """Return ``(quantization_config, key)``, or ``(None, None)``.

    Looks where compressed-tensors' ``get_quantization_config`` does: the
    top-level ``quantization_config``, the legacy ``compression_config``, and
    a nested ``text_config.quantization_config`` for multimodal models.
    """
    for key in ("quantization_config", "compression_config"):
        value = config.get(key)
        if value is not None:
            return value, key
    text_config = config.get("text_config")
    if isinstance(text_config, dict) and text_config.get("quantization_config"):
        return text_config["quantization_config"], "text_config.quantization_config"
    return None, None


# The index name transformers writes and reads. Preferred when present, because
# a Mistral-style repository can carry a second, consolidated index beside it.
_STANDARD_INDEX = "model.safetensors.index.json"
_STANDARD_SINGLE = "model.safetensors"


def find_index_path(root):
    """The safetensors weight index, under any of its spellings, or None.

    Follows ``compressed_tensors.utils.safetensors_load.find_safetensors_index_file``:
    the standard ``model.safetensors.index.json`` first, then any file ending
    ``.safetensors.index.json`` -- that function's own comment names
    ``consolidated.safetensors.index.json`` as a real case. Ties are broken in
    sorted order, so the choice is deterministic.
    """
    root = Path(root)
    if (root / _STANDARD_INDEX).is_file():
        return root / _STANDARD_INDEX
    try:
        names = sorted(p.name for p in root.iterdir() if p.is_file())
    except OSError:
        return None
    for name in names:
        if name.endswith(".safetensors.index.json"):
            return root / name
    return None


def read_index(root):
    """Parse the weight index. Returns ``(index_dict, path)``, or
    ``(None, None)`` when there is none."""
    path = find_index_path(root)
    if path is None:
        return None, None
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise CheckpointError(f"{path}: not valid UTF-8 ({exc})") from exc
    except PermissionError:
        raise
    except OSError as exc:
        raise CheckpointError(
            f"{path}: cannot be read ({exc.strerror or exc})"
        ) from exc
    try:
        index = json.loads(text)
    except (ValueError, RecursionError) as exc:
        raise CheckpointError(
            f"{path}: not valid JSON ({type(exc).__name__}: {exc})"
        ) from exc
    if not isinstance(index, dict):
        raise CheckpointError(f"{path}: not a JSON object")
    if not isinstance(index.get("weight_map"), dict):
        raise CheckpointError(f"{path}: has no weight_map object")
    if index.get("metadata") is not None and not isinstance(index["metadata"], dict):
        raise CheckpointError(f"{path}: metadata is not an object")
    return index, path


def _outside_root(name: str) -> bool:
    """Whether a ``weight_map`` file name leads out of the checkpoint directory.

    The rule of transformers' ``_check_shard_filenames_stay_in_model_dir``,
    which ``get_checkpoint_shard_files`` applies before loading anything: an
    absolute name, or any ``..`` component. Judged on the name alone, never by
    resolving symlinks, because a Hugging Face cache snapshot holds every
    shard as a symlink into a sibling ``blobs`` directory and that checkpoint
    is whole.
    """
    path = PurePath(name)
    return bool(path.anchor) or ".." in path.parts


def find_shards(root, index=None) -> tuple:
    """Return ``(shard_paths, source, missing, unreferenced, outside)``.

    With an index, its ``weight_map`` decides which files are shards, exactly
    as a loader decides: ``missing`` lists the files it names that do not
    exist, and any other ``*.safetensors`` file in the directory -- a
    consolidated copy, a LoRA adapter, a backup -- is ``unreferenced`` and
    never counted. ``outside`` lists the names that lead out of the directory
    (see :func:`_outside_root`); they are neither read nor counted as missing,
    because whatever they point at is not part of this checkpoint. Values that
    are not strings name no file and are left to the caller to report.
    Without an index, a loader reads ``model.safetensors``; only when that
    file is absent are the top-level ``*.safetensors`` taken.
    """
    root = Path(root)
    try:
        present = sorted(p for p in root.rglob("*.safetensors") if p.is_file())
    except OSError:
        present = []

    if isinstance(index, dict) and isinstance(index.get("weight_map"), dict):
        named = sorted({v for v in index["weight_map"].values() if isinstance(v, str)})
        outside = [n for n in named if _outside_root(n)]
        inside = [n for n in named if not _outside_root(n)]
        shards = [root / n for n in inside if (root / n).is_file()]
        missing = [n for n in inside if not (root / n).is_file()]
        used = {p.resolve() for p in shards}
        unreferenced = [
            p.relative_to(root).as_posix() for p in present if p.resolve() not in used
        ]
        return shards, "index", missing, unreferenced, outside

    if (root / _STANDARD_SINGLE).is_file():
        others = [
            p.relative_to(root).as_posix()
            for p in present
            if p != root / _STANDARD_SINGLE
        ]
        return [root / _STANDARD_SINGLE], "single", [], others, []
    return [p for p in present if p.parent == root], "glob", [], [], []
