# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""``llmcompressor validate`` -- acceptance-test an emitted checkpoint.

The validators the library runs during a quantization read an *input*: a
config, a scheme, a source shard, a live weight. This verb reads the library's
own output back and asks whether a serving engine could load it as declared.
It reads the shard headers, the quantization parameters and one sample module
-- never the rest of the payload -- so its cost follows the size of the scales,
a few percent of the checkpoint, rather than the size of the model.

Two rules govern every check:

* **A check that cannot run is a skip, never a pass.** Skips are named, counted
  separately and excluded from the pass denominator. Any path that cannot form
  an expectation records a skip with its reason, so a check that compared
  nothing can never read as one that compared everything.
* **A refusal must be a defect in the artifact, not a gap in this tool's
  knowledge.** Exit 3 says "the checkpoint exists and failed validation; do
  not serve it". Where a checkpoint cannot decide a question -- it records
  module names but not module classes, for instance -- the finding is a skip
  or a note, not a failure.
"""

import dataclasses
import json
import os
import struct
import warnings
from dataclasses import dataclass, field
from pathlib import Path

from ._checkpoint import (
    CheckpointError,
    find_shards,
    group_by_module,
    index_shard,
    load_config,
    read_index,
    read_int_tensor,
)
from ._config import first_match as _first_match
from ._config import make_resolver, matcher, parse_quantization_config, resolve_args
from ._formats import (
    FUSED_GROUPS,
    KV_CACHE_PROJECTIONS,
    LEGACY_LAYOUT_FORMATS,
    NO_SCALE_EXPECTED,
    SHAPE_LEAF,
    UNFUSED_BY_ARCHITECTURE,
    UNKNOWN_EXPECTATION,
    expected_scale_shapes,
    geometry_label,
    is_qparam_name,
    known_formats,
    logical_last_dim,
    packed_last_dim,
    payload_dtype_rule,
    qparam_leaves,
    shapes_equivalent,
    stored_shapes,
)
from ._render import c, colour_enabled, human_bytes

__all__ = ["validate", "render", "ValidationResult", "SCHEMA_VERSION"]

SCHEMA_VERSION = 1

OK = "ok"
FAIL = "FAIL"
SKIP = "skip"
NOTE = "note"

# Scale dtypes a compressor legitimately emits. An unfamiliar one is a note
# rather than a failure: the set grows upstream, and refusing a valid dtype
# would be worse than naming it.
_KNOWN_SCALE_DTYPES = (
    "U8",
    "F8_E4M3",
    "F8_E5M2",
    "F8_E8M0",
    "BF16",
    "F16",
    "F32",
    "F64",
)

# How many non-finite coordinates to keep per tensor for the report. The cap is
# applied *inside* the scanner, so a wholly corrupt scale tensor costs a
# counter, not one Python int per element.
_NONFINITE_SAMPLE = 4

# A decompressed sample whose largest magnitude is below this is a zero model
# in all but name -- an E8M0 scale of 0x00 is 2**-127, for instance.
_MIN_PLAUSIBLE_PEAK = 1e-30


@dataclass
class Check:
    name: str
    status: str
    detail: str = ""


@dataclass
class ValidationResult:
    """The structured verdict.

    ``ok`` is the answer. ``checks`` is every check that ran *including* skips
    and notes, so a consumer can distinguish "passed" from "could not be
    checked here". ``problems`` is the per-item defect list, every item
    recorded; only the human rendering truncates it.
    """

    path: str
    format: str = ""
    ok: bool = True
    checks: list = field(default_factory=list)
    problems: list = field(default_factory=list)
    counts: dict = field(default_factory=dict)

    def check(self, cond, name: str, detail: str = "") -> bool:
        """Record a verdict. ``detail`` explains a failure, so it is kept only
        when the check fails."""
        self.checks.append(Check(name, OK if cond else FAIL, "" if cond else detail))
        if not cond:
            self.ok = False
        return bool(cond)

    def skip(self, name: str, detail: str = "") -> None:
        self.checks.append(Check(name, SKIP, detail))

    def note(self, name: str, detail: str = "") -> None:
        self.checks.append(Check(name, NOTE, detail))

    def fail(self, problem: str) -> None:
        """Record a per-item defect. Every caller also records a failing
        ``check`` for the group, so ``ok`` is never False while
        ``summary.failed`` is zero."""
        self.problems.append(problem)
        self.ok = False

    @property
    def passed(self) -> int:
        return sum(1 for x in self.checks if x.status == OK)

    @property
    def failed(self) -> int:
        return sum(1 for x in self.checks if x.status == FAIL)

    @property
    def skipped(self) -> int:
        return sum(1 for x in self.checks if x.status == SKIP)

    @property
    def ran(self) -> int:
        """Checks that produced a verdict. Skips are deliberately excluded."""
        return self.passed + self.failed

    def to_dict(self) -> dict:
        data = dataclasses.asdict(self)
        data["schema_version"] = SCHEMA_VERSION
        data["summary"] = {
            "passed": self.passed,
            "failed": self.failed,
            "skipped": self.skipped,
            "ran": self.ran,
            "problems": len(self.problems),
        }
        return data


# --------------------------------------------------------------------------
# logical weight shape
# --------------------------------------------------------------------------


def _weight_shape_values(root, view):
    """``weight_shape``'s values when it holds one shape for the whole payload.

    ``PackedQuantizationCompressor.compress`` writes ``torch.tensor(shape)``,
    a 1-D tensor with one entry per payload dimension. ``MoEExpertPacker``
    stacks it like every other expert tensor, into ``[E, 2]`` -- or ``[E, 4]``
    for a fused gate/up pair -- which holds one shape per expert and is not a
    shape of the stacked payload, so only the 1-D form is read here. Returns
    None when there is no such tensor or it cannot be decoded.
    """
    ref = view.shape_tensor
    if ref is None or len(ref.shape) != 1:
        return None
    values = read_int_tensor(root, ref)
    if values and all(isinstance(v, int) and v > 0 for v in values):
        return values
    return None


def _logical_shape(root, view, fmt, num_bits):
    """The weight's pre-packing shape, and whether it is exact.

    Prefers the artifact's own ``weight_shape`` tensor, which
    ``PackedQuantizationCompressor`` writes precisely because its packing is
    not invertible, when it is 1-D with one entry per payload dimension. Falls
    back to the per-format factor, which is exact for the nibble and fp6
    packers and an upper bound for ``pack-quantized``.
    """
    payload = view.payload
    if payload is None:
        return None, False

    values = _weight_shape_values(root, view)
    if values is not None and len(values) == len(payload.shape):
        return tuple(values), True

    if not view.is_packed:
        return tuple(payload.shape), True
    if not payload.shape:
        return None, False
    last, exact = logical_last_dim(fmt, payload.shape[-1], num_bits)
    if last is None:
        return None, False
    return (*payload.shape[:-1], last), exact


# --------------------------------------------------------------------------
# non-finite scan
# --------------------------------------------------------------------------

# Bit patterns that mark a non-finite value, per dtype, as
# (element width in bytes, mask): an element is non-finite exactly when
# ``bits & mask == mask``. For every IEEE-style float that mask is the
# exponent field -- all ones is Inf (zero mantissa) or NaN -- so one test
# covers both.
#
#   U8, F8_E8M0  E8M0 scale exponent: the all-ones code is NaN
#   F8_E4M3      S EEEE MMM: exponent and mantissa all ones is the only NaN
#   F8_E5M2      S EEEEE MM
_NONFINITE_BITS = {
    "U8": (1, 0xFF),
    "F8_E8M0": (1, 0xFF),
    "F8_E4M3": (1, 0x7F),
    "F8_E5M2": (1, 0x7C),
    "F16": (2, 0x7C00),
    "BF16": (2, 0x7F80),
    "F32": (4, 0x7F800000),
    "F64": (8, 0x7FF0000000000000),
}

# The dtypes the scan decodes. This set, not the full dtype table, decides
# whether a qparam was examined, so a tensor in any other dtype is reported as
# not scanned rather than counted as clean.
_SCANNABLE_DTYPES = tuple(_NONFINITE_BITS)

_TORCH_UNSET = object()
_torch_module: object = _TORCH_UNSET


def _torch():
    """torch, imported once, or None. A failed import is not retried for
    every tensor."""
    global _torch_module
    if _torch_module is _TORCH_UNSET:
        try:
            import torch

            _torch_module = torch
        except Exception:
            _torch_module = None
    return _torch_module


def _nonfinite_torch(blob: bytes, width: int, mask: int, limit: int):
    """Vectorised scan, zero-copy over ``blob``."""
    import sys

    torch = _torch()
    if torch is None or sys.byteorder != "little":  # safetensors is little-endian
        raise RuntimeError("vectorised scan unavailable")
    view = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[width]
    count = len(blob) // width
    # The tensor only ever reads ``blob``, so torch's warning that the buffer
    # is not writable does not apply. Masks never include the sign bit, so a
    # signed view tests the same bits.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        bits = torch.frombuffer(blob, dtype=view, count=count)
    hit = (bits & mask) == mask
    total = int(hit.sum())
    if not total:
        return [], 0
    return torch.nonzero(hit).flatten()[:limit].tolist(), total


def _nonfinite_python(blob: bytes, width: int, mask: int, limit: int):
    """Pure-Python scan, for an interpreter without torch. Explicitly
    little-endian, as safetensors is, whatever the host."""
    code = {1: "B", 2: "H", 4: "I", 8: "Q"}[width]
    count = len(blob) // width
    sample: list = []
    total = 0
    for index, (bits,) in enumerate(
        struct.iter_unpack(f"<{code}", blob[: count * width])
    ):
        if bits & mask == mask:
            total += 1
            if len(sample) < limit:
                sample.append(index)
    return sample, total


def _nonfinite_indices(blob: bytes, dtype: str, limit: int):
    """Flat indices holding a non-finite encoding, plus the true total.

    Returns ``(sample, total)``: ``sample`` stops at ``limit`` while ``total``
    keeps counting, so the report states the real extent of the damage
    without holding every index in memory.
    """
    spec = _NONFINITE_BITS.get(dtype)
    if spec is None or not blob:
        return [], 0
    width, mask = spec
    try:
        return _nonfinite_torch(blob, width, mask, limit)
    except Exception:
        return _nonfinite_python(blob, width, mask, limit)


def _scan_qparams(res: ValidationResult, root: Path, refs) -> None:
    """Read every quantization-parameter tensor and look for NaN/Inf.

    Membership follows upstream's ``is_quantization_param``
    (``endswith("_scale") or endswith("zero_point")``), deliberately broader
    than the weight: ``input_scale``, ``k_scale``, ``v_scale`` and the global
    scales are quantization parameters too, and a NaN in any of them is fatal
    at serve time. ``weight_shape`` holds a shape and ``weight_packed`` is the
    payload, so neither is scanned.

    The scan runs single-threaded: the tensors are small and many, so fanning
    each one out across every core costs more than it saves on a busy host.
    """
    name = "no non-finite encodings in quantization parameters"
    targets = [r for r in refs if r.is_qparam]
    if not targets:
        res.skip(name, "this checkpoint carries no scale or zero-point tensors")
        return

    unreadable = sorted({r.dtype for r in targets if r.dtype not in _SCANNABLE_DTYPES})
    scannable = [r for r in targets if r.dtype in _SCANNABLE_DTYPES]
    if unreadable:
        res.note(
            "some quantization parameters use a dtype this check cannot decode",
            f"{', '.join(unreadable)} -- "
            f"{len(targets) - len(scannable)} tensor(s) were NOT scanned",
        )
    if not scannable:
        res.skip(name, "no qparam tensor has a dtype this check can decode")
        return

    torch = _torch()
    threads = torch.get_num_threads() if torch is not None else None
    if torch is not None:
        torch.set_num_threads(1)
    scanned_bytes = 0
    damaged = 0
    total_nonfinite = 0
    unscannable: list = []
    try:
        by_shard: dict = {}
        for ref in scannable:
            by_shard.setdefault(ref.shard, []).append(ref)
        for shard, shard_refs in sorted(by_shard.items()):
            try:
                with open(root / shard, "rb") as handle:
                    for ref in sorted(shard_refs, key=lambda r: r.offset):
                        handle.seek(ref.offset)
                        blob = handle.read(ref.nbytes)
                        scanned_bytes += len(blob)
                        sample, total = _nonfinite_indices(
                            blob, ref.dtype, _NONFINITE_SAMPLE
                        )
                        if total:
                            damaged += 1
                            total_nonfinite += total
                            res.fail(
                                f"{ref.name} ({ref.dtype}, {ref.shard}): {total} "
                                f"non-finite value(s), first at flat index {sample}"
                            )
            except PermissionError:
                raise
            except OSError as exc:
                unscannable.append(shard)
                res.fail(
                    f"{shard}: cannot be read to scan quantization parameters "
                    f"({exc.strerror or exc})"
                )
    finally:
        if torch is not None and threads:
            torch.set_num_threads(threads)

    res.check(
        not damaged and not unscannable,
        f"no non-finite encodings in {len(scannable)} qparam tensor(s), "
        f"{human_bytes(scanned_bytes)} scanned",
        (
            f"{total_nonfinite} non-finite value(s) across {damaged} tensor(s)"
            if damaged
            else f"{len(unscannable)} shard(s) could not be read"
        ),
    )


# --------------------------------------------------------------------------
# compressed-tensors' own view of the config
# --------------------------------------------------------------------------


def _schemes_for(parsed, formats):
    """``{gid: (scheme, compressor, fmt)}`` for every group whose format has a
    registered compressed-tensors compressor, or None when compressed-tensors
    cannot be imported.

    The registry is only ever asked for an exact ``CompressionFormat`` value.
    """
    try:
        from compressed_tensors.compressors import BaseCompressor
        from compressed_tensors.quantization import QuantizationScheme
    except Exception:
        return None
    out = {}
    for g in parsed.groups:
        fmt = g.format or parsed.format
        if fmt not in formats or fmt == "mixed-precision":
            continue
        try:
            scheme = QuantizationScheme.model_validate(g.raw)
            compressor = BaseCompressor.get_value_from_registry(fmt)
        except Exception:
            continue
        out[g.gid] = (scheme, compressor, fmt)
    return out


def _not_utf8(path) -> bool:
    """Whether ``path`` has bytes that are not UTF-8.

    The safetensors binding takes a path as a Rust string, so it refuses such
    a path before opening anything -- a fact about where the checkpoint sits,
    not about the checkpoint.
    """
    try:
        os.fsencode(path).decode("utf-8")
    except UnicodeDecodeError:
        return True
    return False


_NOT_UTF8_PATH = (
    "the shard's path is not valid UTF-8, which the safetensors binding "
    "cannot open; rename or move the checkpoint to run this check"
)


def _check_unknown_dtypes(res: ValidationResult, root, refs, unknown) -> None:
    """A dtype tag outside this module's table is either newer than the table
    or not a safetensors dtype at all. The installed ``safetensors`` decides
    which: if it opens the shard, the tag is valid and merely unsized here (a
    note); if it refuses, no loader using it can read the checkpoint (a
    failure). Opening parses the header only and reads no tensor data.

    Where ``safetensors`` does not import, or cannot open a shard for want of
    a dependency of its own, the question is not decided here, so it is a
    skip: a tag that safetensors would refuse must not leave the verdict
    reading as fully checked, nor a missing dependency become a refusal.
    """
    name = "every dtype tag is one the installed safetensors can load"
    tags = ", ".join(sorted(unknown))
    try:
        import safetensors
        from safetensors import safe_open
    except Exception as exc:
        res.skip(
            name,
            f"{tags}: not sized or scanned here, and safetensors is not "
            f"importable to say whether it can load them ({type(exc).__name__}: "
            f"{exc})",
        )
        return
    shards = sorted({r.shard for r in refs if r.dtype in unknown})
    if any(_not_utf8(Path(root) / shard) for shard in shards):
        res.skip(name, f"{tags}: {_NOT_UTF8_PATH}")
        return
    refused, undecided = [], []
    for shard in shards:
        try:
            with safe_open(str(Path(root) / shard), framework="numpy"):
                pass
        except ImportError as exc:
            # With framework="numpy", `safe_open` imports numpy, so an
            # ImportError is a gap in this environment, not a refusal of the
            # tag. Nor is it read as acceptance: that would rest on the order
            # in which `safe_open` parses the header and imports numpy.
            undecided.append(f"{shard}: {type(exc).__name__}: {exc}")
        except Exception as exc:
            refused.append(f"{shard}: {type(exc).__name__}: {exc}")
    for problem in refused:
        res.fail(f"safetensors {safetensors.__version__} cannot open {problem}")
    if refused:
        res.check(
            False,
            name,
            f"{tags}: refused by safetensors {safetensors.__version__}",
        )
    elif undecided:
        res.skip(
            name,
            f"{tags}: not sized or scanned here, and safetensors could not open "
            f"the shard to decide ({undecided[0]})",
        )
    else:
        res.note(
            "some tensors use a dtype this version does not know",
            f"{tags}: accepted by safetensors {safetensors.__version__}, but not "
            "sized or scanned here",
        )


# The QuantizationScheme fields that quantize something.
_QUANTIZING_ARGS = ("weights", "input_activations", "output_activations")

_NOTHING_QUANTIZED = (
    "nothing is quantized: no config group quantizes weights or activations, "
    "and there is no kv_cache_scheme"
)


def _quantizes_nothing(parsed) -> bool:
    """Whether the config declares nothing a loader would quantize: no config
    group carrying weight or activation arguments, and no kv_cache_scheme.

    A REAP or MoNe expert-pruned checkpoint (``config_groups: {}``) and a
    transform-only QuIP or SpinQuant one (no ``config_groups`` at all) are
    both written this way. A group that is not an object -- the preset
    spelling ``{"W4A16": ["Linear"]}``, or a malformed one -- counts as
    quantizing something, so the checks that depend on it still run.
    """
    if parsed.qconfig.get("kv_cache_scheme") is not None:
        return False
    raw_groups = parsed.qconfig.get("config_groups")
    if not raw_groups:
        return True
    if not isinstance(raw_groups, dict):
        return False
    for raw in raw_groups.values():
        if not isinstance(raw, dict):
            return False
        if any(raw.get(key) is not None for key in _QUANTIZING_ARGS):
            return False
    return True


def _relevant_errors(parsed, errors) -> list:
    """Drop the errors pydantic reports for the branch of
    ``config_groups``' union a group could never have been.

    ``QuantizationConfig.config_groups`` is ``dict[str, QuantizationScheme |
    list[str]]``, so a group that fails validation is reported against both
    branches: an object group also collects a ``list_type`` error from the
    ``list[str]`` branch, and a list group a ``model_type`` error from the
    scheme branch. Those say only that the group is not the other shape, and
    would hide what is actually wrong with it.
    """
    raw_groups = parsed.qconfig.get("config_groups")
    raw_groups = raw_groups if isinstance(raw_groups, dict) else {}
    kept = []
    for error in errors:
        loc = tuple(error.get("loc") or ())
        if len(loc) >= 3 and loc[0] == "config_groups" and loc[1] in raw_groups:
            raw = raw_groups[loc[1]]
            list_branch = loc[2] == "list[str]"
            if isinstance(raw, dict) and list_branch:
                continue
            if isinstance(raw, list) and not list_branch:
                continue
        kept.append(error)
    return kept


def _error_path(error) -> str:
    """``config_groups.g.weights.a_field`` for a pydantic error, without the
    union-branch tag pydantic puts after the group name."""
    loc = list(error.get("loc") or ())
    if len(loc) >= 3 and loc[0] == "config_groups":
        del loc[2]
    return ".".join(str(part) for part in loc) or "(top level)"


# QuantizationArgs fields that steer calibration only -- how a scale is
# computed -- and never what is stored or how a loader reads it back.
_CALIBRATION_ONLY_ARGS = ("observer", "observer_kwargs")


def _scheme_key(group, parsed, read_args) -> str:
    """What a loader builds a module from: the group's quantization arguments
    and the format it is stored in, with its targets left out."""
    key = {"format": group.format or parsed.format or None}
    for arg in _QUANTIZING_ARGS:
        raw = group.raw.get(arg)
        key[arg] = None if raw is None else read_args(raw)
    return json.dumps(key, sort_keys=True, default=str)


def _same_scheme(groups, parsed) -> bool:
    """Whether every group in ``groups`` declares one scheme.

    Arguments are compared as compressed-tensors' ``QuantizationArgs`` reads
    them, defaults and the inferred strategy included, so a field spelled out
    in one group and left to its default in another is not a difference. When
    compressed-tensors is not importable, or cannot read one of the groups,
    the arguments are compared as written, with null fields dropped.
    """
    if len(groups) < 2:
        return True

    def as_written(raw):
        if not isinstance(raw, dict):
            return raw
        return {
            k: v
            for k, v in raw.items()
            if v is not None and k not in _CALIBRATION_ONLY_ARGS
        }

    try:
        from compressed_tensors.quantization import QuantizationArgs

        fields = [
            f for f in QuantizationArgs.model_fields if f not in _CALIBRATION_ONLY_ARGS
        ]

        def as_read(raw):
            args = QuantizationArgs.model_validate(raw)
            return {f: getattr(args, f) for f in fields}

        keys = {_scheme_key(g, parsed, as_read) for g in groups}
    except Exception:
        keys = {_scheme_key(g, parsed, as_written) for g in groups}
    return len(keys) == 1


def _holds_no_weight(view) -> bool:
    """Whether every tensor of ``view`` is one a module carries beside its
    weight -- its bias, ``weight_shape`` or a quantization parameter -- so
    that nothing in it could be the weight, in any layout."""
    return all(
        leaf == "bias" or leaf == SHAPE_LEAF or is_qparam_name(leaf)
        for leaf in view.tensors
    )


def _legacy_layouts(parsed) -> list:
    """``(key, format)`` for every declared format naming a legacy layout,
    including ``sparsity_config.format``, where a ``SparsityCompressionConfig``
    names its format."""
    declared = [("format", parsed.format)] + [
        (f"config_groups.{g.gid}.format", g.format) for g in parsed.groups if g.format
    ]
    sparsity = parsed.qconfig.get("sparsity_config")
    if isinstance(sparsity, dict) and isinstance(sparsity.get("format"), str):
        declared.append(("sparsity_config.format", sparsity["format"]))
    return [(key, value) for key, value in declared if value in LEGACY_LAYOUT_FORMATS]


def _config_parses(res: ValidationResult, parsed) -> None:
    """compressed-tensors' own parser must accept the config, since that is
    what loads the checkpoint on the transformers path. A failure made only of
    unknown fields is a note: it is how a checkpoint written by a newer
    compressed-tensors reads to an older one, not a defect in the artifact.

    The parser applies only to a config that has ``config_groups`` or a
    ``kv_cache_scheme``: transformers' ``CompressedTensorsConfig`` hands the
    config to ``QuantizationConfig`` only when one of the two is present, and
    vLLM's ``CompressedTensorsConfig.from_config`` never calls it at all.
    """
    name = "compressed-tensors parses this quantization_config"
    if not (
        parsed.qconfig.get("config_groups") or parsed.qconfig.get("kv_cache_scheme")
    ):
        res.skip(
            name,
            "no config_groups or kv_cache_scheme: transformers hands a config to "
            "compressed-tensors' QuantizationConfig only when one is present",
        )
        return
    try:
        import compressed_tensors
        from compressed_tensors.quantization import QuantizationConfig
    except Exception as exc:
        res.skip(name, f"{type(exc).__name__}: {exc} -- not importable here")
        return
    version = getattr(compressed_tensors, "__version__", "?")
    try:
        QuantizationConfig.model_validate(parsed.qconfig)
    except Exception as exc:
        errors = None
        method = getattr(exc, "errors", None)
        if callable(method):
            try:
                errors = _relevant_errors(parsed, method())
            except Exception:
                errors = None
        if errors and {e.get("type") for e in errors} == {"extra_forbidden"}:
            fields = sorted({_error_path(e) for e in errors})
            res.note(
                f"compressed-tensors {version} does not know some fields of this "
                "quantization_config",
                f"{', '.join(fields)} -- usually a checkpoint written by a newer "
                "release",
            )
            return
        if errors:
            reasons = [f"{_error_path(e)}: {e.get('msg', '')}" for e in errors]
        else:
            reasons = [(str(exc).splitlines() or [type(exc).__name__])[0]]
        res.fail(
            f"compressed-tensors {version} rejects quantization_config: "
            + "; ".join(reasons)
        )
        res.check(False, name, reasons[0][:300])
        return
    res.check(True, f"{name} ({version})")


# --------------------------------------------------------------------------
# what each quantized module must carry
# --------------------------------------------------------------------------

_ACTIVATIONS = (("input_activations", "input"), ("output_activations", "output"))


def _num_bits(args):
    bits = (args or {}).get("num_bits")
    return bits if isinstance(bits, int) and not isinstance(bits, bool) else None


def _required_leaves(group, scheme, compressor) -> list:
    """The tensors one quantized module must carry.

    The weight side is the format compressor's own
    ``compression_param_names``. The activation side is derived from the
    group's arguments as ``initialize_qparams`` registers it
    (:func:`qparam_leaves`), and the compressor's activation entries are
    dropped: ``NVFP4PackedCompressor`` and ``MXFP4PackedCompressor`` add
    ``input_global_scale`` only when ``input_activations.dynamic`` is falsy,
    which misses the ``dynamic="local"`` NVFP4 preset that registers it, and
    asks for it under a static group strategy that registers ``input_scale``
    instead.
    """
    required = [
        leaf
        for leaf in compressor.compression_param_names(scheme)
        if not leaf.startswith(("input_", "output_"))
    ]
    for kind, base in _ACTIVATIONS:
        required.extend(qparam_leaves(base, group.resolved(kind)))
    return list(dict.fromkeys(required))


def _packed_shape_problems(root, name, view, fmt, num_bits) -> list:
    """Where ``weight_packed`` contradicts the ``weight_shape`` beside it.

    ``PackedQuantizationCompressor.compress`` writes ``weight_shape`` as
    ``torch.tensor(weight.shape)``, a 1-D tensor, and packs only the last
    dimension, so every leading dimension of the payload equals
    ``weight_shape``'s, and the last is ``packed_last_dim`` of its K. Beside a
    2-D payload any other rank is a defect: vLLM's packed schemes load
    ``weight_shape`` into a ``(2,)`` int64 ``BasevLLMParameter``, whose
    ``_assert_and_load`` asserts the loaded shape. Beside a stacked 3-D
    payload, ``MoEExpertPacker``'s ``[E, 2]`` / ``[E, 4]`` form is not judged
    here.
    """
    ref = view.shape_tensor
    payload = view.payload
    if ref is None or payload is None:
        return []
    got = tuple(payload.shape)
    if len(got) == 2 and len(ref.shape) != 1:
        return [
            f"{name}: weight_shape is a {list(ref.shape)} tensor, but a 2-D "
            "weight_packed takes a 1-D weight_shape of 2 entries"
        ]
    values = _weight_shape_values(root, view)
    if values is None:
        return []
    if len(values) != len(got):
        return [
            f"{name}: weight_shape {list(values)} has {len(values)} dimension(s), "
            f"but weight_packed {list(got)} has {len(got)}"
        ]
    problems = []
    if got[:-1] != tuple(values[:-1]):
        problems.append(
            f"{name}: weight_packed is {list(got)}, but weight_shape "
            f"{list(values)} gives it leading dimension(s) {list(values[:-1])}"
        )
    want = packed_last_dim(fmt, values[-1], num_bits)
    if want is not None and got[-1] != want:
        problems.append(
            f"{name}: weight_packed is {got[-1]} wide, {fmt} packs "
            f"weight_shape K={values[-1]} into {want}"
        )
    return problems


def _pack_rows(shape, num_bits):
    """A zero point as ``pack_to_int32(..., packed_dim=0)`` stores it: its first
    dimension packed into ``ceil(rows * num_bits / 32)`` int32 words."""
    return (-(-shape[0] * num_bits // 32), *shape[1:])


# Formats whose compressor stores a weight zero point exactly as
# `initialize_qparams` registered it, on the weight scale's grid.
_ZERO_POINT_ON_SCALE_GRID = frozenset(
    {
        "dense",
        "int-quantized",
        "float-quantized",
        "naive-quantized",
        "mxfp8-quantized",
        "nvfp4-pack-quantized",
        "mxfp4-pack-quantized",
        "mxfp6-pack-quantized",
    }
)


def _qparam_shape_problems(view, name, group, fmt, shape, exact, leaf, allowed):
    """Shape defects in the qparams beside ``weight_scale``.

    Only where ``initialize_qparams`` and the compressors make the stored
    shape certain:

    * a ``<base>_global_scale``, registered as ``torch.empty(1)`` for the
      tensor_group strategy;
    * a static per-tensor ``input_scale`` / ``output_scale`` and its zero
      point, registered with shape ``(1,)``;
    * ``weight_zero_point``, on the weight scale's grid, except that
      ``PackedQuantizationCompressor.compress`` packs it along dim 0 for the
      strategies in its ``PACK_ZP_STRATS`` (group and channel). It depends on
      K, so it is compared only when the logical shape is exact.

    Every expectation goes through :func:`stored_shapes`, so a stacked expert
    module is held to the stacked shape.
    """
    one = stored_shapes(lambda s: [(1,)], shape, leaf)
    expected = []
    weights = group.resolved("weights")
    for kind, base in (("weights", "weight"), *_ACTIVATIONS):
        args = group.resolved(kind)
        if not args or args.get("dynamic") is True:
            continue
        if args.get("strategy") == "tensor_group":
            expected.append((f"{base}_global_scale", one))
        if (
            base != "weight"
            and args.get("strategy") == "tensor"
            and args.get("dynamic") is False
        ):
            expected.append((f"{base}_scale", one))
            expected.append((f"{base}_zero_point", one))
    if exact and isinstance(allowed, list) and weights:
        strategy = weights.get("strategy")
        bits = _num_bits(weights)
        if fmt == "pack-quantized" and strategy in ("group", "channel") and bits:

            def packed_zero_point(s):
                grid = expected_scale_shapes(weights, s)
                if not isinstance(grid, list):
                    return grid
                return [_pack_rows(a, bits) for a in grid]

            expected.append(
                ("weight_zero_point", stored_shapes(packed_zero_point, shape, leaf))
            )
        elif fmt == "pack-quantized" or fmt in _ZERO_POINT_ON_SCALE_GRID:
            expected.append(("weight_zero_point", allowed))
    problems = []
    for qparam, want in expected:
        ref = view.tensors.get(qparam)
        if ref is None or not isinstance(want, list) or not want:
            continue
        if not any(shapes_equivalent(ref.shape, w) for w in want):
            problems.append(
                f"{name}: {qparam} is {list(ref.shape)}, but compressed-tensors "
                f"stores it as {' or '.join(str(list(w)) for w in want)}"
            )
    return problems


def _check_payload_dtypes(res, modules, quantized, governing, parsed) -> None:
    """Each quantized payload must be in the dtype its format's compressor
    writes (:func:`payload_dtype_rule`). A serving engine allocates the
    parameter in that dtype and copies the stored tensor into it value by
    value, so a payload in another dtype -- a weight left decompressed beside
    its scale, packed words stored as floats -- loads as different numbers.
    """
    name = (
        "quantized modules store their payload in the dtype their format's "
        "compressor writes"
    )
    wrong, undecided = [], []
    compared = 0
    seen = set()
    for module in quantized:
        group = governing.get(module)
        if group is None:
            undecided.append(f"{module}: no single config group governs it")
            continue
        fmt = group.format or parsed.format
        rule = payload_dtype_rule(fmt, group.resolved("weights"))
        if rule is None:
            undecided.append(f"{module}: no payload dtype rule for format {fmt!r}")
            continue
        leaf, accepted, unsure, source = rule
        ref = modules[module].tensors.get(leaf)
        if ref is None:
            # The required-tensor check reports the missing payload.
            undecided.append(f"{module}: has no {leaf}")
            continue
        if ref.dtype in accepted:
            compared += 1
            seen.add(ref.dtype)
        elif ref.dtype in unsure:
            undecided.append(
                f"{module}: {leaf} is {ref.dtype} where {fmt} writes "
                f"{'/'.join(sorted(accepted))}; a loader converts it value by value"
            )
        else:
            wrong.append(
                f"{module}: {leaf} is {ref.dtype}, but {fmt} stores it as "
                f"{'/'.join(sorted(accepted))} ({source})"
            )
    for problem in wrong:
        res.fail(problem)
    if wrong:
        res.check(False, name, f"{len(wrong)} payload(s) in another dtype")
    elif compared:
        detail = f"; {len(undecided)} not decided" if undecided else ""
        res.check(
            True,
            f"{compared} of {len(quantized)} quantized module(s) store their payload "
            f"in the dtype their format's compressor writes "
            f"({', '.join(sorted(seen))}{detail})",
        )
    elif quantized:
        res.skip(
            name,
            undecided[0]
            + (f" (and {len(undecided) - 1} more)" if len(undecided) > 1 else ""),
        )
    else:
        res.skip(name, "no quantized module")


# --------------------------------------------------------------------------
# kv-cache scales
# --------------------------------------------------------------------------

# Spellings of a k/v scale other than the attention module's own k_scale and
# v_scale: on its projections, or as one fused `kv_scale` on the module.
# vLLM's `get_cache_scale_mapper` remaps some of them -- the deprecated
# `kv_scale` and the ModelOpt `k_proj.k_scale` in the base
# `QuantizationConfig`, and `k_proj.output_scale` only in its Fp8 and Quark
# configs, not in the compressed-tensors one -- while compressed-tensors'
# kv-cache path writes none of them, so a module carrying one is not decided
# here.
_PROJECTION_KV_LEAVES = ("output_scale", "k_scale", "v_scale")
_FUSED_KV_LEAF = "kv_scale"


def _stack_key(name: str) -> str:
    """``model.layers.*.self_attn`` for ``model.layers.3.self_attn``: the
    position a module holds in a repeated stack of identical blocks."""
    return ".".join("*" if part.isdigit() else part for part in name.split("."))


def _check_kv_cache_scales(res, parsed, modules) -> None:
    """A static ``kv_cache_scheme`` must come with its k/v scales.

    ``_apply_kv_cache_scheme`` initialises every module
    ``is_cached_attention_module`` accepts, with no regard to targets or the
    ignore list, and ``initialize_qparams`` registers the k/v qparams on that
    attention module itself (:func:`qparam_leaves` for ``k`` and ``v``). vLLM's
    ``CompressedTensorsKVCacheMethod.create_weights`` initialises ``k_scale``
    and ``v_scale`` to 1.0 and loads over them, so a missing scale serves as
    1.0 with no error.

    Attention modules are found by name: the parents of the projections
    ``is_cached_attention_module`` looks for, plus any module carrying a k/v
    qparam or a fused ``kv_scale``. A checkpoint does not record which of them
    take a KV cache -- a vision tower's attention has the same projections and
    none -- so a module lacking its scales is a failure only when another
    module of the same stack carries them, or when no attention module carries
    any.
    """
    name = "attention modules carry the k/v scales the kv_cache_scheme requires"
    args = resolve_args(parsed.kv_cache_scheme)
    if args is None:
        res.skip(
            name,
            "kv_cache_scheme is not one compressed-tensors accepts, so what it "
            "registers cannot be derived",
        )
        return
    required = [leaf for base in ("k", "v") for leaf in qparam_leaves(base, args)]
    if not required:
        res.skip(name, "kv_cache_scheme is dynamic: no k/v scale is stored")
        return

    attention = set()
    for module, view in modules.items():
        parent, _, leaf = module.rpartition(".")
        if leaf in KV_CACHE_PROJECTIONS:
            if parent:
                attention.add(parent)
        elif _FUSED_KV_LEAF in view.tensors or any(
            t.startswith(("k_", "v_")) and is_qparam_name(t) for t in view.tensors
        ):
            attention.add(module)
    if not attention:
        res.skip(
            name,
            "no attention module can be identified: none has a "
            f"{'/'.join(KV_CACHE_PROJECTIONS)} child or carries a k/v scale",
        )
        return

    def other_spelling(module, tensors):
        if _FUSED_KV_LEAF in tensors:
            return True
        return any(
            leaf in modules[f"{module}.{proj}"].tensors
            for proj in KV_CACHE_PROJECTIONS
            if f"{module}.{proj}" in modules
            for leaf in _PROJECTION_KV_LEAVES
        )

    complete, partial, respelled, bare = [], {}, [], []
    for module in sorted(attention):
        tensors = modules[module].tensors if module in modules else {}
        missing = [leaf for leaf in required if leaf not in tensors]
        if not missing:
            complete.append(module)
        elif len(missing) < len(required):
            partial[module] = missing
        elif other_spelling(module, tensors):
            respelled.append(module)
        else:
            bare.append(module)

    scaled_stacks = {_stack_key(m) for m in (*complete, *partial, *respelled)}
    problems = [
        f"{module}: missing {missing}; its own k/v qparams show it is a cached "
        "attention module"
        for module, missing in partial.items()
    ]
    undecided = list(respelled)
    if scaled_stacks:
        for module in bare:
            if _stack_key(module) in scaled_stacks:
                problems.append(
                    f"{module}: missing {required}, which other "
                    f"{_stack_key(module)} modules carry"
                )
            else:
                undecided.append(module)
    else:
        by_stack: dict = {}
        for module in bare:
            by_stack.setdefault(_stack_key(module), []).append(module)
        for stack, members in sorted(by_stack.items()):
            problems.append(
                f"{stack}: none of {len(members)} attention module(s) carries "
                f"{required}, which a static kv_cache_scheme stores on every "
                "cached attention module"
            )

    for problem in problems:
        res.fail(problem)
    if problems:
        res.check(False, name, f"{len(problems)} attention module(s) or stack(s)")
    elif complete:
        detail = (
            f"; {len(undecided)} not decided: a stack none of whose modules carries "
            "them, or a scale in another spelling"
            if undecided
            else ""
        )
        res.check(
            True,
            f"{len(complete)} attention module(s) carry {', '.join(required)} for "
            f"the static kv_cache_scheme{detail}",
        )
    else:
        reasons = []
        if respelled:
            reasons.append(
                f"{len(respelled)} attention module(s) carry their k/v scales "
                "on a projection or as one fused kv_scale, spellings "
                "compressed-tensors' kv-cache path does not write"
            )
        if len(undecided) > len(respelled):
            reasons.append(
                f"{len(undecided) - len(respelled)} in stacks none of whose "
                "modules carries one"
            )
        res.skip(name, "; ".join(reasons))


# --------------------------------------------------------------------------
# the numerical check
# --------------------------------------------------------------------------


def _dequantize_sample(res, root: Path, modules, sample_name, entry, max_abs):
    """Decompress one quantized module and check the result is plausible.

    Decompression is delegated to the format's own compressor, through the
    route ``BaseCompressor``'s docstring documents:
    ``BaseCompressor.get_value_from_registry(format).decompress(state_dict,
    scheme)``. So the check exercises the reference decoding of each format --
    nibble and fp6 packing, int32 words, E8M0 and fp8 scales, block grids --
    rather than a front-end reimplementation of it.
    """
    name = "dequantize a sample module"
    scheme, compressor, fmt = entry
    view = modules[sample_name]
    try:
        import compressed_tensors
        import torch
        from safetensors import safe_open
    except Exception as exc:
        res.skip(name, f"{type(exc).__name__}: {exc} -- not importable here")
        return

    by_shard: dict = {}
    for leaf, ref in view.tensors.items():
        by_shard.setdefault(ref.shard, []).append((leaf, ref))
    if any(_not_utf8(root / shard) for shard in by_shard):
        res.skip(name, _NOT_UTF8_PATH)
        return

    state = {}
    try:
        for shard, items in sorted(by_shard.items()):
            with safe_open(str(root / shard), framework="pt") as handle:
                for leaf, ref in items:
                    state[leaf] = handle.get_tensor(ref.name)
    except Exception as exc:
        # The header already passed this tool's own reading, so a loader
        # refusing the file is a defect in it.
        res.fail(f"safetensors cannot read {sample_name}: {type(exc).__name__}: {exc}")
        res.check(False, name, "safetensors refuses the shard")
        return

    version = getattr(compressed_tensors, "__version__", "?")
    try:
        weight = compressor.decompress(state, scheme).get("weight")
        if weight is None:
            raise ValueError("decompress returned no 'weight'")
        values = weight.to(torch.float32)
    except Exception as exc:
        # Ambiguous by nature: the module may be malformed, or written by a
        # compressed-tensors version whose layout this one does not read. The
        # tensors it requires were checked separately, so this is not a
        # refusal.
        res.skip(
            name,
            f"compressed-tensors {version} could not decompress {sample_name} "
            f"({type(exc).__name__}: {exc})",
        )
        return

    if not values.numel():
        res.skip(name, f"{sample_name} decompressed to an empty tensor")
        return

    finite = torch.isfinite(values)
    nonfinite = int((~finite).sum())
    peak = float(values[finite].abs().max()) if nonfinite < values.numel() else 0.0
    if nonfinite:
        problem = f"{sample_name}: {nonfinite} non-finite value(s) after decompression"
    elif peak > max_abs:
        problem = f"{sample_name}: peak |w| = {peak:.4g} exceeds {max_abs:g}"
    elif peak < _MIN_PLAUSIBLE_PEAK:
        problem = (
            f"{sample_name}: decompresses to all (near-)zero values, peak |w| = "
            f"{peak:.4g}"
        )
    else:
        problem = ""
    if problem:
        res.fail(problem)
    res.check(
        not problem,
        f"decompressed {sample_name} with its format's compressor ({fmt}): "
        f"finite, peak |w| = {peak:.4g}",
        problem,
    )


# --------------------------------------------------------------------------
# the verb
# --------------------------------------------------------------------------


def validate(
    path, *, dequantize: bool = True, max_abs: float = 1e4
) -> ValidationResult:
    """Validate the checkpoint directory ``path``.

    :raises CheckpointError: when the directory is not a compressed-tensors
        checkpoint at all -- no readable ``config.json``, no quantization
        config, a non-compressed-tensors ``quant_method``, or no safetensors
        weight files. That is exit 1, distinct from a checkpoint that is
        present and wrong (exit 3).
    """
    root = Path(path)
    config = load_config(root)
    parsed = parse_quantization_config(config)

    # A corrupt index is a defect in a checkpoint that exists, so it is a
    # failure below, not a reason to stop.
    index_error = ""
    try:
        index, index_path = read_index(root)
    except CheckpointError as exc:
        index, index_path, index_error = None, None, str(exc)
    shards, shard_source, missing_files, unreferenced, outside = find_shards(
        root, index
    )
    # An index that names nothing usable is a defect in a checkpoint that
    # exists, reported by the index check below.
    if not shards and not missing_files and index is None:
        raise CheckpointError(f"{root}: no safetensors weight files")

    res = ValidationResult(path=str(root), format=parsed.format)
    res.counts = {"shards": len(shards), "shard_source": shard_source}
    match_name, fallback = matcher()
    if fallback:
        res.note(
            "name matching uses this module's own regex dialect",
            "compressed_tensors is not importable here; the dialect mirrors "
            "match_name (re: prefix, anchored at the start)",
        )

    if index_error:
        res.fail(index_error)
        res.check(False, "the weight index is readable", index_error)

    # 1. the config itself
    for problem in parsed.problems:
        res.fail(f"quantization_config: {problem}")
    res.check(
        not parsed.problems,
        "quantization_config fields have the expected types",
        f"{len(parsed.problems)} malformed field(s)",
    )
    for pattern, error in parsed.bad_patterns:
        res.fail(f"pattern {pattern!r} does not compile: {error}")
    res.check(
        not parsed.bad_patterns,
        "every re: pattern in targets and ignore compiles",
        f"{len(parsed.bad_patterns)} invalid pattern(s)",
    )
    _config_parses(res, parsed)

    formats, live = known_formats()
    declared = [("format", parsed.format)] + [
        (f"config_groups.{g.gid}.format", g.format) for g in parsed.groups if g.format
    ]
    unknown = [(k, v) for k, v in declared if v and v not in formats]
    format_name = f"format {parsed.format!r} is a known compression format"
    nothing_quantized = _quantizes_nothing(parsed)
    if nothing_quantized:
        # The format names how quantized modules are stored. With none, no
        # loader consults it, and the value written is whatever the producer
        # defaulted to -- QuantizationConfig's own default, "fakequant", for
        # an expert-pruned checkpoint, or nothing at all for a transform-only
        # one.
        res.skip(format_name, f"{_NOTHING_QUANTIZED}, so no loader consults it")
    else:
        for key, value in unknown:
            res.fail(f"{key} {value!r} is not a compression format")
        res.check(
            bool(parsed.format) and not unknown,
            format_name + ("" if live else " (compared against a built-in list)"),
            "format is absent" if not parsed.format else f"{len(unknown)} unknown",
        )

    # 2. shard headers
    refs: list = []
    unreadable_shards = []
    size_problems = []
    unknown_dtypes = set()
    for shard in shards:
        try:
            refs.extend(index_shard(shard, root))
        except CheckpointError as exc:
            unreadable_shards.append(shard.name)
            res.fail(str(exc))
    seen: dict = {}
    duplicates = []
    for ref in refs:
        if ref.name in seen:
            duplicates.append(f"{ref.name}: in both {seen[ref.name]} and {ref.shard}")
        seen[ref.name] = ref.shard
        want = ref.expected_nbytes
        if want is None:
            unknown_dtypes.add(ref.dtype)
        elif want == -1:
            size_problems.append(
                f"{ref.name}: {ref.dtype}{list(ref.shape)} is not a whole number "
                "of bytes"
            )
        elif want != ref.nbytes:
            size_problems.append(
                f"{ref.name}: header claims {ref.nbytes} bytes for "
                f"{ref.dtype}{list(ref.shape)} (shape implies {want})"
            )
    for problem in size_problems + duplicates:
        res.fail(problem)
    if shards:
        res.check(
            not size_problems and not unreadable_shards and not duplicates,
            f"{len(refs)} tensor header(s) across {len(shards)} shard(s) are "
            "well-formed and self-consistent",
            f"{len(size_problems)} inconsistent, {len(unreadable_shards)} "
            f"shard(s) unreadable, {len(duplicates)} duplicated name(s)",
        )
    else:
        res.skip(
            "tensor headers are well-formed and self-consistent",
            "no shard to read: the weight index names none that exists in "
            "the checkpoint directory",
        )
    if unknown_dtypes:
        _check_unknown_dtypes(res, root, refs, unknown_dtypes)

    # 3. which group governs each module
    modules = group_by_module(refs)
    resolve, names_by_gid, classes_by_gid = make_resolver(parsed, modules, match_name)
    any_class_target = any(classes_by_gid.values())

    # 4. accounting
    legacy = _legacy_layouts(parsed)
    quantized, ignored, passthrough = [], [], []
    under, class_targeted_dense, out_of_scope = [], [], []
    quantized_but_ignored: list = []
    quantized_unselected: list = []
    lost_scale: list = []
    unread_layout: list = []
    lost_payload: list = []
    governing: dict = {}
    for name, view in sorted(modules.items()):
        pattern = _first_match(match_name, name, parsed.ignore)
        group, how = resolve(name)
        if view.is_quantized:
            quantized.append(name)
            governing[name] = group
            if pattern:
                quantized_but_ignored.append((name, pattern))
            elif how == "none":
                quantized_unselected.append(name)
            continue
        if view.has_quantized_layout:
            # A weight_scale beside tensors that are no payload this tool
            # knows, or any quantized tensors under a declared legacy layout,
            # is a layout this tool does not read -- not a module that lost
            # its scale. A weight_scale beside nothing that could hold the
            # weight is a module that lost its weight.
            if view.scale is None:
                (unread_layout if legacy else lost_scale).append(name)
            elif _holds_no_weight(view):
                lost_payload.append(name)
            else:
                unread_layout.append(name)
            continue
        if pattern:
            ignored.append(name)
            continue
        if view.payload is None:
            continue
        passthrough.append(name)
        if not view.is_weight_bearing:
            continue  # non-2-D weights, and norms by name, are never quantized
        if how == "name":
            under.append(name)
        elif any_class_target:
            class_targeted_dense.append(name)
        else:
            out_of_scope.append(name)

    payload_name = "modules carry a payload + weight_scale"
    if nothing_quantized:
        res.skip(payload_name, _NOTHING_QUANTIZED)
    elif not parsed.weight_groups:
        res.skip(
            payload_name,
            "no config group quantizes weights (a kv-cache or attention-only "
            "checkpoint)",
        )
    elif not quantized and unread_layout:
        res.skip(
            payload_name,
            f"all {len(unread_layout)} module(s) carrying quantized tensors use "
            "a layout this tool does not read",
        )
    else:
        res.check(
            bool(quantized),
            f"{len(quantized)} module(s) carry a payload + weight_scale",
            "no module carries both a payload and a weight_scale",
        )

    if unread_layout:
        example_name = unread_layout[0]
        legacy_text = "".join(
            f"{key} declares the legacy {value!r} layout. " for key, value in legacy
        )
        res.skip(
            "every module carrying quantized tensors uses a layout this tool reads",
            f"{len(unread_layout)} module(s) do not, e.g. {example_name} with "
            f"{sorted(modules[example_name].tensors)}, which is not the payload "
            "(weight or weight_packed) and weight_scale pair the registered "
            f"quantization compressors write. {legacy_text}Whether these modules "
            "are complete cannot be decided here",
        )

    for name in lost_scale:
        leaves = sorted(modules[name].tensors)
        res.fail(
            f"{name}: carries quantized tensors {leaves} but no weight_scale -- "
            "vLLM's default loader does not check a quantized model for missing "
            "weights, so that scale would load uninitialised"
        )
    res.check(
        not lost_scale,
        "no module carries quantized tensors without a weight_scale",
        f"{len(lost_scale)} module(s)",
    )
    for name in lost_payload:
        leaves = sorted(modules[name].tensors)
        res.fail(
            f"{name}: carries {leaves} but no weight tensor -- vLLM's default "
            "loader does not check a quantized model for missing weights, so "
            "the weight would load uninitialised"
        )
    if lost_payload:
        res.check(
            False,
            "no module carries a weight_scale without its weight",
            f"{len(lost_payload)} module(s)",
        )

    # One check, three outcomes. Selected *by name* and left dense is a
    # definite defect. Selectable only by a class target is undecidable from
    # the bytes, so the check is a skip that names the modules.
    accounting = "every 2-D weight is quantized, ignored, or outside every target"
    for name in under:
        res.fail(
            f"{name}: 2-D weight selected by name in the config's targets, "
            "neither quantized nor covered by any ignore pattern"
        )
    if under:
        res.check(False, accounting, f"{len(under)} selected by name but left dense")
    elif class_targeted_dense:
        classes = sorted({t for ts in classes_by_gid.values() for t in ts})
        res.skip(
            accounting,
            f"{len(class_targeted_dense)} 2-D weight(s) left dense under "
            f"class-name targets {classes}, e.g. {class_targeted_dense[:3]}: a "
            "checkpoint does not record module classes, so whether these were "
            "selected cannot be decided here; embeddings and MoE routers are "
            "legitimately left dense this way",
        )
    else:
        res.check(
            True,
            f"{accounting} ({len(ignored)} ignored, {len(out_of_scope)} outside "
            "every target)",
        )

    for name, pattern in quantized_but_ignored:
        res.fail(
            f"{name}: quantized, but the config's ignore list matches it "
            f"({pattern!r}) -- a serving engine will build this module dense "
            "and then meet a scale tensor it does not expect"
        )
    for name in quantized_unselected:
        res.fail(
            f"{name}: quantized, but no config group's targets select it -- a "
            "serving engine will treat it as dense"
        )
    selected_name = (
        "every quantized module is selected by a config group and not ignored"
    )
    if quantized:
        res.check(
            not quantized_but_ignored and not quantized_unselected,
            selected_name,
            f"{len(quantized_but_ignored)} ignored, {len(quantized_unselected)} "
            "unselected",
        )
    else:
        res.skip(selected_name, "no quantized module")

    # Fused siblings must agree: a serving engine packs them into one weight.
    # vLLM refuses siblings that disagree about the ignore list
    # (should_ignore_layer), and builds the packed module from one scheme
    # (find_matched_target): the one a target matching the packed name
    # selects, else the first sibling's when every sibling matches a name
    # target (_match_fused_layer), else the one a class target selects. So the
    # siblings must be all dense or all quantized with one scheme. Identical
    # schemes declared by two groups are one scheme.
    fused_name = "fused siblings share one quantization scheme"
    architectures = config.get("architectures")
    architectures = (
        {a for a in architectures if isinstance(a, str)}
        if isinstance(architectures, list)
        else set()
    )
    fused_sets = {
        fused: members
        for fused, members in FUSED_GROUPS.items()
        if not architectures & set(UNFUSED_BY_ARCHITECTURE.get(fused, ()))
    }
    unreadable = set(lost_scale) | set(unread_layout) | set(lost_payload)
    split: list = []
    compared, kinds_seen = 0, set()
    undecided = {"layout": 0, "group": 0}
    for fused, members in fused_sets.items():
        by_parent: dict = {}
        for name, view in modules.items():
            parent, _, leaf = name.rpartition(".")
            if leaf in members and (view.payload is not None or name in unreadable):
                by_parent.setdefault(parent, {})[leaf] = name
        for parent, present in sorted(by_parent.items()):
            if len(present) < 2:
                continue
            names = list(present.values())
            if any(n in unreadable for n in names):
                # Their own checks report these modules; what scheme they
                # carry cannot be read here.
                undecided["layout"] += 1
                continue
            if len({n in governing for n in names}) > 1:  # quantized and dense
                split.append(
                    f"{parent}.{fused}: "
                    + ", ".join(
                        f"{leaf} {'quantized' if n in governing else 'dense'}"
                        for leaf, n in sorted(present.items())
                    )
                )
            else:
                groups = [governing[n] for n in names if n in governing]
                if any(g is None for g in groups):
                    undecided["group"] += 1
                    continue
                distinct = {g.gid: g for g in groups}
                if not _same_scheme(list(distinct.values()), parsed):
                    split.append(
                        f"{parent}.{fused}: governed by groups {sorted(distinct)}, "
                        "whose schemes differ"
                    )
            compared += 1
            kinds_seen.add(fused)
    for problem in split:
        res.fail(
            f"{problem} -- a serving engine packs these into one weight and "
            "requires one scheme for all of them"
        )
    reasons = [
        f"{count} with a member that is incomplete or in a layout this tool "
        "does not read"
        if why == "layout"
        else f"{count} with a quantized member no single config group governs"
        for why, count in undecided.items()
        if count
    ]
    if split:
        res.check(False, fused_name, f"{len(split)} split sibling set(s)")
    elif compared:
        res.check(
            True,
            f"{compared} fused sibling set(s) ({', '.join(sorted(kinds_seen))}) "
            "share one quantization scheme"
            + (f"; not compared: {', '.join(reasons)}" if reasons else ""),
        )
    elif reasons:
        res.skip(fused_name, f"no sibling set could be compared: {', '.join(reasons)}")
    else:
        res.skip(
            fused_name,
            "no fused sibling set is present ("
            + "; ".join(f"{k}: {'/'.join(v)}" for k, v in fused_sets.items())
            + ")",
        )

    # 5. the tensors each format requires, and the packed width
    schemes = _schemes_for(parsed, formats)
    required_name = "every quantized module carries the tensors its format requires"
    if schemes is None:
        res.skip(required_name, "compressed_tensors is not importable here")
    elif not quantized:
        res.skip(required_name, "no quantized module")
    else:
        missing_leaves, bad_packing, unresolved = [], [], 0
        for name in quantized:
            group = governing.get(name)
            entry = schemes.get(group.gid) if group is not None else None
            if group is None or entry is None:
                unresolved += 1
                continue
            scheme, compressor, fmt = entry
            view = modules[name]
            absent = [
                leaf
                for leaf in _required_leaves(group, scheme, compressor)
                if leaf not in view.tensors
            ]
            if absent:
                missing_leaves.append(f"{name}: missing {absent} required by {fmt}")
            if view.is_packed:
                bad_packing.extend(
                    _packed_shape_problems(
                        root, name, view, fmt, _num_bits(group.resolved("weights"))
                    )
                )
        for problem in missing_leaves + bad_packing:
            res.fail(problem)
        if missing_leaves or bad_packing:
            res.check(
                False,
                required_name,
                f"{len(missing_leaves)} missing tensor set(s), {len(bad_packing)} "
                "packed payload(s) contradicting weight_shape",
            )
        elif unresolved == len(quantized):
            res.skip(required_name, "no quantized module resolves to a single group")
        else:
            res.check(
                True,
                f"{len(quantized) - unresolved} of {len(quantized)} quantized "
                "module(s) carry the tensors their format requires",
            )

    # 6. the payload dtype, then geometry, per governing group
    _check_payload_dtypes(res, modules, quantized, governing, parsed)
    geometry_name = "quantized modules match their group's weight geometry"
    geometry_problems = []
    compared = inexact = 0
    unknown_geom: list = []
    no_scale_expected = False
    labels = set()
    for name in quantized:
        group = governing.get(name)
        if group is None or not group.weights:
            unknown_geom.append(f"{name}: no single config group governs it")
            continue
        # Upstream's defaults, where upstream accepts the block; the
        # type-checked block as written otherwise, which then mostly yields
        # no expectation.
        weights = group.resolved("weights") or group.weight_args
        fmt = group.format or parsed.format
        view = modules[name]
        shape, exact = _logical_shape(root, view, fmt, _num_bits(weights))
        if shape is None:
            unknown_geom.append(f"{name}: cannot recover the unpacked weight shape")
            continue
        leaf = name.rpartition(".")[2]
        allowed = stored_shapes(
            lambda s, w=weights: expected_scale_shapes(w, s), shape, leaf
        )
        geometry_problems.extend(
            _qparam_shape_problems(view, name, group, fmt, shape, exact, leaf, allowed)
        )
        if allowed is NO_SCALE_EXPECTED:
            no_scale_expected = True
            continue
        if allowed is UNKNOWN_EXPECTATION:
            unknown_geom.append(
                f"{name}: no upstream expectation for strategy "
                f"{weights.get('strategy')!r} at shape {list(shape)}"
            )
            continue
        labels.add(geometry_label(weights))
        matched = any(shapes_equivalent(view.scale.shape, a) for a in allowed)
        if not exact:
            # ceil() is not injective, so several K values pack to this width.
            inexact += 1
            compared += int(matched)
            continue
        compared += 1
        if not matched:
            geometry_problems.append(
                f"{name}: weight_scale is {list(view.scale.shape)}, "
                f"{geometry_label(weights)} over a {list(shape)} weight implies "
                f"{[list(a) for a in allowed]}"
            )
    for problem in geometry_problems:
        res.fail(problem)
    label = "/".join(sorted(labels)) or "declared"
    if geometry_problems:
        res.check(False, geometry_name, f"{len(geometry_problems)} mismatch(es)")
    elif compared:
        detail = (
            f" ({inexact} recovered only approximately and not compared strictly)"
            if inexact
            else ""
        )
        res.check(
            True,
            f"{compared} of {len(quantized)} quantized module(s) match the "
            f"{label} geometry{detail}",
        )
    elif no_scale_expected:
        res.skip(geometry_name, "the weights are declared fully dynamic")
    elif quantized:
        res.skip(
            geometry_name,
            (unknown_geom[0] if unknown_geom else "no module yielded an expectation")
            + (f" (and {len(unknown_geom) - 1} more)" if len(unknown_geom) > 1 else ""),
        )
    else:
        res.skip(geometry_name, "no quantized module")

    odd = sorted({modules[n].scale.dtype for n in quantized} - set(_KNOWN_SCALE_DTYPES))
    if odd:
        res.note(
            "weight scale uses a dtype this version does not recognise",
            f"{', '.join(odd)} (known: {', '.join(_KNOWN_SCALE_DTYPES)})",
        )

    if parsed.kv_cache_scheme is not None:
        _check_kv_cache_scales(res, parsed, modules)

    # 7. the index
    if not index_error:
        _check_index(
            res,
            index,
            index_path,
            shards,
            shard_source,
            missing_files,
            unreferenced,
            refs,
            outside,
        )

    # 8. non-finite scan, then the one numerical check
    _scan_qparams(res, root, refs)
    if not dequantize:
        res.skip("dequantize a sample module", "--no-dequantize")
    elif schemes is None:
        res.skip("dequantize a sample module", "compressed_tensors is not importable")
    else:
        sample = next(
            (
                n
                for n in quantized
                if governing.get(n) is not None and governing[n].gid in schemes
            ),
            None,
        )
        if sample is None:
            res.skip(
                "dequantize a sample module",
                (
                    "no quantized module resolves to a group with a registered "
                    "compressor"
                )
                if quantized
                else "no quantized module",
            )
        else:
            _dequantize_sample(
                res, root, modules, sample, schemes[governing[sample].gid], max_abs
            )

    res.counts = {
        "shards": len(shards),
        "shard_source": shard_source,
        "tensors": len(refs),
        "modules": len(modules),
        "quantized": len(quantized),
        "passthrough": len(passthrough),
        "ignored": len(ignored),
        "out_of_scope": len(out_of_scope),
        "class_targeted_dense": len(class_targeted_dense),
        "unquantized_quantizable": len(under),
        "ignore_patterns": len(parsed.ignore),
        "bytes": sum(r.nbytes for r in refs),
    }
    return res


def _check_index(
    res,
    index,
    index_path,
    shards,
    shard_source,
    missing_files,
    unreferenced,
    refs,
    outside=(),
):
    name = "weight index agrees with the shards"
    if unreferenced:
        res.note(
            f"{len(unreferenced)} other *.safetensors file(s) are not part of the "
            "checkpoint a loader reads",
            ", ".join(unreferenced[:5]),
        )
    if index is None:
        if shard_source == "glob" and len(shards) > 1:
            res.fail(
                f"{len(shards)} shards but no *safetensors.index.json: a loader "
                "cannot find the weights without a weight_map"
            )
            res.check(False, name, "multi-shard checkpoint with no index")
        elif shard_source == "glob":
            res.note(
                "the weights are not in model.safetensors",
                f"{shards[0].name} is the only weight file; loaders look for "
                "model.safetensors when there is no index",
            )
            res.skip(name, "no index file")
        else:
            res.skip(name, "single shard and no index file, which needs none")
        return

    weight_map = index["weight_map"]
    label = index_path.name if index_path else "index"
    problems = [f"{label} names {f}, which does not exist" for f in missing_files]
    # transformers' get_checkpoint_shard_files refuses such a name outright.
    # vLLM never reads it: it loads only the directory's own *.safetensors,
    # and filter_duplicate_safetensors_files raises for an index entry that
    # is not one of them. And a copy of the directory would not carry it.
    problems += [
        f"{label} names {f}, outside the checkpoint directory" for f in outside
    ]
    if not any(isinstance(v, str) for v in weight_map.values()):
        problems.append(
            f"{label} names no weight file"
            + (
                f"; {len(unreferenced)} *.safetensors file(s) here go unread"
                if unreferenced
                else ""
            )
        )
    unread = set(missing_files) | set(outside)
    present = {r.name: r.shard for r in refs}
    for tensor in sorted(weight_map):
        if not isinstance(weight_map[tensor], str):
            problems.append(
                f"{tensor}: the index maps it to {weight_map[tensor]!r}, not a "
                "file name"
            )
    for tensor in sorted(set(weight_map) - set(present)):
        value = weight_map[tensor]
        if isinstance(value, str) and value not in unread:
            problems.append(f"{tensor}: in the index, absent from every shard")
    for tensor in sorted(set(present) - set(weight_map)):
        problems.append(f"{tensor}: in {present[tensor]}, absent from the index")
    for tensor in sorted(set(present) & set(weight_map)):
        value = weight_map[tensor]
        if isinstance(value, str) and value != present[tensor]:
            problems.append(
                f"{tensor}: the index maps it to {weight_map[tensor]}, but it is "
                f"in {present[tensor]}"
            )
    for problem in problems:
        res.fail(problem)
    res.check(
        not problems,
        f"{label} maps all {len(weight_map)} tensor(s) to the shards that hold them",
        f"{len(problems)} disagreement(s)",
    )

    # total_size is read by no loader, and producers disagree on what it
    # counts: the sum of tensor bytes, or of shard file sizes headers included
    # (compressed-tensors' save_mtp_tensors_to_checkpoint writes the latter).
    # So it is reported, never refused on.
    declared = (index.get("metadata") or {}).get("total_size")
    tensor_bytes = sum(r.nbytes for r in refs)
    if not isinstance(declared, int) or isinstance(declared, bool):
        res.note(f"{label} states no integer metadata.total_size", repr(declared))
        return
    try:
        file_bytes = sum(p.stat().st_size for p in shards)
    except OSError:
        file_bytes = None
    if declared == tensor_bytes:
        res.check(
            True,
            "metadata.total_size equals the tensor bytes "
            f"({human_bytes(tensor_bytes)})",
        )
    elif declared == file_bytes:
        res.check(
            True,
            "metadata.total_size equals the shard file sizes "
            f"({human_bytes(file_bytes)})",
        )
    else:
        res.note(
            "metadata.total_size matches neither convention",
            f"declares {declared}; tensor bytes {tensor_bytes}, shard files "
            f"{file_bytes}. No loader reads this field.",
        )


def render(res: ValidationResult, *, max_problems: int = 15, color=None) -> str:
    """Human-readable form of :func:`validate`."""
    on = colour_enabled() if color is None else bool(color)
    lines = [
        f"{c(res.path, 'magenta', enabled=on)}  "
        f"format={c(res.format or '(none)', 'magenta', enabled=on)}"
    ]
    for chk in res.checks:
        styles: tuple
        if chk.status == OK:
            styles = ("green",)
        elif chk.status == SKIP:
            styles = ("grey",)
        elif chk.status == NOTE:
            styles = ("yellow",)
        else:
            styles = ("red", "bold")
        # Pad before colouring: an escape sequence has zero display width but
        # non-zero len(), so colouring first would eat the pad and shift the
        # description column by the length of the sequence.
        marker = c(f"{chk.status:<5}", *styles, enabled=on)
        lines.append(f"  {marker} {chk.name}")
        if chk.detail:
            lines.append(f"           {chk.detail}")

    if res.problems:
        lines.append("")
        lines.append(c(f"{len(res.problems)} problem(s):", "red", "bold", enabled=on))
        for problem in res.problems[:max_problems]:
            lines.append(c(f"  - {problem}", "red", enabled=on))
        if len(res.problems) > max_problems:
            lines.append(
                c(
                    f"  ... and {len(res.problems) - max_problems} more",
                    "grey",
                    enabled=on,
                )
            )

    if res.counts:
        lines.append("")
        fields = [
            f"{c(k, 'cyan', enabled=on)}={c(v, 'bold', enabled=on)}"
            for k, v in res.counts.items()
            if k != "bytes"
        ]
        if "bytes" in res.counts:
            fields.append(
                f"{c('bytes', 'cyan', enabled=on)}="
                f"{c(human_bytes(res.counts['bytes']), 'bold', enabled=on)}"
            )
        lines.append("  ".join(fields))

    lines.append("")
    if not res.ok:
        if res.failed:
            headline = f"FAILED ({res.failed} of {res.ran} checks failed)"
        else:
            # Every `fail()` site pairs with a check, so this is defensive: a
            # refusal must never read as "0 of N checks failed".
            headline = f"FAILED ({len(res.problems)} problem(s) outside any check)"
        lines.append(c(headline, "red", "bold", enabled=on))
    elif res.skipped:
        # Skips do not affect `ok` -- a missing optional dependency is not a
        # bad checkpoint -- so they are named here, or an artifact checked on a
        # bare interpreter would read identically to a fully checked one.
        lines.append(
            c(f"PASS ({res.passed} of {res.ran} checks", "green", "bold", enabled=on)
            + c(f"; {res.skipped} SKIPPED, not run)", "grey", enabled=on)
        )
    else:
        lines.append(
            c(f"PASS ({res.passed} of {res.ran} checks)", "green", "bold", enabled=on)
        )
    return "\n".join(lines)
