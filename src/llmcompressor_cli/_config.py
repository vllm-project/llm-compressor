# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Reading a checkpoint's ``quantization_config`` once, defensively.

Both verbs read the same fields -- groups, targets, ignore patterns, weight
arguments -- and both must survive a config whose fields have the wrong type.
Doing it here, once, means a malformed field is reported as a finding in one
place instead of surfacing as an arithmetic error deep inside a check.

Every value is checked for type before use and normalised; a field that fails
is recorded in :attr:`ParsedConfig.problems` and treated as absent, so the
checks that depend on it skip rather than guess.
"""

import functools
import re
from dataclasses import dataclass, field

from ._checkpoint import CheckpointError, find_quantization_config
from ._formats import block_structure

__all__ = [
    "Group",
    "ParsedConfig",
    "parse_quantization_config",
    "matcher",
    "first_match",
    "make_resolver",
    "resolve_args",
]

# The quant_method compressed-tensors writes. Absent is accepted, for older
# checkpoints written before the field existed.
_CT_QUANT_METHOD = "compressed-tensors"


def _local_match_name(name: str, target: str) -> bool:
    """Fallback for ``compressed_tensors.utils.match.match_name``.

    Used only when ``compressed_tensors`` cannot be imported -- a real case on
    a torch-free box, since ``compressed_tensors.utils.match`` imports torch at
    module scope. Same dialect as upstream: ``re:`` is a regular expression
    applied with ``re.match`` (anchored at the start, not required to consume
    the whole name), and anything else is an exact match. So
    ``re:.*self_attn`` matches ``model.layers.0.self_attn.k_proj``, as it does
    upstream.
    """
    if target.startswith("re:"):
        return re.match(target[3:], name) is not None
    return name == target


def matcher():
    """Return ``(match_name, used_fallback)``."""
    try:
        from compressed_tensors.utils.match import match_name

        return match_name, False
    except Exception:
        return _local_match_name, True


@dataclass
class Group:
    """One config group, with every field type-checked."""

    gid: str
    targets: list
    weights: dict | None
    input_activations: dict | None
    output_activations: dict | None
    format: str | None
    raw: dict

    @property
    def weight_args(self) -> dict:
        return self.weights or {}

    def resolved(self, kind: str):
        """``weights``, ``input_activations`` or ``output_activations`` as
        compressed-tensors reads them, through :func:`resolve_args`, from the
        group as written. Cached per group, since every module it governs asks.
        """
        cache = self.__dict__.setdefault("_resolved", {})
        if kind not in cache:
            cache[kind] = resolve_args(self.raw.get(kind))
        return cache[kind]


@dataclass
class ParsedConfig:
    qconfig: dict
    key: str
    format: str
    groups: list
    ignore: list
    kv_cache_scheme: dict | None
    problems: list = field(default_factory=list)
    bad_patterns: list = field(default_factory=list)

    @property
    def weight_groups(self) -> list:
        return [g for g in self.groups if g.weights]

    def name_and_class_targets(self, module_names) -> tuple:
        """Split every group's targets into name targets and class targets.

        A target is a *name* when it is a ``re:`` pattern or the exact name of
        a module present in this checkpoint; anything else (``Linear``,
        ``LlamaAttention``) names a class, which a checkpoint does not record.
        """
        names, classes = {}, {}
        for g in self.groups:
            names[g.gid] = [
                t for t in g.targets if t.startswith("re:") or t in module_names
            ]
            classes[g.gid] = [t for t in g.targets if t not in names[g.gid]]
        return names, classes


def _is_int(value) -> bool:
    # bool is an int subclass, and a JSON `true` is not a count.
    return isinstance(value, int) and not isinstance(value, bool)


def _positive_int(value):
    return value if _is_int(value) and value > 0 else None


# compressed-tensors' spelling of "one group per output channel": group_size -1.
_CHANNEL_GROUP_SIZE = -1


def _normalise_args(where: str, args, problems: list):
    """Type-check one QuantizationArgs block. Returns a cleaned dict or None."""
    if args is None:
        return None
    if not isinstance(args, dict):
        problems.append(f"{where} is {type(args).__name__}, not an object")
        return None
    out = dict(args)
    # compressed-tensors' QuantizationArgs declares `type` as an enum of
    # strings, so a non-string value read from config.json is refused there.
    qtype = args.get("type")
    if qtype is not None and not isinstance(qtype, str):
        problems.append(f"{where}.type is {qtype!r}, not a string")
        out["type"] = None
    strategy = args.get("strategy")
    if strategy is not None and not isinstance(strategy, str):
        problems.append(f"{where}.strategy is {strategy!r}, not a string")
        out["strategy"] = None
        strategy = None
    num_bits = args.get("num_bits")
    if num_bits is not None and _positive_int(num_bits) is None:
        problems.append(f"{where}.num_bits is {num_bits!r}, not a positive integer")
        out["num_bits"] = None
    # QuantizationArgs.validate_group refuses only an integer below -1, and -1
    # is the channel strategy's spelling, as that validator's own error message
    # says: validate_model_after infers strategy "channel" from it when none is
    # given, and the -1 is serialised back to config.json as it was. It is
    # normalised to None here, with that inference applied, so nothing
    # downstream reads -1 as a group of that many elements. Whether 0, or a
    # size the strategy does not accept, is legal is compressed-tensors' own
    # validator's call, which `validate` runs separately.
    group_size = args.get("group_size")
    if group_size is not None:
        if not _is_int(group_size) or group_size < _CHANNEL_GROUP_SIZE:
            problems.append(
                f"{where}.group_size is {group_size!r}, not an integer of at "
                "least -1"
            )
            out["group_size"] = None
        elif group_size == _CHANNEL_GROUP_SIZE:
            out["group_size"] = None
            if strategy is None:
                out["strategy"] = "channel"
    block = args.get("block_structure")
    if block is not None:
        parsed = block_structure(block)
        if not parsed or len(parsed) != 2 or min(parsed) <= 0:
            problems.append(
                f"{where}.block_structure is {block!r}, not two positive integers"
            )
            out["block_structure"] = None
        else:
            out["block_structure"] = list(parsed)
    return out


def resolve_args(args):
    """One QuantizationArgs block with compressed-tensors' own defaults applied.

    Read through ``QuantizationArgs.model_validate`` when compressed_tensors is
    importable, so every default is upstream's -- ``dynamic=False``,
    ``symmetric=True``, ``type="int"``, ``num_bits=8``, and the strategy
    ``validate_model_after`` infers from ``group_size``. Returns the
    ``model_dump(mode="json")`` dict, or None when ``args`` is absent or
    upstream refuses it; what a refused block registers cannot be derived, and
    the refusal itself is reported by the config-parse check.
    """
    if not isinstance(args, dict):
        return None
    try:
        from compressed_tensors.quantization import QuantizationArgs
    except Exception:
        return _resolve_locally(args)
    try:
        return QuantizationArgs.model_validate(args).model_dump(mode="json")
    except Exception:
        return None


# Mirrors compressed_tensors.quantization.QuantizationStrategy. Used only when
# that enum cannot be imported; a strategy outside it is refused, as upstream
# refuses it.
_STRATEGIES = frozenset(
    {"tensor", "channel", "group", "block", "token", "tensor_group", "attn_head"}
)


def _block_pair(value):
    """``block_structure`` as ``validate_block_structure`` accepts it -- two
    positive ints, or the ``"AxB"`` string -- as a list, or None."""
    if isinstance(value, str):
        try:
            value = [int(part) for part in value.split("x")]
        except ValueError:
            return None
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        return None
    if not all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in value):
        return None
    return list(value)


def _resolve_locally(args: dict):
    """:func:`resolve_args` without compressed_tensors.

    Applies the field defaults of ``QuantizationArgs``; the lower-casing, the
    ``group_size`` floor and the ``block_structure`` form of its
    ``mode="before"`` field validators; and the strategy inference and the
    refusals of its ``validate_model_after``. Also returns None for a value
    pydantic would coerce rather than take as written (``"8"`` for 8, ``1``
    for True), so a caller derives nothing from a reading that might differ
    from upstream's. Fields not read here pass through unchecked, where
    upstream refuses any field it does not define.
    """
    out = dict(args)
    num_bits = out.get("num_bits", 8)
    if _positive_int(num_bits) is None:
        return None
    qtype = out.get("type", "int")
    if not isinstance(qtype, str) or qtype.lower() not in ("int", "float"):
        return None
    qtype = qtype.lower()
    symmetric = out.get("symmetric", True)
    if not isinstance(symmetric, bool):
        return None
    group_size = out.get("group_size")
    if group_size is not None and (
        not isinstance(group_size, int)
        or isinstance(group_size, bool)
        or group_size < -1
    ):
        return None
    block = out.get("block_structure")
    if block is not None:
        block = _block_pair(block)
        if block is None:
            return None
    strategy = out.get("strategy")
    if strategy is None:
        if group_size is None:
            strategy = "tensor"
        elif group_size > 0:
            strategy = "group"
        elif group_size == -1:
            strategy = "channel"
        else:
            return None
    elif isinstance(strategy, str) and strategy.lower() in _STRATEGIES:
        strategy = strategy.lower()
    else:
        return None
    dynamic = out.get("dynamic", False)
    if isinstance(dynamic, str):
        dynamic = dynamic.lower()
        if dynamic != "local":
            return None
    elif not isinstance(dynamic, bool):
        return None
    # The refusals of `validate_model_after`.
    if strategy == "token" and not dynamic:
        return None
    grouped = strategy in ("group", "tensor_group")
    if grouped and not (group_size and group_size > 0):
        return None
    if not grouped and group_size is not None and group_size > 0:
        return None
    if (strategy == "block") != (block is not None):
        return None
    if dynamic and strategy not in ("token", "tensor", "tensor_group", "group"):
        return None
    if dynamic == "local" and strategy != "tensor_group":
        return None
    # With no zp_dtype it defaults one: fp8 for a 4- or 6-bit float, else
    # `pytorch_dtype()`, which raises for a float other than 8 bits.
    if out.get("zp_dtype") is None and qtype == "float" and num_bits not in (4, 6, 8):
        return None
    out.update(
        num_bits=num_bits,
        type=qtype,
        symmetric=symmetric,
        group_size=group_size,
        block_structure=block,
        strategy=strategy,
        dynamic=dynamic,
    )
    return out


def _string_list(where: str, value, problems: list) -> list:
    if value is None:
        return []
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        problems.append(f"{where} is {value!r}, not a list of strings")
        return []
    return list(value)


def parse_quantization_config(config: dict) -> ParsedConfig:
    """Find, type-check and normalise a checkpoint's quantization config.

    :raises CheckpointError: when there is no quantization config at all, when
        it is not an object, or when its ``quant_method`` says it is not a
        compressed-tensors checkpoint. Those are "not something this tool
        validates" (exit 1), as distinct from a compressed-tensors checkpoint
        with a defect (exit 3).
    """
    qconfig, key = find_quantization_config(config)
    if qconfig is None:
        raise CheckpointError(
            "config.json carries no quantization_config: nothing here was "
            "quantized, so there is nothing to check"
        )
    if not isinstance(qconfig, dict):
        raise CheckpointError(
            f"config.json {key} is {type(qconfig).__name__}, not an object"
        )
    quant_method = qconfig.get("quant_method")
    if quant_method is not None and quant_method != _CT_QUANT_METHOD:
        raise CheckpointError(
            f"quant_method is {quant_method!r}: these verbs cover "
            f"compressed-tensors checkpoints (quant_method {_CT_QUANT_METHOD!r})"
        )

    problems: list = []
    fmt = qconfig.get("format")
    if fmt is not None and not isinstance(fmt, str):
        problems.append(f"format is {fmt!r}, not a string")
        fmt = None

    groups = []
    raw_groups = qconfig.get("config_groups")
    if raw_groups is None:
        raw_groups = {}
    if not isinstance(raw_groups, dict):
        problems.append(f"config_groups is {type(raw_groups).__name__}, not an object")
        raw_groups = {}
    for gid, raw in raw_groups.items():
        where = f"config_groups.{gid}"
        if not isinstance(raw, dict):
            problems.append(f"{where} is {type(raw).__name__}, not an object")
            continue
        gfmt = raw.get("format")
        if gfmt is not None and not isinstance(gfmt, str):
            problems.append(f"{where}.format is {gfmt!r}, not a string")
            gfmt = None
        groups.append(
            Group(
                gid=str(gid),
                targets=_string_list(f"{where}.targets", raw.get("targets"), problems),
                weights=_normalise_args(
                    f"{where}.weights", raw.get("weights"), problems
                ),
                input_activations=_normalise_args(
                    f"{where}.input_activations", raw.get("input_activations"), problems
                ),
                output_activations=_normalise_args(
                    f"{where}.output_activations",
                    raw.get("output_activations"),
                    problems,
                ),
                format=gfmt,
                raw=raw,
            )
        )

    ignore = _string_list("ignore", qconfig.get("ignore"), problems)
    kv = qconfig.get("kv_cache_scheme")
    if kv is not None and not isinstance(kv, dict):
        problems.append(f"kv_cache_scheme is {type(kv).__name__}, not an object")
        kv = None

    # A `re:` pattern that does not compile is an error to every upstream
    # matcher, so it is a defect here rather than a pattern that matches
    # nothing. `re.error` is not the only way compiling fails: a repeat count
    # beyond the engine's limit raises OverflowError, and deep enough
    # parenthesis nesting raises RecursionError.
    bad_patterns = []
    for pattern in ignore + [t for g in groups for t in g.targets]:
        if pattern.startswith("re:"):
            try:
                re.compile(pattern[3:])
            except re.error as exc:
                bad_patterns.append((pattern, str(exc)))
            except Exception as exc:
                bad_patterns.append((pattern, f"{type(exc).__name__}: {exc}"))

    return ParsedConfig(
        qconfig=qconfig,
        key=key,
        format=fmt or "",
        groups=groups,
        ignore=ignore,
        kv_cache_scheme=kv,
        problems=problems,
        bad_patterns=bad_patterns,
    )


@functools.lru_cache(maxsize=None)
def _compiles(pattern: str) -> bool:
    try:
        re.compile(pattern[3:])
    except Exception:
        return False
    return True


def first_match(match_name, name: str, patterns) -> str:
    """The first pattern matching ``name``, or "" when none does. A pattern
    that does not compile matches nothing here; it is reported separately.

    Such a pattern is passed over before ``match_name`` sees it: ``re`` caches
    only what compiled, so every call would otherwise repeat the failed
    compile, and a RecursionError from deep nesting costs milliseconds each
    time -- once per module per pattern.
    """
    for pattern in patterns:
        if pattern.startswith("re:") and not _compiles(pattern):
            continue
        try:
            if match_name(name, pattern):
                return pattern
        except Exception:
            continue
    return ""


def _target_precedence(target: str):
    """The order ``compressed_tensors.utils.match.match_targets`` tries targets
    in: exact strings before ``re:`` patterns, and each kind sorted by string.
    Upstream tests ``"re:" in target`` here, not ``startswith``, and so does
    this key."""
    return ("re:" in target, target)


def make_resolver(parsed: ParsedConfig, module_names, match_name):
    """Return ``resolve(module) -> (group | None, how)``.

    Follows the scheme compressed-tensors assigns a module at load time.
    ``apply_quantization_config`` collects every group's targets into one
    ``target -> scheme`` map in config order, so a target string listed by two
    groups belongs to the later one. ``match_targets`` then orders the targets
    that select the module -- names (exact strings, then ``re:`` patterns,
    each sorted by string) before classes -- and ``_scheme_from_targets``
    takes the first. vLLM's ``find_matched_target`` also tries the module's
    name before its class, but takes the first matching target in config
    order rather than in sorted order; the two agree whenever the name
    targets that select the module all belong to one group.

    ``how`` is "name" when any name target selects the module, and the group
    is the one that target belongs to. A checkpoint does not record module
    classes, so when no name target does, the answer is "class" if every
    class-name target belongs to one group (which then governs the module if
    any of them selects it), "none" if there are no class-name targets, and
    "ambiguous" if they belong to several groups.
    """
    names_by_gid, classes_by_gid = parsed.name_and_class_targets(set(module_names))
    owner: dict = {}
    for g in parsed.groups:
        for target in g.targets:
            owner[target] = g
    ordered = sorted(owner, key=_target_precedence)
    class_targets = {t for ts in classes_by_gid.values() for t in ts}
    classed: dict = {}
    for target in ordered:
        if target in class_targets:
            classed.setdefault(owner[target].gid, owner[target])

    def resolve(module):
        # A class-name target matches by name only if a module carries exactly
        # that name, as upstream's match_name does for it too, so trying every
        # target here is the name pass of match_targets.
        hit = first_match(match_name, module, ordered)
        if hit:
            return owner[hit], "name"
        if len(classed) == 1:
            return next(iter(classed.values())), "class"
        return None, "none" if not classed else "ambiguous"

    return resolve, names_by_gid, classes_by_gid
