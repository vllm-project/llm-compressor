# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""``llmcompressor report`` -- a manifest of what a run actually did.

Which modules were quantized, which were ignored *and by which pattern*, which
were passed through untouched, with byte totals on both sides. The resolved
ignore list is persisted in ``quantization_config.ignore``, but its
attribution is not: ``model_free_ptq`` merges ``DEFAULT_IGNORE`` into the
caller's list without recording which entries it added. ``report`` shows each
pattern's membership in the installed ``DEFAULT_IGNORE`` and what it matched.

Two compression ratios are reported, because one of them is misleading. A
whole-file ratio is governed by whatever stayed dense -- usually the vocabulary
projections, which are large and conventionally excluded -- so two users with
identical schemes see visibly different "compression ratios" purely because
their vocab sizes differ. The ratio over the quantized modules answers *did the
scheme work*; the overall one answers *how big is the download*.

The quantized-modules ratio counts **everything those modules store** on both
sides -- payload, scales, zero points, ``weight_shape`` -- because that is what
quantizing them costs. A payload-only ratio would be a fixed property of the
dtypes (exactly 2x for bf16 to fp8, 4x for bf16 to int4) and would say nothing
about the scheme. It is computed over the modules present on both sides, and
the coverage is reported.

This verb describes and never judges: on any compressed-tensors checkpoint it
can read it exits 0, whatever it finds. A checkpoint worth refusing is
``validate``'s verdict.
"""

import math
from pathlib import Path

from ._checkpoint import (
    DTYPE_BYTES,
    CheckpointError,
    find_shards,
    group_by_module,
    index_shard,
    load_config,
    read_index,
    read_int_tensor,
)
from ._config import first_match, make_resolver, matcher, parse_quantization_config
from ._formats import (
    SCALE_LEAVES,
    block_structure,
    geometry_label,
    logical_last_dim,
    packed_last_dim,
)
from ._render import c, colour_enabled, human_bytes

__all__ = ["report", "render", "SCHEMA_VERSION"]

SCHEMA_VERSION = 1

# Dtypes wide enough that leaving them untouched dominates the output size.
_WIDE_DTYPES = ("F32", "F64")


def _ratio(before, after):
    """``before / after``, or None when it would not be a meaningful number.

    ``before is None`` means not measured (no ``--src``); ``before == 0`` means
    the two directories share nothing to compare, which a warning explains.
    """
    if before is None or after is None or not before or not after:
        return None
    try:
        return float(before) / float(after)
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def _default_ignore_patterns():
    """The installed library's ``DEFAULT_IGNORE``, or None when unavailable.

    Read live rather than transcribed, so the attribution follows the library.
    It answers *membership* -- whether a pattern is one the installed library
    adds by default -- not provenance: a checkpoint produced by an older
    release, or one whose caller listed the same pattern by hand, is
    indistinguishable here.

    This is the only place the CLI imports its own parent package; it is
    optional, and the caller reaches it only when there are ignore patterns to
    attribute. The import runs with **stdout redirected to stderr**: importing
    the library configures logging and can emit a WARNING on stdout
    (``get_main_device``, on a host without an accelerator), which would land
    in front of a ``--json`` payload.
    """
    import contextlib
    import sys

    try:
        with contextlib.redirect_stdout(sys.stderr):
            from llmcompressor.entrypoints.model_free.converter import DEFAULT_IGNORE

        return tuple(DEFAULT_IGNORE)
    except Exception:
        return None


def _scan(root, *, require: bool) -> dict:
    """Header-only facts about one checkpoint directory.

    :param require: raise for a directory that is not a checkpoint at all
        (the reported one) instead of recording it as a warning (``--src``,
        whose config is never read).
    """
    root = Path(root)
    errors = []
    index = None
    try:
        index, _ = read_index(root)
    except CheckpointError as exc:
        errors.append(str(exc))
    shards, source, missing, unreferenced, outside = find_shards(root, index)
    if require and not shards and not missing and index is None:
        raise CheckpointError(f"{root}: no safetensors weight files")
    for name in missing:
        errors.append(f"the weight index names {name}, which does not exist")
    for name in outside:
        errors.append(
            f"the weight index names {name}, outside the checkpoint directory; "
            "it is not described here"
        )
    if index is not None:
        weight_map = index["weight_map"]
        odd = sorted(t for t, v in weight_map.items() if not isinstance(v, str))
        for tensor in odd:
            errors.append(
                f"the weight index maps {tensor} to {weight_map[tensor]!r}, not a "
                "file name"
            )
        if len(odd) == len(weight_map):
            errors.append("the weight index names no weight file")
    refs = []
    for shard in shards:
        try:
            refs.extend(index_shard(shard, root))
        except CheckpointError as exc:
            errors.append(str(exc))
    try:
        file_bytes = sum(s.stat().st_size for s in shards)
    except OSError:
        file_bytes = None
    return {
        "root": str(root),
        "file_bytes": file_bytes,
        "shards": [s.relative_to(root).as_posix() for s in shards],
        "shard_source": source,
        "unreferenced": unreferenced,
        "refs": refs,
        "index": index,
        "errors": errors,
    }


def _elements_per_scale(weights: dict):
    """How many weight elements one scale covers, or None.

    Defined for strategies whose scale grid has a fixed tile: group and
    tensor_group (``group_size``) and block (rows x cols). Channel and tensor
    scales cover a number of elements that depends on each module's shape.
    """
    strategy = str(weights.get("strategy") or "").lower()
    if strategy in ("group", "tensor_group"):
        return weights.get("group_size")
    if strategy == "block":
        block = block_structure(weights.get("block_structure"))
        if block and len(block) == 2 and min(block) > 0:
            return block[0] * block[1]
    return None


def _tied_head_test(module_names, match_name):
    """Return ``names_tied_head(pattern) -> bool`` for a tied model, or None.

    A model with tied word embeddings shares one tensor between the input
    embedding and ``lm_head``, and transformers' ``save_pretrained`` stores it
    once: ``remove_tied_weights_from_state_dict`` drops the tied key (the
    head) and keeps the embedding. A pattern written for the head then
    matches nothing. That excuse holds only while no head is stored at all,
    so this returns None as soon as any stored module is named ``lm_head``: a
    pattern that misses a stored head is not explained by tying.

    The head sits beside its decoder, which is not always the root: a
    checkpoint saved with nested names keeps it under the language model
    (``language_model.lm_head`` beside ``language_model.model.embed_tokens``).
    So the names tried are ``lm_head`` under every ancestor of every stored
    ``embed_tokens`` module, plus the bare ``lm_head``; an exact pattern whose
    last dotted component is ``lm_head`` names a head wherever it sits.
    """
    if any(name.rsplit(".", 1)[-1] == "lm_head" for name in module_names):
        return None
    candidates = {"lm_head"}
    for name in module_names:
        parts = name.split(".")
        if parts[-1] == "embed_tokens":
            for depth in range(len(parts)):
                candidates.add(".".join(parts[:depth] + ["lm_head"]))
    ordered = sorted(candidates)

    def names_tied_head(pattern):
        if not pattern.startswith("re:") and pattern.rsplit(".", 1)[-1] == "lm_head":
            return True
        return any(first_match(match_name, name, [pattern]) for name in ordered)

    return names_tied_head


def report(out_dir, src_dir=None) -> dict:
    """Describe what the run that produced ``out_dir`` did.

    :param src_dir: the source checkpoint. When given, the "before" bytes are
        measured rather than inferred, which is the only way the ratios are
        facts instead of estimates.
    :raises CheckpointError: when ``out_dir`` is not a compressed-tensors
        checkpoint at all.
    :returns: a JSON-serialisable dict. Pure -- prints nothing.
    """
    root = Path(out_dir)
    config = load_config(root)
    parsed = parse_quantization_config(config)
    out = _scan(root, require=True)
    src = _scan(src_dir, require=False) if src_dir else None

    warnings = list(out["errors"])
    warnings += [f"quantization_config: {p}" for p in parsed.problems]
    warnings += [
        f"pattern {p!r} does not compile: {e}"
        for p, e in dict.fromkeys(parsed.bad_patterns)
    ]
    if out["unreferenced"]:
        warnings.append(
            f"{len(out['unreferenced'])} other *.safetensors file(s) are not part "
            f"of the checkpoint and are not counted: {out['unreferenced'][:5]}"
        )
    if src is not None:
        warnings += [f"source: {e}" for e in src["errors"]]

    match_name, fallback = matcher()
    if fallback:
        warnings.append(
            "compressed_tensors is not importable here; ignore-pattern "
            "attribution uses this module's own regex dialect"
        )

    modules = group_by_module(out["refs"])
    resolve, _, _ = make_resolver(parsed, modules, match_name)

    # A pattern listed twice selects the same modules once, so attribution
    # runs over the distinct patterns, in the order they are first listed.
    patterns = list(dict.fromkeys(parsed.ignore))
    repeated = [p for p in patterns if parsed.ignore.count(p) > 1]
    if repeated:
        warnings.append(
            f"the ignore list names {len(repeated)} pattern(s) more than once, "
            f"e.g. {repeated[:3]}; each is counted once"
        )

    quantized, passthrough, ignored = [], [], []
    quantized_but_ignored = []
    attribution: dict = {}
    quantized_hits: dict = {}
    governing: dict = {}
    for name, view in sorted(modules.items()):
        matched = [p for p in patterns if first_match(match_name, name, [p])]
        if view.is_quantized:
            quantized.append(name)
            governing[name] = resolve(name)
            if matched:
                quantized_but_ignored.append(name)
            # Kept apart from the modules a pattern left dense: such a pattern
            # did match, so it must never be explained as one that matches
            # nothing.
            for pattern in matched:
                quantized_hits.setdefault(pattern, []).append(name)
            continue
        # Every matching pattern is credited, so two overlapping patterns both
        # read as live; a quantized module is never credited to a pattern.
        for pattern in matched:
            attribution.setdefault(pattern, []).append(name)
        if matched:
            ignored.append(name)
        elif view.payload is not None:
            passthrough.append(name)
    if quantized_but_ignored:
        warnings.append(
            f"{len(quantized_but_ignored)} module(s) matched by the ignore list "
            f"were quantized anyway, e.g. {quantized_but_ignored[:3]} -- see "
            "`llmcompressor validate`"
        )

    quantized_names = set(quantized)

    # Bytes. Everything a quantized module stores counts toward it; the
    # payload, quantization-parameter and remaining split is kept as well.
    out_bytes_by_module: dict = {}
    payload_bytes = qparam_bytes = quantized_other_bytes = other_bytes = 0
    for ref in out["refs"]:
        if ref.module in quantized_names:
            out_bytes_by_module[ref.module] = (
                out_bytes_by_module.get(ref.module, 0) + ref.nbytes
            )
            if ref.is_qparam:
                qparam_bytes += ref.nbytes
            elif ref.leaf in ("weight", "weight_packed"):
                payload_bytes += ref.nbytes
            else:
                quantized_other_bytes += ref.nbytes
        else:
            other_bytes += ref.nbytes
    out_total = payload_bytes + qparam_bytes + quantized_other_bytes + other_bytes

    src_total = None
    src_modules_bytes = None
    out_modules_bytes = None
    covered = 0
    if src is not None:
        src_total = sum(r.nbytes for r in src["refs"])
        src_by_module: dict = {}
        for ref in src["refs"]:
            src_by_module[ref.module] = src_by_module.get(ref.module, 0) + ref.nbytes
        shared = [n for n in quantized if n in src_by_module]
        covered = len(shared)
        src_modules_bytes = sum(src_by_module[n] for n in shared)
        out_modules_bytes = sum(out_bytes_by_module.get(n, 0) for n in shared)
        if not src["refs"]:
            warnings.append(
                f"--src {src['root']} holds no readable safetensors shards, so "
                "no before-bytes could be measured"
            )
        elif quantized and not shared:
            # With nothing quantized there is nothing to share; the layouts
            # are not shown to differ.
            warnings.append(
                f"--src {src['root']} shares no module names with the output's "
                f"{len(quantized)} quantized module(s), so the quantized-modules "
                "ratio has nothing to compare; the overall ratio is comparing "
                "two differently laid-out checkpoints"
            )
        elif covered < len(quantized):
            warnings.append(
                f"only {covered} of {len(quantized)} quantized module(s) exist "
                "under the same name in --src (fused or renamed modules, e.g. "
                "split MoE experts); the quantized-modules ratio covers those "
                f"{covered} only"
            )

    # Scale overhead: weight-scale bytes per logical weight element, against
    # what the declared tile implies. Only the weight scale itself is counted,
    # so a per-module global scale or an activation scale does not blur it.
    # Numerator and denominator are summed over the same modules: those whose
    # logical element count is known. A packed module with no usable
    # `weight_shape` tensor is measured only when its packing is decided and
    # is one this tool can invert: by the format of the one config group that
    # governs it, or, when more than one group claims it, by the packing
    # every group that quantizes weights shares, since then whichever claimant
    # governs it packs it the same way. Otherwise -- its claimants pack
    # differently, no group claims it, its group has no format of its own
    # under `mixed-precision`, or the format has no known packing -- its
    # stored width says nothing certain about K, so it is left out and
    # counted.
    packings = {
        (g.format or parsed.format, g.weight_args.get("num_bits"))
        for g in parsed.weight_groups
    }
    shared_packing = next(iter(packings)) if len(packings) == 1 else (None, None)
    payload_elements = 0
    scale_bytes = 0
    measured_scale_dtypes: set = set()
    inexact = 0
    unmeasured = []
    tiles = set()
    for name in quantized:
        view = modules[name]
        group, how = governing[name]
        weights = group.weight_args if group else {}
        if group is not None:
            fmt, num_bits = group.format or parsed.format, weights.get("num_bits")
        elif how == "ambiguous":
            fmt, num_bits = shared_packing
        else:
            fmt = num_bits = None
        shape = None
        if view.shape_tensor is not None:
            values = read_int_tensor(out["root"], view.shape_tensor)
            if values and all(isinstance(v, int) and v > 0 for v in values):
                shape = tuple(values)
        if shape is None and view.payload is not None and view.payload.shape:
            stored = view.payload.shape[-1]
            if not view.is_packed:
                shape = tuple(view.payload.shape)
            elif packed_last_dim(fmt, stored, num_bits) is not None:
                last, exact = logical_last_dim(fmt, stored, num_bits)
                if last is not None:
                    inexact += int(not exact)
                    shape = (*view.payload.shape[:-1], last)
        if not shape:
            unmeasured.append(name)
            continue
        payload_elements += math.prod(shape)
        module_scales = [
            view.tensors[leaf] for leaf in SCALE_LEAVES if leaf in view.tensors
        ]
        scale_bytes += sum(r.nbytes for r in module_scales)
        measured_scale_dtypes.update(r.dtype for r in module_scales)
        tiles.add(_elements_per_scale(weights) if group else None)

    # Every weight scale the quantized modules carry, measured or not: this is
    # what the geometry line and the byte totals describe.
    all_scale_refs = [
        r for r in out["refs"] if r.module in quantized_names and r.leaf in SCALE_LEAVES
    ]
    scale_dtypes = sorted({r.dtype for r in all_scale_refs})
    measured = scale_bytes / payload_elements if payload_elements else None
    implied = None
    tile = next(iter(tiles)) if len(tiles) == 1 else None
    if tile and len(measured_scale_dtypes) == 1:
        (dtype,) = measured_scale_dtypes
        if dtype in DTYPE_BYTES:
            implied = DTYPE_BYTES[dtype] / float(tile)
    agrees = None
    if measured is not None and implied is not None:
        agrees = math.isclose(measured, implied, rel_tol=1e-6)
    if inexact:
        warnings.append(
            f"{inexact} packed module(s) carry no weight_shape tensor, so their "
            "unpacked element count is an upper bound and the measured scale "
            "overhead is approximate"
        )
    if unmeasured:
        rest = len(quantized) - len(unmeasured)
        warnings.append(
            f"{len(unmeasured)} quantized module(s), e.g. {unmeasured[:3]}, have "
            "no logical weight shape that can be recovered here (a packed "
            "payload with no usable weight_shape tensor, and no config group "
            "whose format decides its packing); "
            + (
                f"the measured scale overhead leaves them out, covers the other "
                f"{rest}, and is approximate"
                if rest
                else "so no scale overhead is measured"
            )
        )

    index_declared = None
    if out["index"]:
        value = (out["index"].get("metadata") or {}).get("total_size")
        if isinstance(value, int) and not isinstance(value, bool):
            index_declared = value
    # Producers disagree on what total_size counts -- tensor bytes, or shard
    # file sizes headers included -- so either agrees, and which one did is
    # recorded so the two numbers are never printed as if they were one.
    index_matches = None
    if index_declared is not None:
        if index_declared == out_total:
            index_matches = "tensor_bytes"
        elif index_declared == out["file_bytes"]:
            index_matches = "file_bytes"

    passthrough_dtypes = sorted(
        {modules[n].payload.dtype for n in passthrough if modules[n].payload}
    )
    wide = [
        n
        for n in passthrough
        if modules[n].payload is not None and modules[n].payload.dtype in _WIDE_DTYPES
    ]
    if wide:
        warnings.append(
            f"{len(wide)} of {len(passthrough)} passthrough module(s) keep a "
            f"wide source dtype "
            f"({', '.join(sorted({modules[n].payload.dtype for n in wide}))}); "
            "nothing compressed them and they may dominate the output size"
        )

    # Attribution of ignore patterns. A pattern matches nothing only when it
    # matched no module at all, dense or quantized. Why such a pattern is
    # expected is decided per pattern, the tied head first: a DEFAULT_IGNORE
    # entry for lm_head that misses a tied, unstored head is explained by the
    # tying, not by the model lacking some architecture.
    defaults = _default_ignore_patterns() if patterns else ()
    known = defaults is not None and bool(patterns)
    # A vision-language checkpoint saved by transformers before v5 can carry
    # the flag only in its text_config; transformers' own LlavaConfig and
    # Qwen2_5_VLConfig read it from there in `__post_init__` whenever the
    # top-level value is false.
    text_config = config.get("text_config")
    tied = bool(config.get("tie_word_embeddings")) or (
        isinstance(text_config, dict) and bool(text_config.get("tie_word_embeddings"))
    )
    names_tied_head = _tied_head_test(modules, match_name) if tied else None
    unmatched = [
        p for p in patterns if p not in attribution and p not in quantized_hits
    ]
    unmatched_reason: dict = {}
    for pattern in unmatched:
        if names_tied_head is not None and names_tied_head(pattern):
            unmatched_reason[pattern] = "tied-lm-head"
        elif known and pattern in defaults:
            unmatched_reason[pattern] = "default-ignore"
        else:
            unmatched_reason[pattern] = None
    expected_unmatched = [p for p in unmatched if unmatched_reason[p]]

    weight_groups = [g for g in parsed.groups if g.weights]
    label = (
        geometry_label(weight_groups[0].weight_args)
        if len(weight_groups) == 1
        else (f"mixed ({len(weight_groups)} groups)" if weight_groups else None)
    )
    first_weights = weight_groups[0].weight_args if len(weight_groups) == 1 else {}

    dtype_histogram: dict = {}
    for ref in out["refs"]:
        dtype_histogram[ref.dtype] = dtype_histogram.get(ref.dtype, 0) + 1

    return {
        "schema_version": SCHEMA_VERSION,
        "out_dir": out["root"],
        "src_dir": src["root"] if src else None,
        "format": parsed.format or None,
        "geometry": {
            "label": label,
            "strategy": first_weights.get("strategy"),
            "group_size": first_weights.get("group_size"),
            "block_structure": first_weights.get("block_structure"),
            "num_bits": first_weights.get("num_bits"),
            "type": first_weights.get("type"),
            "scale_dtypes": scale_dtypes,
        },
        "modules": {
            "quantized": len(quantized),
            "passthrough": len(passthrough),
            "ignored": len(ignored),
            "total": len(modules),
            "quantized_but_ignored": len(quantized_but_ignored),
            "passthrough_dtypes": passthrough_dtypes,
            "passthrough_wide": len(wide),
        },
        "ignore": {
            "patterns": parsed.ignore,
            # Patterns listed more than once; every other key counts each
            # distinct pattern once.
            "repeated": repeated,
            # Dense modules each pattern left out of quantization.
            "matched": {p: len(v) for p, v in sorted(attribution.items())},
            # Modules each pattern matched that were quantized anyway.
            "quantized_anyway": {p: len(v) for p, v in sorted(quantized_hits.items())},
            # Patterns that matched no module, dense or quantized.
            "unmatched": unmatched,
            # The unmatched patterns that are expected to match nothing.
            "unmatched_expected": expected_unmatched,
            # Why each unmatched pattern matches nothing: "tied-lm-head" (a
            # tied head is not stored), "default-ignore" (a DEFAULT_IGNORE
            # entry for an architecture this model lacks), or null when
            # nothing here explains it.
            "unmatched_reason": unmatched_reason,
            "in_library_default": (
                sorted(p for p in patterns if p in defaults) if known else None
            ),
            "not_in_library_default": (
                sorted(p for p in patterns if p not in defaults) if known else None
            ),
            "library_default_available": (
                None if not patterns else defaults is not None
            ),
            "tied_word_embeddings": tied,
        },
        "bytes": {
            "out_total": out_total,
            "out_quantized_payload": payload_bytes,
            "out_quantized_qparams": qparam_bytes,
            "out_quantized_other": quantized_other_bytes,
            "out_other": other_bytes,
            "src_total": src_total,
            "src_quantized_modules": src_modules_bytes,
            "out_quantized_modules": out_modules_bytes,
            "quantized_modules_compared": covered if src is not None else None,
            "out_file_bytes": out["file_bytes"],
            "weight_scale_tensors": sum(r.nbytes for r in all_scale_refs),
            "index_declared_total": index_declared,
            "index_agrees": (
                None if index_declared is None else index_matches is not None
            ),
            # "tensor_bytes", "file_bytes", or null when neither agrees.
            "index_matches": index_matches,
        },
        "ratios": {
            "overall": _ratio(src_total, out_total),
            "quantized_modules": _ratio(src_modules_bytes, out_modules_bytes),
        },
        "scale_overhead": {
            "measured_bytes_per_element": measured,
            "implied_bytes_per_element": implied,
            "approximate": bool(inexact or unmeasured),
            "agrees": agrees,
            # Quantized modules left out of the measured figure, because their
            # logical weight shape cannot be recovered.
            "unmeasured_modules": len(unmeasured),
        },
        "dtypes": dict(sorted(dtype_histogram.items())),
        "shards": out["shards"],
        "shard_source": out["shard_source"],
        "warnings": warnings,
    }


def _ratio_text(value):
    return f"{value:.3f}x" if isinstance(value, float) else "not measured"


def render(rep: dict, *, color=None) -> str:
    """Human-readable form of :func:`report`."""
    on = colour_enabled() if color is None else bool(color)

    def label(text):
        return c(f"{text:<18}", "cyan", enabled=on)

    def num(value):
        return c(value, "bold", enabled=on)

    def path(value):
        return c(value, "magenta", enabled=on)

    byt = rep["bytes"]
    mod = rep["modules"]
    lines = [
        c(f"report for {rep['out_dir']}", "bold", "cyan", enabled=on),
        f"  {label('format')}: {path(rep['format'] or '(none declared)')}",
    ]

    geo = rep["geometry"]
    if geo.get("label"):
        weight = (
            f" weight={path(str(geo.get('type')) + str(geo.get('num_bits') or ''))}"
            if geo.get("type")
            else ""
        )
        lines.append(
            f"  {label('geometry')}: {path(geo['label'])}{weight} "
            f"scale={path(','.join(geo.get('scale_dtypes') or []) or '-')}"
        )

    if byt["src_total"] is not None:
        lines.append(
            f"  {label('overall')}: {num(human_bytes(byt['src_total']))} -> "
            f"{num(human_bytes(byt['out_total']))}   "
            f"({num(_ratio_text(rep['ratios']['overall']))})"
        )
    else:
        lines.append(
            f"  {label('overall')}: {num(human_bytes(byt['out_total']))} written; "
            + c("before-bytes not measured (pass --src)", "grey", enabled=on)
        )
    if rep["ratios"]["quantized_modules"] is not None:
        coverage = ""
        if byt["quantized_modules_compared"] != mod["quantized"]:
            coverage = c(
                f"  ({byt['quantized_modules_compared']} of {mod['quantized']} "
                "modules)",
                "yellow",
                enabled=on,
            )
        lines.append(
            f"  {label('quantized modules')}: "
            f"{num(human_bytes(byt['src_quantized_modules']))} -> "
            f"{num(human_bytes(byt['out_quantized_modules']))}   "
            f"({num(_ratio_text(rep['ratios']['quantized_modules']))}){coverage}"
        )
    elif byt["src_total"] is not None and not mod["quantized"]:
        lines.append(
            f"  {label('quantized modules')}: "
            + c("none (nothing was weight-quantized)", "grey", enabled=on)
        )
    elif byt["src_total"] is not None:
        lines.append(
            f"  {label('quantized modules')}: "
            + c("nothing to compare -- see the warning below", "yellow", enabled=on)
        )

    ov = rep["scale_overhead"]
    if ov["measured_bytes_per_element"] is not None:
        measured = f"{ov['measured_bytes_per_element']:.5g}"
        if ov["implied_bytes_per_element"] is None:
            lines.append(
                f"  {label('scale overhead')}: {num(measured)} B/elem"
                + (
                    c(", approximate", "yellow", enabled=on)
                    if ov["approximate"]
                    else ""
                )
                + " "
                + c(
                    "(no single fixed tile to compare against)",
                    "grey",
                    enabled=on,
                )
            )
        else:
            verdict = "agrees" if ov["agrees"] else "differs"
            if ov["approximate"]:
                verdict += " (approximate)"
            implied = f"{ov['implied_bytes_per_element']:.5g}"
            lines.append(
                f"  {label('scale overhead')}: {num(measured)} B/elem measured vs "
                f"{num(implied)} implied by the declared geometry -- "
                + c(
                    verdict,
                    "green" if ov["agrees"] and not ov["approximate"] else "yellow",
                    enabled=on,
                )
            )

    if byt["index_declared_total"] is not None:
        if byt.get("index_matches") == "file_bytes":
            compared = (
                f"declared {num(byt['index_declared_total'])} = shard file bytes "
                f"(tensor bytes {num(byt['out_total'])}) -- "
            )
        else:
            compared = (
                f"declared {num(byt['index_declared_total'])} vs measured "
                f"{num(byt['out_total'])} tensor bytes -- "
            )
        lines.append(
            f"  {label('index total_size')}: {compared}"
            + c(
                "agrees" if byt["index_agrees"] else "differs",
                "green" if byt["index_agrees"] else "yellow",
                enabled=on,
            )
        )

    lines.append(
        f"  {label('modules')}: {num(mod['quantized'])} quantized  "
        f"{num(mod['passthrough'])} passthrough  {num(mod['ignored'])} ignored"
    )

    ign = rep["ignore"]
    if ign["patterns"]:
        lines.append(f"  {label('ignore patterns')}:")
        known = ign["library_default_available"] is True
        defaults = set(ign["in_library_default"] or [])
        expected = set(ign["unmatched_expected"])
        anyway = ign.get("quantized_anyway") or {}
        # A repeated pattern is listed once, as it is counted once.
        patterns = list(dict.fromkeys(ign["patterns"]))
        # Pad before colouring: an escape sequence has zero display width but
        # non-zero len(), so colouring first eats the pad and the `->` column
        # stops lining up.
        width = max(len(p) for p in patterns)
        for pattern in patterns:
            hits = ign["matched"].get(pattern, 0)
            if known:
                origin = (
                    "in DEFAULT_IGNORE"
                    if pattern in defaults
                    else "not in DEFAULT_IGNORE"
                )
            else:
                origin = "origin unknown"
            if anyway.get(pattern):
                count = c(
                    f"{hits} module(s), {anyway[pattern]} quantized anyway",
                    "yellow",
                    enabled=on,
                )
            else:
                style = "grey" if hits or pattern in expected else "yellow"
                count = c(f"{hits} module(s)", style, enabled=on)
            lines.append(
                f"      {path(pattern.ljust(width))} -> "
                + count
                + c(f"  ({origin})", "grey", enabled=on)
            )
        if ign["library_default_available"] is False:
            lines.append(
                c(
                    "      (llmcompressor is not importable here, so DEFAULT_IGNORE "
                    "membership cannot be shown)",
                    "grey",
                    enabled=on,
                )
            )
        # Each explanation is chosen by the reason recorded for the pattern,
        # never by DEFAULT_IGNORE membership alone.
        reasons = ign.get("unmatched_reason") or {}
        in_default_unmatched = [
            p for p in ign["unmatched"] if reasons.get(p) == "default-ignore"
        ]
        tied_unmatched = [
            p for p in ign["unmatched"] if reasons.get(p) == "tied-lm-head"
        ]
        surprising = [p for p in ign["unmatched"] if p not in expected]
        if in_default_unmatched:
            lines.append(
                c(
                    f"      {len(in_default_unmatched)} DEFAULT_IGNORE pattern(s) "
                    "match nothing here, which is expected: they cover "
                    "architectures this model does not have",
                    "grey",
                    enabled=on,
                )
            )
        if tied_unmatched:
            lines.append(
                c(
                    "      lm_head is tied to the input embeddings and not stored, "
                    "so a pattern for it matches nothing",
                    "grey",
                    enabled=on,
                )
            )
        if surprising:
            lines.append(
                c(
                    (
                        f"      {len(surprising)} pattern(s) outside DEFAULT_IGNORE "
                        "match nothing here -- usually a typo or a convention "
                        "from another architecture"
                    )
                    if known
                    else f"      {len(surprising)} pattern(s) match nothing here",
                    "yellow",
                    enabled=on,
                )
            )

    if rep["warnings"]:
        lines.append("")
        lines.append(c(f"{len(rep['warnings'])} warning(s):", "yellow", enabled=on))
        for warning in rep["warnings"]:
            lines.append(c(f"  - {warning}", "yellow", enabled=on))

    return "\n".join(lines)
