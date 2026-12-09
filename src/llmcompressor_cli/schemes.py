# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""``llmcompressor schemes`` -- the preset vocabulary, with help.

Every fact printed here is read out of ``compressed_tensors`` at runtime.
Nothing is transcribed into a table in this file, which is the point: a
front-end that copied the preset table would go stale silently, and inside the
repository it is an import.

**Enumeration goes through the public surface.** ``quant_scheme.__all__`` is
exactly ``QuantizationScheme``, ``preset_name_to_scheme`` and
``is_preset_scheme`` -- the ``PRESET_SCHEMES`` dict itself is *not* public, so
importing it would contradict this package's own no-private-imports rule. But
``preset_name_to_scheme`` raises ``KeyError`` with ``available names: [...]``
spelled out, so asking it for an impossible name yields the full list from a
public call. Each name is then confirmed with ``is_preset_scheme`` and resolved
with ``preset_name_to_scheme``.

``PRESET_SCHEMES`` remains a last-resort fallback for the case where that
message is reworded, and when it is used the output says so.
"""

import re

from ._render import c, colour_enabled

__all__ = ["collect", "render", "SCHEMA_VERSION"]

SCHEMA_VERSION = 1

# A name no preset can have, used to provoke the enumerating error message.
_IMPOSSIBLE_NAME = "__llmcompressor_cli_probe__"

_AVAILABLE_RE = re.compile(r"available names:\s*\[(.*?)\]", re.S)


def preset_names() -> tuple:
    """Return ``(names, source)`` where source is "public" or "private".

    "public" means the names came out of ``preset_name_to_scheme``'s own error
    message and were each confirmed by ``is_preset_scheme``.
    """
    from compressed_tensors.quantization import is_preset_scheme, preset_name_to_scheme

    try:
        preset_name_to_scheme(_IMPOSSIBLE_NAME, ["Linear"])
    except Exception as exc:
        match = _AVAILABLE_RE.search(str(exc))
        if match:
            found = [
                part.strip().strip("'\"")
                for part in match.group(1).split(",")
                if part.strip()
            ]
            confirmed = sorted(n for n in found if n and is_preset_scheme(n))
            if confirmed:
                return tuple(confirmed), "public"

    # Fallback: the private dict. Reached only if the message above is
    # reworded upstream; `collect()` reports the source so the output is
    # explicit about it rather than quietly contradicting the module docstring.
    from compressed_tensors.quantization.quant_scheme import PRESET_SCHEMES

    return tuple(sorted(PRESET_SCHEMES)), "private"


def _dtype_label(args) -> str:
    """``fp8`` / ``int4`` / ``int4 asym`` for one ``QuantizationArgs``.

    compressed-tensors quantizes integers to the signed range whatever the
    symmetry; an asymmetric scheme adds a zero point, so it is labelled
    ``asym`` rather than unsigned.
    """
    if args is None:
        return "-"
    bits = getattr(args, "num_bits", None)
    kind = getattr(args, "type", "") or ""
    kind = str(getattr(kind, "value", kind)).lower()  # an enum, depending on version
    if kind.startswith("float"):
        stem = "fp"
    elif kind.startswith("int"):
        stem = "int"
    else:
        stem = kind or "?"
    label = f"{stem}{bits}" if bits is not None else stem
    if stem == "int" and getattr(args, "symmetric", True) is False:
        label += " asym"
    return label


def _geometry_label(args) -> str:
    """``group/32``, ``block/128x128``, ``channel``, ``tensor``."""
    if args is None:
        return "-"
    strategy = getattr(args, "strategy", "") or "?"
    strategy = str(getattr(strategy, "value", strategy)).lower()
    block = getattr(args, "block_structure", None)
    if block:
        try:
            return f"block/{'x'.join(str(b) for b in block)}"
        except TypeError:
            return f"block/{block}"
    group = getattr(args, "group_size", None)
    return f"{strategy}/{group}" if group else strategy


def _activation_label(args) -> str:
    """How activations are treated, which is what decides W-only vs W+A."""
    if args is None:
        return "unquantized"
    dynamic = getattr(args, "dynamic", False)
    if hasattr(dynamic, "value"):
        dynamic = dynamic.value
    kind = _dtype_label(args)
    if dynamic is True:
        return f"{kind} dynamic"
    if dynamic is False:
        return f"{kind} static"
    return f"{kind} {dynamic}"


def collect() -> dict:
    """Describe every preset ``compressed_tensors`` currently registers.

    A preset that cannot be resolved is reported with its error rather than
    dropped: silently shortening this list would misrepresent the vocabulary
    the installed version actually offers.
    """
    from compressed_tensors.quantization import preset_name_to_scheme

    names, source = preset_names()
    entries = []
    for name in names:
        row = {"name": name}
        try:
            scheme = preset_name_to_scheme(name, ["Linear"])
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"
            entries.append(row)
            continue
        weights = getattr(scheme, "weights", None)
        inputs = getattr(scheme, "input_activations", None)
        outputs = getattr(scheme, "output_activations", None)
        row.update(
            weight=_dtype_label(weights),
            geometry=_geometry_label(weights),
            activations=_activation_label(inputs),
            # Weights-only means weights are quantized and nothing else is;
            # UNQUANTIZED quantizes nothing, so it is not weights-only.
            weights_only=weights is not None and inputs is None and outputs is None,
            scale_dtype=str(getattr(weights, "scale_dtype", None) or "-"),
            # A scheme with no weight arguments has no weight symmetry at all.
            symmetric=(
                None if weights is None else bool(getattr(weights, "symmetric", True))
            ),
        )
        entries.append(row)
    return {
        "schema_version": SCHEMA_VERSION,
        "count": len(entries),
        "enumeration_source": source,
        "schemes": entries,
    }


def render(data: dict, *, info: bool = False, color=None) -> str:
    """Human-readable form of :func:`collect`.

    Without ``info`` this is one name per line, so it pipes into anything.
    """
    on = colour_enabled() if color is None else bool(color)
    entries = data.get("schemes") or []
    if not info:
        return "\n".join(e["name"] for e in entries)

    headers = ("SCHEME", "WEIGHT", "GEOMETRY", "ACTIVATIONS", "W-ONLY", "SCALE")
    rows = []
    for entry in entries:
        if "error" in entry:
            rows.append((entry["name"], "?", "?", "?", "?", entry["error"]))
            continue
        rows.append(
            (
                entry["name"],
                entry["weight"],
                entry["geometry"],
                entry["activations"],
                "yes" if entry["weights_only"] else "no",
                entry["scale_dtype"].replace("torch.", ""),
            )
        )
    widths = [
        max(len(headers[i]), max((len(r[i]) for r in rows), default=0))
        for i in range(len(headers))
    ]
    lines = [
        "  ".join(
            # The last column is not padded, so no line ends in spaces.
            c(
                h if i == len(headers) - 1 else h.ljust(widths[i]),
                "bold",
                "cyan",
                enabled=on,
            )
            for i, h in enumerate(headers)
        )
    ]
    for row in rows:
        cells = [
            c(row[0].ljust(widths[0]), "magenta", enabled=on),
            row[1].ljust(widths[1]),
            row[2].ljust(widths[2]),
            row[3].ljust(widths[3]),
            c(
                row[4].ljust(widths[4]),
                "green" if row[4] == "yes" else "grey",
                enabled=on,
            ),
            c(row[5], "grey", enabled=on),
        ]
        lines.append("  ".join(cells).rstrip())
    lines.append("")
    note = f"{data['count']} preset(s) registered by the installed compressed-tensors"
    if data.get("enumeration_source") == "private":
        note += " (enumerated via a private symbol: the public error message changed)"
    lines.append(c(note, "grey", enabled=on))
    return "\n".join(lines)
