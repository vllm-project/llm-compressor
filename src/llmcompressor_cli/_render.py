# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Terminal rendering helpers shared by the CLI verbs.

Deliberately dependency-free: stdlib only. The CLI's read-only verbs must stay
runnable in a *serving* environment, which is where "is this checkpoint any
good?" is actually asked, and that environment may have no torch and no
llmcompressor install at all.
"""

import os
import re
import sys

__all__ = [
    "colour_enabled",
    "c",
    "strip_ansi",
    "human_bytes",
    "SGR",
]

# Semantic palette. Keys are meanings, not colours, so a verb never names an
# escape code directly.
SGR = {
    "reset": "\033[0m",
    "bold": "\033[1m",
    "red": "\033[31m",
    "green": "\033[32m",
    "yellow": "\033[33m",
    "magenta": "\033[35m",
    "cyan": "\033[36m",
    "grey": "\033[90m",
}

_SGR_RE = re.compile(r"\x1b\[[0-9;]*m")


def colour_enabled(stream=None) -> bool:
    """Whether ANSI colour should be emitted on ``stream``.

    Precedence, matching the de-facto convention: ``NO_COLOR`` wins outright,
    then ``FORCE_COLOR``, then ``TERM=dumb``, then isatty.

    ``FORCE_COLOR`` is tri-state on purpose. The supports-color/chalk
    convention reads ``0``/``false``/``none`` as *disable*, so a bare
    truthiness test would invert ``FORCE_COLOR=0`` into forcing colour on.
    """
    if os.environ.get("NO_COLOR"):
        return False
    forced = os.environ.get("FORCE_COLOR")
    if forced is not None and forced != "":
        return forced.strip().lower() not in ("0", "false", "none", "no", "off")
    if os.environ.get("TERM") == "dumb":
        return False
    stream = stream if stream is not None else sys.stdout
    try:
        return bool(stream.isatty())
    except Exception:
        return False


def c(text, *styles: str, enabled: bool = True) -> str:
    """Wrap ``text`` in ``styles``, or return it untouched when disabled.

    When disabled the return value is ``str(text)`` and nothing else, so output
    with colour stripped is byte-identical to output generated with colour off.
    The CLI's own test suite asserts exactly that.
    """
    body = str(text)
    if not enabled or not styles:
        return body
    prefix = "".join(SGR[s] for s in styles if s in SGR)
    return f"{prefix}{body}{SGR['reset']}" if prefix else body


def strip_ansi(text: str) -> str:
    """Remove every SGR escape sequence from ``text``."""
    return _SGR_RE.sub("", text)


def human_bytes(n) -> str:
    """Render a byte count the way an operator reads it."""
    try:
        value = float(n)
    except (TypeError, ValueError):
        return "?"
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(value) < 1024.0 or unit == "TiB":
            if unit == "B":
                return f"{int(value)} {unit}"
            return f"{value:.2f} {unit}"
        value /= 1024.0
    return f"{value:.2f} TiB"
