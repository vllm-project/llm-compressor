# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""``llmcompressor`` -- the command-line front-end.

Read-only verbs over compressed-tensors checkpoints: ``validate``, ``report``
and ``schemes``. They carry no accuracy policy and write nothing.
Experimental: argument names, output and the ``--json`` payload may change
without a deprecation period.

Two structural rules make this safe to carry:

* **Nothing inside the library imports this package.** The dependency points
  out of the library, never into it, which preserves the maintainers' freedom
  to refactor regardless of how widely the front-end is used. The console
  script names ``llmcompressor_cli.main:main``, a package that exists only to
  be a front-end, so the script names no library module -- unlike the six
  scripts removed in #1144, which all named
  ``llmcompressor.transformers.finetune.text_generation``.
* **Public symbols only.** Every imported name is in the ``__all__`` of the
  module that defines it, and a check that would need a private one is
  skipped rather than reached for. Preset enumeration is the one place that
  takes care: ``PRESET_SCHEMES`` is not in ``quant_scheme.__all__``, so
  :mod:`llmcompressor_cli.schemes` reads the names out of
  ``preset_name_to_scheme``'s own error message and confirms each with
  ``is_preset_scheme``, falling back to the dict only if that message changes
  -- and saying so in its output when it does.

Exit codes are a contract:

* ``0`` -- ran, and the checkpoint passed (``report``: ran)
* ``1`` -- usage error, a directory that is not a compressed-tensors
  checkpoint, or an internal error; always a one-line message on stderr
* ``3`` -- the checkpoint exists and failed validation: do not serve it

``2`` is deliberately not used, including for usage errors, which argparse
would otherwise report as 2. It is reserved for a refusal *before* anything is
written, which no read-only verb can produce.
"""

import argparse
import json
import math
import os
import sys

from ._render import colour_enabled

__all__ = ["main", "build_parser"]

EXIT_OK = 0
EXIT_USAGE = 1
EXIT_INVALID_ARTIFACT = 3

_EPILOG = """\
exit codes:
  0  ran and passed
  1  usage error, or not a compressed-tensors checkpoint
  3  validated and FAILED -- the checkpoint exists, do not serve it

Every verb accepts --json for a versioned, machine-readable payload.
"""


class _Parser(argparse.ArgumentParser):
    """An ArgumentParser whose usage errors exit 1, as documented."""

    def error(self, message):
        self.print_usage(sys.stderr)
        self.exit(EXIT_USAGE, f"{self.prog}: error: {message}\n")


def _positive_finite(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number") from None
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError(f"{text!r} is not a positive finite number")
    return value


def _non_negative_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not an integer") from None
    if value < 0:
        raise argparse.ArgumentTypeError(f"{text!r} is negative")
    return value


def _version() -> str:
    """The installed version, read from distribution metadata.

    Not ``from llmcompressor.version import __version__``: that import
    executes ``llmcompressor/__init__.py``, which pulls in the entrypoints and
    therefore ``datasets``, and ``--version`` should work wherever the CLI is
    installed.
    """
    try:
        from importlib.metadata import PackageNotFoundError, version

        try:
            return version("llmcompressor")
        except PackageNotFoundError:
            return "unknown (not installed as a distribution)"
    except Exception:
        return "unknown"


def build_parser() -> argparse.ArgumentParser:
    parser = _Parser(
        prog="llmcompressor",
        description=(
            "Inspect compressed-tensors checkpoints from the shell. Read-only: "
            "nothing here writes or quantizes. Experimental: arguments and "
            "output may change between releases."
        ),
        epilog=_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--version", action="version", version=f"llm-compressor {_version()}"
    )
    subparsers = parser.add_subparsers(
        dest="verb", metavar="VERB", parser_class=_Parser
    )

    validate = subparsers.add_parser(
        "validate",
        help="acceptance-test an emitted checkpoint",
        description=(
            "Read a checkpoint back and report whether it is loadable, "
            "self-consistent and numerically plausible. A check that cannot "
            "run, or that the checkpoint does not contain enough information "
            "to decide, is named, counted as skipped, and excluded from the "
            "pass count."
        ),
    )
    validate.add_argument("checkpoint", help="directory to validate")
    validate.add_argument(
        "--json", action="store_true", help="emit the result as JSON on stdout"
    )
    validate.add_argument(
        "--no-dequantize",
        action="store_true",
        help="skip the one check that reads tensor data through torch",
    )
    validate.add_argument(
        "--max-abs",
        type=_positive_finite,
        default=1e4,
        metavar="X",
        help="largest plausible |weight| after dequantization (default: 1e4)",
    )
    validate.add_argument(
        "--max-problems",
        type=_non_negative_int,
        default=15,
        metavar="N",
        help="how many problems to print; --json always carries all (default: 15)",
    )

    report = subparsers.add_parser(
        "report",
        help="what did that run actually do?",
        description=(
            "Describe an emitted checkpoint: which modules were quantized, "
            "ignored (and by which pattern) or passed through, with byte totals "
            "and both compression ratios."
        ),
    )
    report.add_argument("checkpoint", help="directory to describe")
    report.add_argument(
        "--src",
        metavar="DIR",
        default=None,
        help="the source checkpoint, so the before-bytes are measured, not inferred",
    )
    report.add_argument(
        "--json", action="store_true", help="emit the report as JSON on stdout"
    )

    schemes = subparsers.add_parser(
        "schemes",
        help="list the preset quantization schemes",
        description=(
            "Print the presets the installed compressed-tensors registers, read "
            "live through its public API (preset_name_to_scheme and "
            "is_preset_scheme), never transcribed."
        ),
    )
    schemes.add_argument(
        "--info", action="store_true", help="print a table instead of bare names"
    )
    schemes.add_argument(
        "--json", action="store_true", help="emit the table as JSON on stdout"
    )

    return parser


def _finite(value):
    """``value`` with every NaN or infinite float replaced by None.

    JSON has no spelling for them; ``json.dumps`` would write the bare tokens
    ``NaN`` and ``Infinity``, which strict parsers such as ``jq`` and
    ``JSON.parse`` reject, losing the whole payload over one field.
    """
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _finite(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite(v) for v in value]
    return value


def _json(payload) -> str:
    return (
        json.dumps(
            _finite(payload), indent=2, sort_keys=True, default=str, allow_nan=False
        )
        + "\n"
    )


def _run_validate(args):
    from .validate import render, validate

    result = validate(
        args.checkpoint, dequantize=not args.no_dequantize, max_abs=args.max_abs
    )
    if args.json:
        text = _json(result.to_dict())
    else:
        text = (
            render(
                result,
                max_problems=args.max_problems,
                color=colour_enabled(sys.stdout),
            )
            + "\n"
        )
    return text, EXIT_OK if result.ok else EXIT_INVALID_ARTIFACT


def _run_report(args):
    from ._checkpoint import CheckpointError
    from .report import render, report

    if args.src is not None and not os.path.isdir(args.src):
        raise CheckpointError(f"--src {args.src}: no such directory")
    payload = report(args.checkpoint, src_dir=args.src)
    if args.json:
        text = _json(payload)
    else:
        text = render(payload, color=colour_enabled(sys.stdout)) + "\n"
    # `report` describes; it does not judge. A checkpoint worth refusing is
    # `validate`'s verdict.
    return text, EXIT_OK


def _run_schemes(args):
    from ._checkpoint import CheckpointError
    from .schemes import collect, render

    try:
        data = collect()
    except Exception as exc:
        raise CheckpointError(
            f"cannot read the preset table ({type(exc).__name__}: {exc}); is "
            "compressed-tensors installed?"
        ) from exc
    if args.json:
        text = _json(data)
    else:
        text = render(data, info=args.info, color=colour_enabled(sys.stdout)) + "\n"
    return text, EXIT_OK


_VERBS = {
    "validate": _run_validate,
    "report": _run_report,
    "schemes": _run_schemes,
}


def _silence_stdout():
    """Point stdout's file descriptor at /dev/null so the interpreter's final
    flush cannot raise a second BrokenPipeError after the reader has gone.

    A stdout replaced by an object with no file descriptor -- a test runner's
    capture, an embedding host -- has nothing to redirect, and is left alone.
    """
    try:
        fd = sys.stdout.fileno()
    except (AttributeError, OSError, ValueError):
        return
    try:
        devnull = os.open(os.devnull, os.O_WRONLY)
    except OSError:
        return
    try:
        os.dup2(devnull, fd)
    except OSError:
        pass
    finally:
        os.close(devnull)


def _escape_unencodable(streams) -> list:
    """Make each stream write ``\\uXXXX`` for a character its encoding lacks.

    Output quotes text taken from the checkpoint and from the command line,
    and either can hold what no encoding can write: a lone surrogate decoded
    from a JSON escape such as ``"\\ud800"``, or the one Python substitutes
    for each non-UTF-8 byte of a command-line path (``surrogateescape``, as
    ``os.fsdecode`` does). Under ``strict``, the handler Python gives stdout
    in a UTF-8 locale such as en_US.UTF-8, either is a UnicodeEncodeError and
    a traceback. Returns what to restore, as ``(stream, previous_errors)``.
    """
    restore = []
    for stream in streams:
        try:
            previous = stream.errors
            stream.reconfigure(errors="backslashreplace")
        except (AttributeError, ValueError, OSError):
            continue
        restore.append((stream, previous))
    return restore


def main(argv=None) -> int:
    restore = _escape_unencodable((sys.stdout, sys.stderr))
    try:
        return _main(argv)
    finally:
        for stream, previous in restore:
            try:
                stream.reconfigure(errors=previous)
            except (AttributeError, ValueError, OSError):
                pass


def _main(argv) -> int:
    from ._checkpoint import CheckpointError

    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return exc.code if isinstance(exc.code, int) else EXIT_USAGE
    if not args.verb:
        parser.print_help()
        return EXIT_USAGE

    prefix = f"llmcompressor {args.verb}"
    try:
        text, code = _VERBS[args.verb](args)
    except (CheckpointError, OSError, UnicodeDecodeError) as exc:
        # The verbs convert OSError and UnicodeDecodeError into CheckpointError
        # where they arise, except PermissionError: a file the invoking user
        # may not read says nothing about the artifact, so it is an
        # environment error and arrives here as itself. All three are caught
        # so that the exit-1 contract -- one line on stderr, never a
        # traceback -- holds everywhere.
        if isinstance(exc, OSError) and exc.filename and exc.strerror:
            message = f"{exc.filename}: {exc.strerror}"
        else:
            message = str(exc)
        print(f"{prefix}: {message}", file=sys.stderr)
        return EXIT_USAGE
    except KeyboardInterrupt:
        print(f"{prefix}: interrupted", file=sys.stderr)
        return 130
    except Exception as exc:
        print(
            f"{prefix}: internal error ({type(exc).__name__}: {exc}); this is a "
            "bug in llmcompressor_cli, please report it",
            file=sys.stderr,
        )
        return EXIT_USAGE

    # The verdict is computed before anything is written, so a reader that
    # closes the pipe early (`validate --json | head`) cannot change it.
    try:
        sys.stdout.write(text)
        sys.stdout.flush()
    except BrokenPipeError:
        _silence_stdout()
    except UnicodeEncodeError as exc:
        # Reached only on a stream that could not be reconfigured above.
        sys.stderr.write(
            f"{prefix}: cannot write the output in the "
            f"{sys.stdout.encoding or 'stream'} encoding ({exc.reason})\n"
        )
        return EXIT_USAGE
    return code


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
