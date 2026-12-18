# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""The verbs where their optional dependencies do not import.

``validate`` and ``report`` read shard headers and quantization parameters in
pure Python, so they run without ``compressed-tensors`` -- and therefore
without torch and transformers, which it imports -- and without
``llmcompressor``. ``schemes`` does not: it reads the preset table out of
compressed-tensors.

Each degraded run is a real subprocess whose first act is to install an import
blocker, so importing a blocked package raises ``ModuleNotFoundError`` as
importing an absent one does, however the interpreter running the suite is
configured; a blocked package imported before the blocker stops the run
rather than leaking through. The verdict of every degraded run is compared
with the same checkpoint validated in full: a degraded run may skip a check,
but a check that reads ``ok`` there must read ``ok`` in full, and every
refusal it makes must be one the full run makes too.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from .conftest import (
    LAYOUTS,
    SCALE_NAN_BYTE,
    VALID_LAYOUTS,
    build_config,
    dense_module,
    make_checkpoint,
    quantized_module,
    write_safetensors,
)

EXIT_OK = 0
EXIT_USAGE = 1
EXIT_INVALID_ARTIFACT = 3

#: Everything ``compressed-tensors`` needs, and the library itself.
HEAVY = ("torch", "compressed_tensors", "transformers", "llmcompressor")

#: The checks that call into compressed-tensors, and only those.
NEEDS_COMPRESSED_TENSORS = (
    "compressed-tensors parses this quantization_config",
    "every quantized module carries the tensors its format requires",
    "dequantize a sample module",
)

DIALECT_NOTE = "name matching uses this module's own regex dialect"
BUILT_IN_FORMATS = " (compared against a built-in list)"

# Installs the blocker before anything else runs, then hands over to the CLI
# exactly as ``python -m llmcompressor_cli`` would. A blocked package raises
# ModuleNotFoundError, which is what an absent one raises.
_LAUNCHER = """\
import importlib.abc, runpy, sys

blocked = tuple(sys.argv.pop(1).split(","))
early = sorted(m for m in sys.modules if m.split(".")[0] in blocked)
if early:
    print("imported before the blocker: " + ", ".join(early), file=sys.stderr)
    raise SystemExit(99)


class Blocker(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in blocked:
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)
        return None


sys.meta_path.insert(0, Blocker())
runpy.run_module("llmcompressor_cli", run_name="__main__", alter_sys=True)
"""


def run_without(blocked, *args):
    """Run the CLI in a fresh interpreter where ``blocked`` cannot import."""
    env = dict(os.environ)
    env.pop("FORCE_COLOR", None)
    env.update({"NO_COLOR": "1", "PYTHONIOENCODING": "utf-8"})
    return subprocess.run(
        [sys.executable, "-c", _LAUNCHER, ",".join(blocked), *args],
        capture_output=True,
        text=True,
        env=env,
    )


def degraded_validate(root, *extra, blocked=HEAVY):
    proc = run_without(blocked, "validate", str(root), *extra, "--json")
    assert proc.returncode in (EXIT_OK, EXIT_INVALID_ARTIFACT), proc.stderr
    assert "Traceback" not in proc.stderr, proc.stderr
    payload = json.loads(proc.stdout)
    assert (proc.returncode == EXIT_OK) is payload["ok"]
    return payload


def full_validate(root, **kwargs):
    """The same checkpoint, validated where every dependency imports."""
    from llmcompressor_cli.validate import validate

    return validate(root, **kwargs).to_dict()


def statuses(payload):
    return {c["name"]: c["status"] for c in payload["checks"]}


def by_name(payload, name):
    found = [c for c in payload["checks"] if c["name"] == name]
    assert len(found) == 1, (name, payload["checks"])
    return found[0]


def assert_degraded_only_loses_checks(full, degraded):
    """A degraded run may skip; it may never pass or refuse differently.

    Every check of the degraded run is either one of the three that need
    compressed-tensors, recorded as a skip naming why; the regex-dialect
    note; or a check the full run also made, under the same name and with the
    same status -- the format check excepted, whose name says what it
    compared against.
    """
    full_status = statuses(full)
    seen_skips = []
    for check in degraded["checks"]:
        name, status = check["name"], check["status"]
        if name in NEEDS_COMPRESSED_TENSORS:
            assert status == "skip", check
            assert "compressed_tensors" in check["detail"], check
            seen_skips.append(name)
            continue
        if name == DIALECT_NOTE:
            assert status == "note", check
            continue
        if name.endswith(BUILT_IN_FORMATS):
            name = name[: -len(BUILT_IN_FORMATS)]
        assert full_status.get(name) == status, (check, full["checks"])
    assert sorted(seen_skips) == sorted(NEEDS_COMPRESSED_TENSORS)
    assert set(degraded["problems"]) <= set(full["problems"])
    assert degraded["counts"] == full["counts"]


def one_module_checkpoint(root, tensors, config=None):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    write_safetensors(root / "model.safetensors", tensors)
    (root / "config.json").write_text(json.dumps(config or build_config(ignore=[])))
    return root


# ----------------------------------------------------------------- validate --


@pytest.mark.parametrize("layout", VALID_LAYOUTS)
def test_validate_runs_without_compressed_tensors_and_names_what_it_skipped(
    layout, tmp_path
):
    root = make_checkpoint(tmp_path / layout, layout=layout)
    proc = run_without(HEAVY, "validate", str(root))
    assert proc.returncode == EXIT_OK, proc.stdout + proc.stderr
    assert proc.stderr == ""
    for name in NEEDS_COMPRESSED_TENSORS:
        assert f"skip  {name}" in proc.stdout
    assert DIALECT_NOTE in proc.stdout
    assert "No module named 'compressed_tensors'" in proc.stdout

    degraded = degraded_validate(root)
    full = full_validate(root)
    skipped = full["summary"]["skipped"] + 3
    assert proc.stdout.rstrip().endswith(f"; {skipped} SKIPPED, not run)")
    assert_degraded_only_loses_checks(full, degraded)
    fmt = f"format {LAYOUTS[layout].fmt!r} is a known compression format"
    assert by_name(degraded, fmt + BUILT_IN_FORMATS)["status"] == "ok"
    assert degraded["summary"]["skipped"] == full["summary"]["skipped"] + 3
    assert degraded["summary"]["passed"] == full["summary"]["passed"] - 3


def _nan_scale(tmp_path):
    return make_checkpoint(tmp_path / "nan", scale_byte=SCALE_NAN_BYTE)


def _quantized_but_ignored(tmp_path):
    tensors = quantized_module("model.layers.0.mlp.down_proj")
    tensors.update(quantized_module("lm_head"))
    return one_module_checkpoint(tmp_path / "ignored", tensors, build_config())


def _selected_by_name_left_dense(tmp_path):
    return make_checkpoint(
        tmp_path / "in-scope",
        targets=[r"re:.*(mlp|self_attn).*"],
        extra_tensors=dense_module("model.layers.9.mlp.up_proj"),
    )


def _near_miss_format(tmp_path):
    return make_checkpoint(
        tmp_path / "case", config=build_config(fmt="MXFP8-Quantized")
    )


def _over_wide_scale_grid(tmp_path):
    tensors = quantized_module("model.layers.0.mlp.down_proj")
    tensors["model.layers.0.mlp.down_proj.weight_scale"] = (
        "U8",
        (8, 128),
        b"\x7f" * 1024,
    )
    return one_module_checkpoint(tmp_path / "over-wide", tensors)


@pytest.mark.parametrize(
    "build,needle",
    [
        # the qparam scan, through its pure-Python decoder
        (_nan_scale, "non-finite value(s), first at flat index"),
        # the fallback matcher, against the ignore list and the targets
        (_quantized_but_ignored, "quantized, but the config's ignore list matches"),
        (_selected_by_name_left_dense, "selected by name in the config's targets"),
        # the built-in copy of CompressionFormat
        (_near_miss_format, "format 'MXFP8-Quantized' is not a compression format"),
        # the scale-geometry ladder
        (_over_wide_scale_grid, "weight_scale is [8, 128]"),
    ],
    ids=[
        "nan-scale",
        "quantized-but-ignored",
        "selected-by-name-left-dense",
        "near-miss-format",
        "over-wide-scale-grid",
    ],
)
def test_checks_that_need_no_dependency_still_refuse_without_one(
    build, needle, tmp_path
):
    root = build(tmp_path)
    degraded = degraded_validate(root)
    assert degraded["ok"] is False
    assert any(needle in p for p in degraded["problems"]), degraded["problems"]
    assert_degraded_only_loses_checks(full_validate(root), degraded)


def _missing_global_scale(tmp_path):
    tensors = quantized_module("model.layers.0.mlp.down_proj", layout="nvfp4")
    tensors.pop("model.layers.0.mlp.down_proj.weight_global_scale")
    return one_module_checkpoint(
        tmp_path / "no-global", tensors, build_config(layout="nvfp4", ignore=[])
    )


def _payload_decodes_to_nan(tmp_path):
    tensors = quantized_module("model.layers.0.mlp.down_proj")
    tensors["model.layers.0.mlp.down_proj.weight"] = (
        "F8_E4M3",
        (8, 64),
        b"\x7f" * (8 * 64),
    )
    return one_module_checkpoint(tmp_path / "nan-payload", tensors)


@pytest.mark.parametrize(
    "build,caught_by,skipped",
    [
        (
            _missing_global_scale,
            "every quantized module carries the tensors its format requires",
            NEEDS_COMPRESSED_TENSORS[1],
        ),
        (
            _payload_decodes_to_nan,
            "decompressed model.layers.0.mlp.down_proj with its format's compressor",
            NEEDS_COMPRESSED_TENSORS[2],
        ),
    ],
    ids=["missing-global-scale", "payload-decodes-to-nan"],
)
def test_a_defect_only_compressed_tensors_can_see_is_a_skip_not_a_pass(
    build, caught_by, skipped, tmp_path
):
    """Only a check that calls into compressed-tensors sees these defects.
    Without it the verdict is a PASS that names the check it could not run,
    never one that reads as fully checked."""
    root = build(tmp_path)
    full = full_validate(root)
    failed = [c["name"] for c in full["checks"] if c["status"] == "FAIL"]
    assert len(failed) == 1 and failed[0].startswith(caught_by), full["checks"]

    degraded = degraded_validate(root)
    assert degraded["ok"] is True
    assert by_name(degraded, skipped)["status"] == "skip"
    assert_degraded_only_loses_checks(full, degraded)
    proc = run_without(HEAVY, "validate", str(root))
    assert proc.returncode == EXIT_OK
    assert proc.stdout.splitlines()[-1].endswith("SKIPPED, not run)")


def test_validate_never_needs_llmcompressor(good_checkpoint):
    """A serving environment has compressed-tensors but not the library: every
    check runs there, with the same verdicts."""
    degraded = degraded_validate(good_checkpoint, blocked=("llmcompressor",))
    full = full_validate(good_checkpoint)
    assert degraded["checks"] == full["checks"]
    assert degraded["summary"] == full["summary"]


# --------------------------------------------------------------- safetensors --


def _future_dtype(tmp_path):
    tensors = quantized_module("model.layers.0.mlp.down_proj")
    tensors["model.extra.weight"] = ("F7_FUTURE", (8,), b"\x00" * 8)
    return one_module_checkpoint(tmp_path / "future", tensors)


SAFETENSORS_CAN_LOAD = "every dtype tag is one the installed safetensors can load"


def test_an_undecidable_dtype_tag_is_a_skip_without_safetensors(tmp_path):
    """safetensors refuses this tag, so the full run fails it. Without
    safetensors nothing can say so, and the check must be counted as
    skipped rather than leave the verdict reading as fully checked."""
    root = _future_dtype(tmp_path)
    full = full_validate(root, dequantize=False)
    assert by_name(full, SAFETENSORS_CAN_LOAD)["status"] == "FAIL"

    degraded = degraded_validate(
        root, "--no-dequantize", blocked=(*HEAVY, "safetensors")
    )
    assert degraded["ok"] is True
    check = by_name(degraded, SAFETENSORS_CAN_LOAD)
    assert check["status"] == "skip"
    assert "F7_FUTURE" in check["detail"]
    assert "safetensors is not importable" in check["detail"]


def test_a_safetensors_that_cannot_open_the_shard_decides_nothing(
    tmp_path, monkeypatch
):
    """With ``framework="numpy"``, ``safe_open`` imports numpy. An ImportError
    from it is about the environment, not a refusal of the tag, and must not
    become exit 3."""
    import safetensors

    from llmcompressor_cli import _checkpoint
    from llmcompressor_cli.validate import validate

    tensors = quantized_module("model.layers.0.mlp.down_proj")
    tensors["model.extra.weight"] = ("F8_E8M0", (8,), b"\x7f" * 8)
    root = one_module_checkpoint(tmp_path / "newer", tensors)
    monkeypatch.delitem(_checkpoint.DTYPE_BITS, "F8_E8M0")

    def no_numpy(*args, **kwargs):
        raise ModuleNotFoundError("No module named 'numpy'", name="numpy")

    monkeypatch.setattr(safetensors, "safe_open", no_numpy)
    result = validate(root, dequantize=False)
    assert result.ok, result.problems
    check = next(c for c in result.checks if c.name == SAFETENSORS_CAN_LOAD)
    assert check.status == "skip"
    assert "No module named 'numpy'" in check.detail


# ------------------------------------------------------------------ report --


def test_report_runs_without_compressed_tensors_and_counts_the_same(
    good_checkpoint,
):
    from llmcompressor_cli.report import report

    proc = run_without(HEAVY, "report", str(good_checkpoint), "--json")
    assert proc.returncode == EXIT_OK, proc.stderr
    assert "Traceback" not in proc.stderr
    degraded = json.loads(proc.stdout)
    full = report(good_checkpoint)

    dialect = [w for w in degraded["warnings"] if "own regex dialect" in w]
    assert len(dialect) == 1 and "compressed_tensors is not importable" in dialect[0]
    assert [w for w in degraded["warnings"] if w not in dialect] == full["warnings"]

    ignore = degraded["ignore"]
    assert ignore["library_default_available"] is False
    assert ignore["in_library_default"] is None
    assert ignore["not_in_library_default"] is None
    membership = (
        "library_default_available",
        "in_library_default",
        "not_in_library_default",
        "unmatched_expected",
    )
    for key in membership:
        ignore.pop(key)
        full["ignore"].pop(key)
    degraded.pop("warnings")
    full.pop("warnings")
    assert degraded == json.loads(json.dumps(full, default=str))

    text = run_without(HEAVY, "report", str(good_checkpoint))
    assert text.returncode == EXIT_OK
    assert "origin unknown" in text.stdout
    assert "DEFAULT_IGNORE membership cannot be shown" in text.stdout


# ----------------------------------------------------------------- schemes --


@pytest.mark.parametrize("extra", [(), ("--info",), ("--json",)])
def test_schemes_needs_compressed_tensors_and_says_so(extra):
    proc = run_without(HEAVY, "schemes", *extra)
    assert proc.returncode == EXIT_USAGE
    assert proc.stdout == ""
    lines = proc.stderr.splitlines()
    assert len(lines) == 1, proc.stderr
    assert lines[0].startswith("llmcompressor schemes: cannot read the preset table")
    assert "No module named 'compressed_tensors'" in lines[0]
    assert lines[0].endswith("is compressed-tensors installed?")


# ------------------------------------------------------------- the fallbacks --


def test_the_matcher_falls_back_when_compressed_tensors_does_not_import(
    monkeypatch,
):
    from llmcompressor_cli._config import _local_match_name, matcher

    assert matcher()[1] is False
    monkeypatch.setitem(sys.modules, "compressed_tensors.utils.match", None)
    assert matcher() == (_local_match_name, True)


def test_the_fallback_dialect_anchors_at_the_start_as_match_name_does():
    """``match_name`` applies a ``re:`` pattern with ``re.match``: anchored at
    the start of the name, not required to reach its end. Patterns that do
    not begin with ``.*`` are the ones that tell ``re.match`` from
    ``re.search`` and ``re.fullmatch``."""
    from compressed_tensors.utils.match import match_name

    from llmcompressor_cli._config import _local_match_name

    names = ["model.embed_tokens", "lm_head", "model.layers.0.mlp.gate_proj"]
    patterns = [
        "re:embed_tokens$",
        "re:model",
        "re:lm_head",
        "re:layers",
        r"re:model\.layers\.0",
        "re:.*gate",
        "lm_head",
        "model",
    ]
    for name in names:
        for pattern in patterns:
            assert _local_match_name(name, pattern) == match_name(name, pattern), (
                name,
                pattern,
            )


def test_an_ignore_pattern_anchored_at_the_start_resolves_as_upstream(tmp_path):
    """``re:embed_tokens$`` does not match ``model.embed_tokens`` upstream, so
    that module is dense and unignored there; the degraded run must reach the
    same accounting, not credit the pattern with it."""
    root = make_checkpoint(
        tmp_path / "anchored", ignore=[r"re:lm_head$", r"re:embed_tokens$"]
    )
    degraded = degraded_validate(root)
    full = full_validate(root)
    assert_degraded_only_loses_checks(full, degraded)
    accounting = "every 2-D weight is quantized, ignored, or outside every target"
    check = by_name(degraded, accounting)
    assert check["status"] == "skip"
    assert "model.embed_tokens" in check["detail"]
