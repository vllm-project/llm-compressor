# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Malformed and hostile inputs: headers, indexes, configs, paths, streams.

Each test pins one way an input can be wrong -- or merely unusual -- to the
outcome the exit-code contract promises: a defect a loader trips on is a
FAIL (exit 3), a fact about the environment is exit 1 with one line on
stderr, and neither is ever a traceback or an "internal error".

The safetensors header rules are tested *differentially*: every header is
handed to the real ``safetensors`` library and to this package's reader, and
the two must agree on whether the shard opens. That is the property the
reader promises -- accept exactly what a loader accepts -- stated directly.

Most tests call :func:`llmcompressor_cli.main.main` in-process, which is
fast. The ones about output encoding run a real process, because only a real
process has the locale-configured stdout that the property concerns.
"""

import json
import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import pytest

from llmcompressor_cli._checkpoint import CheckpointError, index_shard
from llmcompressor_cli._formats import block_structure
from llmcompressor_cli.main import _json, main

from .conftest import (
    build_config,
    dense_module,
    make_checkpoint,
    norm_module,
    quantized_module,
    write_safetensors,
)

EXIT_OK = 0
EXIT_USAGE = 1
EXIT_INVALID_ARTIFACT = 3


@pytest.fixture(autouse=True)
def _no_colour(monkeypatch):
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.delenv("FORCE_COLOR", raising=False)


def cli(capsys, *args):
    """Run the CLI in-process; return ``(exit_code, stdout, stderr)``."""
    code = main([str(a) for a in args])
    out, err = capsys.readouterr()
    return code, out, err


def run(*args):
    """Run the CLI as a real process whose stdout encodes strictly, as
    Python's does under a UTF-8 locale such as en_US.UTF-8, whatever this
    host's locale happens to be."""
    merged = dict(os.environ)
    merged.pop("FORCE_COLOR", None)
    merged.update({"NO_COLOR": "1", "PYTHONIOENCODING": "utf-8:strict"})
    return subprocess.run(
        [sys.executable, "-m", "llmcompressor_cli", *args],
        capture_output=True,
        env=merged,
    )


def strict_json(text):
    """Parse as a strict parser (``jq``, ``JSON.parse``) would."""

    def refuse(token):
        raise ValueError(f"{token} is not JSON")

    return json.loads(text, parse_constant=refuse)


def raw_shard(path, header: bytes, data: bytes = b""):
    """A shard whose header bytes are exactly ``header``, space-padded."""
    header += b" " * ((8 - len(header) % 8) % 8)
    Path(path).write_bytes(struct.pack("<Q", len(header)) + header + data)


def _entry(shape=(2, 4), offsets=(0, 8), **extra):
    return {"dtype": "U8", "shape": list(shape), "data_offsets": list(offsets), **extra}


def _good_header(**extra) -> bytes:
    return json.dumps({"a.weight": _entry(**extra)}).encode()


# ======================================================================
# Shard headers: accepted exactly when safetensors accepts them
# ======================================================================

_DEEP = 200_000  # far past any recursion limit, in serde_json or in Python

_HEADERS = {
    # -- refused by safetensors ----------------------------------------
    "utf8 bom": b"\xef\xbb\xbf" + _good_header(),
    "utf16 with bom": json.dumps({"a.weight": _entry()}).encode("utf-16"),
    "utf16le": json.dumps({"a.weight": _entry()}).encode("utf-16-le"),
    "invalid utf8": _good_header().replace(b'"a.weight"', b'"a\xff.weight"'),
    "NaN": _good_header().replace(b'"dtype"', b'"x": NaN, "dtype"'),
    "Infinity": _good_header().replace(b'"dtype"', b'"x": Infinity, "dtype"'),
    "-Infinity": _good_header().replace(b'"dtype"', b'"x": -Infinity, "dtype"'),
    "float beyond a double": _good_header().replace(b'"dtype"', b'"x": 1e400, "dtype"'),
    "integer beyond a double": _good_header().replace(
        b'"dtype"', b'"x": ' + str(2**1100).encode() + b', "dtype"'
    ),
    "5000-digit integer": _good_header().replace(
        b'"dtype"', b'"x": ' + b"9" * 5000 + b', "dtype"'
    ),
    "lone surrogate in a name": _good_header().replace(
        b'"a.weight"', b'"a\\ud800.weight"'
    ),
    "lone trailing surrogate in metadata": (
        b'{"__metadata__": {"k": "\\udc00"}, ' + _good_header()[1:]
    ),
    "nesting 128 deep": _good_header().replace(
        b'"dtype"', b'"x": ' + b"[" * 126 + b"]" * 126 + b', "dtype"'
    ),
    "nesting far past every limit": _good_header().replace(
        b'"dtype"', b'"x": ' + b"[" * _DEEP + b"]" * _DEEP + b', "dtype"'
    ),
    "dimension of 2**64": json.dumps(
        {"a.weight": _entry(shape=(0, 2**64), offsets=(0, 0))}
    ).encode(),
    "dimension of 10**400": json.dumps(
        {"a.weight": _entry(shape=(0, 10**400), offsets=(0, 0))}
    ).encode(),
    "offsets of 2**64": json.dumps(
        {"a.weight": _entry(shape=(0,), offsets=(2**64, 2**64))}
    ).encode(),
    "element count overflowing before a zero": json.dumps(
        {"a.weight": _entry(shape=(2**63, 4, 0), offsets=(0, 0))}
    ).encode(),
    "-0 as a dimension": json.dumps({"a.weight": _entry(shape=(0,), offsets=(0, 0))})
    .replace('"shape": [0]', '"shape": [-0]')
    .encode(),
    "-0 as an offset": _good_header().replace(b"[0, 8]", b"[-0, 8]"),
    "a tensor entry giving dtype twice": _good_header().replace(
        b'"dtype": "U8"', b'"dtype": "U8", "dtype": "U8"'
    ),
    "a tensor entry giving shape twice, once escaped": _good_header().replace(
        b'"shape"', b'"shape": [8], "\\u0073hape"'
    ),
    "__metadata__ given twice": (
        b'{"__metadata__": {}, "__metadata__": {"k": "v"}, ' + _good_header()[1:]
    ),
    "a repeated name whose first entry is malformed": (
        b'{"a.weight": {"dtype": "U8"}, ' + _good_header()[1:]
    ),
    "a lone surrogate in a value a repeated key replaces": _good_header().replace(
        b'"dtype"', b'"x": "\\ud800", "x": "ok", "dtype"'
    ),
    "nesting 128 deep in a value a repeated key replaces": _good_header().replace(
        b'"dtype"', b'"x": ' + b"[" * 126 + b"]" * 126 + b', "x": 1, "dtype"'
    ),
    # -- opened by safetensors -----------------------------------------
    "a repeated name whose entries are both well-formed": (
        b'{"a.weight": '
        + json.dumps(_entry(shape=(8,))).encode()
        + b", "
        + _good_header()[1:]
    ),
    "a repeated key inside __metadata__": (
        b'{"__metadata__": {"k": "v", "k": "w"}, ' + _good_header()[1:]
    ),
    "a repeated field serde ignores": _good_header().replace(
        b'"dtype"', b'"x": 1, "x": 2, "dtype"'
    ),
    "-0 outside a shape or offset": _good_header().replace(
        b'"dtype"', b'"x": [-0, -0.0], "dtype"'
    ),
    "-0 inside a name": _good_header().replace(b'"a.weight"', b'"a-0.weight"'),
    "plain": _good_header(),
    "paired surrogate escape": _good_header().replace(
        b'"a.weight"', b'"a\\ud83d\\ude00.weight"'
    ),
    "nesting 127 deep": _good_header().replace(
        b'"dtype"', b'"x": ' + b"[" * 125 + b"]" * 125 + b', "dtype"'
    ),
    "largest double": _good_header().replace(
        b'"dtype"', b'"x": 1.7976931348623157e308, "dtype"'
    ),
    "underflowing float": _good_header().replace(b'"dtype"', b'"x": 1e-400, "dtype"'),
    "integer wider than 64 bits": _good_header().replace(
        b'"dtype"', b'"x": 18446744073709551616, "dtype"'
    ),
    "dimension of 2**64 - 1": json.dumps(
        {"a.weight": _entry(shape=(0, 2**64 - 1), offsets=(0, 0))}
    ).encode(),
    "huge dimension after the zero": json.dumps(
        {"a.weight": _entry(shape=(0, 2**63, 4), offsets=(0, 0))}
    ).encode(),
    "leading whitespace": b"\n " + _good_header(),
    "NUL escape in a name": _good_header().replace(b'"a.weight"', b'"a\\u0000.weight"'),
    "unknown field": _good_header().replace(b'"dtype"', b'"x": [1, 2], "dtype"'),
}


# Headers declaring no element carry no data; every other one carries the
# eight bytes of its one U8[2, 4] tensor.
_ZERO_ELEMENTS = {
    "dimension of 2**64",
    "dimension of 10**400",
    "offsets of 2**64",
    "element count overflowing before a zero",
    "-0 as a dimension",
    "dimension of 2**64 - 1",
    "huge dimension after the zero",
}


@pytest.mark.parametrize("label", sorted(_HEADERS))
def test_a_header_is_accepted_exactly_when_safetensors_accepts_it(label, tmp_path):
    safe_open = pytest.importorskip("safetensors").safe_open
    path = tmp_path / "model.safetensors"
    raw_shard(path, _HEADERS[label], b"" if label in _ZERO_ELEMENTS else b"\x01" * 8)
    try:
        with safe_open(str(path), framework="numpy") as handle:
            list(handle.keys())
        loader_opens = True
    except Exception:
        loader_opens = False
    try:
        index_shard(path)
        reader_accepts = True
    except CheckpointError:
        reader_accepts = False
    assert reader_accepts == loader_opens, (
        f"{label}: safetensors {'opens' if loader_opens else 'refuses'} it, "
        f"this reader {'accepts' if reader_accepts else 'refuses'} it"
    )


def _two_shards_second_broken(root, mutate):
    """The quantized modules in shard 1, ``lm_head`` and the final norm in a
    shard 2 that ``mutate`` corrupts. No sample module lives in shard 2, so
    only the header check can catch it."""
    root.mkdir()
    first = {}
    for layer in range(2):
        first.update(quantized_module(f"model.layers.{layer}.mlp.down_proj"))
    second = {**dense_module("lm_head"), **norm_module("model.norm")}
    names = ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors")
    write_safetensors(root / names[0], first)
    write_safetensors(root / names[1], second)
    blob = (root / names[1]).read_bytes()
    (length,) = struct.unpack("<Q", blob[:8])
    header, data = blob[8 : 8 + length].rstrip(b" "), blob[8 + length :]
    raw_shard(root / names[1], mutate(header), data)
    weight_map = {k: names[0] for k in first}
    weight_map.update({k: names[1] for k in second})
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map})
    )
    (root / "config.json").write_text(json.dumps(build_config()))
    return root


@pytest.mark.parametrize(
    "label,mutate",
    [
        ("bom", lambda h: b"\xef\xbb\xbf" + h),
        ("NaN", lambda h: h.replace(b'"dtype"', b'"x":NaN,"dtype"', 1)),
        (
            "lone surrogate",
            lambda h: h.replace(b'"lm_head.weight"', b'"lm_head\\ud800.weight"'),
        ),
        (
            "deep nesting",
            lambda h: h.replace(
                b'"dtype"', b'"x":' + b"[" * _DEEP + b"]" * _DEEP + b',"dtype"', 1
            ),
        ),
        (
            "repeated field",
            lambda h: h.replace(b'"dtype"', b'"dtype":"BF16","dtype"', 1),
        ),
        (
            "-0 offset",
            lambda h: h.replace(b'"data_offsets":[0,', b'"data_offsets":[-0,'),
        ),
    ],
)
def test_a_shard_safetensors_refuses_fails_even_when_no_check_reads_its_data(
    label, mutate, tmp_path, capsys
):
    root = _two_shards_second_broken(tmp_path / label.replace(" ", "-"), mutate)
    code, out, err = cli(capsys, "validate", root)
    assert code == EXIT_INVALID_ARTIFACT, f"{label}:\n{out}"
    assert "model-00002-of-00002.safetensors" in out
    assert "1 shard(s) unreadable" in out
    code, out, err = cli(capsys, "report", root)
    assert code == EXIT_OK
    assert "- model-00002-of-00002.safetensors: " in out


@pytest.mark.parametrize("no_dequantize", [False, True])
def test_a_dimension_safetensors_cannot_hold_is_a_finding_not_a_crash(
    no_dequantize, tmp_path, capsys
):
    """safetensors refuses a dimension past 2**64, so the shard is
    unreadable; read as a shape, it would overflow the geometry arithmetic."""
    root = tmp_path / "huge-dim"
    root.mkdir()
    header = json.dumps(
        {
            "model.layers.0.mlp.down_proj.weight": _entry(
                shape=(0, 10**400), offsets=(0, 0)
            )
            | {"dtype": "F8_E4M3"},
            "model.layers.0.mlp.down_proj.weight_scale": _entry(
                shape=(0, 1), offsets=(0, 0)
            ),
        }
    ).encode()
    raw_shard(root / "model.safetensors", header)
    (root / "config.json").write_text(json.dumps(build_config(ignore=[])))
    args = ["validate", root] + (["--no-dequantize"] if no_dequantize else [])
    code, out, err = cli(capsys, *args)
    assert code == EXIT_INVALID_ARTIFACT, out + err
    assert "internal error" not in err
    assert "1 shard(s) unreadable" in out


# ======================================================================
# JSON that Python's parser itself gives up on
# ======================================================================


@pytest.mark.parametrize(
    "body",
    [b"[" * _DEEP + b"]" * _DEEP, b"9" * 5000],
    ids=["deep nesting", "5000-digit integer"],
)
def test_an_index_python_cannot_parse_fails_as_a_corrupt_index(body, tmp_path, capsys):
    root = make_checkpoint(tmp_path / "index")
    path = root / "model.safetensors.index.json"
    path.write_bytes(path.read_bytes().rstrip()[:-1] + b', "zz": ' + body + b"}")
    code, out, err = cli(capsys, "validate", root)
    assert code == EXIT_INVALID_ARTIFACT, out + err
    assert "the weight index is readable" in out
    code, out, err = cli(capsys, "report", root)
    assert code == EXIT_OK, err
    assert "not valid JSON" in out


@pytest.mark.parametrize(
    "body",
    [b"[" * _DEEP + b"]" * _DEEP, b"9" * 5000],
    ids=["deep nesting", "5000-digit integer"],
)
def test_a_config_python_cannot_parse_is_not_a_checkpoint(body, tmp_path, capsys):
    root = make_checkpoint(tmp_path / "config")
    path = root / "config.json"
    path.write_bytes(path.read_bytes().rstrip()[:-1] + b', "zz": ' + body + b"}")
    for verb in ("validate", "report"):
        code, out, err = cli(capsys, verb, root)
        assert code == EXIT_USAGE
        assert "config.json: not valid JSON" in err
        assert "internal error" not in err


# ======================================================================
# The weight index
# ======================================================================


def _index_pointing_at(root, outside_shard, name_for):
    """A checkpoint whose index maps every tensor to ``name_for(path)``."""
    root.mkdir()
    shutil.copy(outside_shard.parent / "config.json", root / "config.json")
    blob = outside_shard.read_bytes()
    (length,) = struct.unpack("<Q", blob[:8])
    names = json.loads(blob[8 : 8 + length])
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {k: name_for(outside_shard) for k in names}})
    )
    return root


@pytest.mark.parametrize(
    "spelling",
    ["absolute", "parent", "through a subdirectory"],
)
def test_an_index_entry_outside_the_directory_fails(spelling, tmp_path, capsys):
    """transformers refuses such a name before loading, vLLM never reads it,
    and a copy of the directory would not carry the file."""
    elsewhere = make_checkpoint(tmp_path / "elsewhere", shards=1, write_index=False)
    shard = elsewhere / "model.safetensors"
    name_for = {
        "absolute": lambda p: str(p),
        "parent": lambda p: "../elsewhere/model.safetensors",
        "through a subdirectory": lambda p: "sub/../../elsewhere/model.safetensors",
    }[spelling]
    root = _index_pointing_at(tmp_path / "ckpt", shard, name_for)
    code, out, err = cli(capsys, "validate", root)
    assert code == EXIT_INVALID_ARTIFACT, out + err
    assert "outside the checkpoint directory" in out
    assert "absent from every shard" not in out
    code, out, err = cli(capsys, "report", root)
    assert code == EXIT_OK, err
    assert "outside the checkpoint directory" in out


def test_an_index_entry_climbing_back_inside_is_still_refused(tmp_path, capsys):
    """transformers' rule is any ``..`` component, not where it lands."""
    root = make_checkpoint(tmp_path / "ckpt", shards=1, write_index=False)
    (root / "sub").mkdir()
    blob = (root / "model.safetensors").read_bytes()
    (length,) = struct.unpack("<Q", blob[:8])
    names = json.loads(blob[8 : 8 + length])
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {k: "sub/../model.safetensors" for k in names}})
    )
    code, out, _ = cli(capsys, "validate", root)
    assert code == EXIT_INVALID_ARTIFACT, out
    assert "sub/../model.safetensors, outside the checkpoint directory" in out


def test_shards_symlinked_into_a_cache_are_inside_the_checkpoint(tmp_path, capsys):
    """The Hugging Face cache layout: every shard in the snapshot is a
    symlink into a sibling ``blobs`` directory. The checkpoint is whole."""
    built = make_checkpoint(tmp_path / "built")
    blobs = tmp_path / "cache" / "blobs"
    snapshot = tmp_path / "cache" / "snapshots" / "abc123"
    blobs.mkdir(parents=True)
    snapshot.mkdir(parents=True)
    for i, path in enumerate(sorted(built.iterdir())):
        target = blobs / f"blob{i}"
        shutil.copy(path, target)
        (snapshot / path.name).symlink_to(os.path.relpath(target, snapshot))
    code, out, _ = cli(capsys, "validate", snapshot)
    assert code == EXIT_OK, out
    assert "outside the checkpoint directory" not in out


@pytest.mark.parametrize(
    "weight_map,expected",
    [
        ({}, "names no weight file; 1 *.safetensors file(s) here go unread"),
        ({"a.weight": 1}, "a.weight: the index maps it to 1, not a file name"),
    ],
    ids=["empty", "non-string"],
)
def test_an_index_naming_no_usable_shard_fails(weight_map, expected, tmp_path, capsys):
    """A loader following this index loads no tensor at all; the
    model.safetensors beside it is not what it reads."""
    root = make_checkpoint(tmp_path / "ckpt", shards=1, write_index=False)
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map})
    )
    code, out, err = cli(capsys, "validate", root, "--json")
    assert code == EXIT_INVALID_ARTIFACT, out + err
    payload = strict_json(out)
    assert any(expected in p for p in payload["problems"]), payload["problems"]
    headers = [c for c in payload["checks"] if "tensor header" in c["name"]]
    assert [c["status"] for c in headers] == ["skip"], headers
    code, out, err = cli(capsys, "report", root)
    assert code == EXIT_OK, err
    assert "the weight index names no weight file" in out


def test_a_non_string_entry_beside_real_ones_is_named(tmp_path, capsys):
    root = make_checkpoint(tmp_path / "ckpt")
    path = root / "model.safetensors.index.json"
    index = json.loads(path.read_text())
    index["weight_map"]["lm_head.weight"] = None
    path.write_text(json.dumps(index))
    code, out, _ = cli(capsys, "validate", root)
    assert code == EXIT_INVALID_ARTIFACT, out
    assert "lm_head.weight: the index maps it to None, not a file name" in out
    assert "lm_head.weight: in model-00002-of-00002.safetensors" not in out


# ======================================================================
# Files the invoking user may not read
# ======================================================================


def _make_unreadable(path):
    os.chmod(path, 0)
    if os.access(path, os.R_OK):  # root, or a filesystem ignoring modes
        os.chmod(path, 0o644)
        pytest.skip("this user can read a mode-000 file")


@pytest.mark.parametrize("which", ["shard", "index"])
def test_a_file_the_user_cannot_read_is_an_environment_error(which, tmp_path, capsys):
    root = make_checkpoint(tmp_path / "ckpt")
    target = (
        sorted(root.glob("model-*.safetensors"))[0]
        if which == "shard"
        else root / "model.safetensors.index.json"
    )
    _make_unreadable(target)
    try:
        for verb in ("validate", "report"):
            code, out, err = cli(capsys, verb, root)
            assert code == EXIT_USAGE, out
            assert out == ""
            assert err.strip() == f"llmcompressor {verb}: {target}: Permission denied"
    finally:
        os.chmod(target, 0o644)


# ======================================================================
# Config fields whose compile or conversion raises
# ======================================================================


@pytest.mark.parametrize(
    "pattern,error",
    [
        ("re:a{99999999999}", "OverflowError"),
        ("re:" + "(" * 3000 + ")" * 3000, "RecursionError"),
    ],
    ids=["repeat count", "parenthesis depth"],
)
def test_a_pattern_whose_compile_raises_is_a_bad_pattern(
    pattern, error, tmp_path, capsys
):
    ignore = [pattern, "re:.*lm_head$", "re:.*embed_tokens$"]
    root = make_checkpoint(tmp_path / "ckpt", ignore=ignore)
    code, out, err = cli(capsys, "validate", root)
    assert code == EXIT_INVALID_ARTIFACT, out + err
    assert "does not compile" in out and error in out
    code, out, err = cli(capsys, "report", root)
    assert code == EXIT_OK, err
    assert "does not compile" in out


@pytest.mark.parametrize(
    "spelling", ["[Infinity, 128]", "[1e400, 128]", "[128.0, 128]", "[NaN, 128]"]
)
def test_a_non_integer_block_structure_is_a_malformed_field(spelling, tmp_path, capsys):
    root = make_checkpoint(tmp_path / "ckpt", layout="fp8_block")
    config = json.loads((root / "config.json").read_text())
    config["quantization_config"]["config_groups"]["group_0"]["weights"][
        "block_structure"
    ] = "@@BLOCK@@"
    text = json.dumps(config).replace('"@@BLOCK@@"', spelling)
    (root / "config.json").write_text(text)
    code, out, err = cli(capsys, "validate", root)
    assert code == EXIT_INVALID_ARTIFACT, out + err
    assert "block_structure is" in out and "not two positive integers" in out
    code, out, err = cli(capsys, "report", "--json", root)
    assert code == EXIT_OK, err
    strict_json(out)


@pytest.mark.parametrize(
    "value",
    [[128, 128], [True, 128], [False, 128], [128.0, 128], [128.5, 128], [1, 2, 3]]
    + [[float("inf"), 128], "128x128", [-1, 128], (64, 64), {"a": 1}],
    ids=repr,
)
def test_block_structure_accepts_what_compressed_tensors_accepts(value):
    """The list rule mirrors ``QuantizationArgs.validate_block_structure``."""
    quant_args = pytest.importorskip("compressed_tensors.quantization")
    try:
        quant_args.QuantizationArgs(
            num_bits=8, type="float", strategy="block", block_structure=value
        )
        upstream = True
    except Exception:
        upstream = False
    parsed = block_structure(value)
    ours = bool(parsed) and len(parsed) == 2 and min(parsed) > 0
    assert ours == upstream, f"{value!r}: ours {parsed!r}, upstream {upstream}"


# ======================================================================
# Only valid JSON reaches stdout
# ======================================================================


def test_a_nan_in_the_config_never_reaches_json_output(tmp_path, capsys):
    """Python reads a bare ``NaN``, and ``json.dumps(float("nan"))`` is how a
    producer bug writes one."""
    config = build_config()
    config["quantization_config"]["config_groups"]["group_0"]["weights"]["type"] = (
        float("nan")
    )
    root = make_checkpoint(tmp_path / "ckpt", config=config)
    code, out, err = cli(capsys, "report", "--json", root)
    assert code == EXIT_OK, err
    payload = strict_json(out)
    assert payload["geometry"]["type"] is None
    assert any("type is nan, not a string" in w for w in payload["warnings"])
    code, out, _ = cli(capsys, "validate", "--json", root)
    assert code == EXIT_INVALID_ARTIFACT
    assert any("type is nan, not a string" in p for p in strict_json(out)["problems"])


def test_the_json_writer_never_emits_a_non_finite_number():
    payload = {"a": float("nan"), "b": [float("inf"), 1.5, (float("-inf"),)]}
    assert strict_json(_json(payload)) == {"a": None, "b": [None, 1.5, [None]]}


# ======================================================================
# Output that holds characters no encoding can write
# ======================================================================


def _non_utf8_dir(tmp_path, source):
    path = tmp_path / os.fsdecode(b"caf\xe9")
    try:
        shutil.copytree(source, path)
    except (OSError, UnicodeEncodeError):
        pytest.skip("this filesystem refuses a non-UTF-8 file name")
    return path


@pytest.mark.parametrize(
    "args",
    [("validate", "--no-dequantize"), ("validate",), ("report",)],
    ids=" ".join,
)
def test_a_non_utf8_directory_name_is_printed_escaped(args, tmp_path):
    """Python hands such a name over as surrogates, which a strict UTF-8
    stdout cannot write."""
    root = _non_utf8_dir(tmp_path, make_checkpoint(tmp_path / "good"))
    proc = run(*args, str(root))
    out = proc.stdout.decode("utf-8")
    assert b"Traceback" not in proc.stderr, proc.stderr.decode()
    assert proc.returncode == EXIT_OK, out + proc.stderr.decode()
    assert "caf\\udce9" in out


def test_a_non_utf8_path_skips_the_check_safetensors_cannot_open(tmp_path, capsys):
    """The safetensors binding takes a path as a Rust string. The checkpoint
    is fine; only its location cannot be handed over."""
    root = _non_utf8_dir(tmp_path, make_checkpoint(tmp_path / "good"))
    code, out, _ = cli(capsys, "validate", "--json", root)
    assert code == EXIT_OK, out
    check = [c for c in strict_json(out)["checks"] if "dequantize" in c["name"]]
    assert [c["status"] for c in check] == ["skip"]
    assert "not valid UTF-8" in check[0]["detail"]


def test_a_non_utf8_path_skips_the_dtype_tag_check(tmp_path, capsys):
    tensors = quantized_module("model.layers.0.mlp.down_proj")
    tensors["model.extra.weight"] = ("F7_FUTURE", (8,), b"\x00" * 8)
    source = tmp_path / "future"
    source.mkdir()
    write_safetensors(source / "model.safetensors", tensors)
    (source / "config.json").write_text(json.dumps(build_config(ignore=[])))
    root = _non_utf8_dir(tmp_path, source)
    code, out, _ = cli(capsys, "validate", "--json", "--no-dequantize", root)
    check = [c for c in strict_json(out)["checks"] if "dtype tag" in c["name"]]
    assert [c["status"] for c in check] == ["skip"], check
    assert "F7_FUTURE" in check[0]["detail"]


@pytest.mark.parametrize(
    "where,verb",
    [("format", "validate"), ("format", "report"), ("ignore", "report")],
)
def test_a_lone_surrogate_in_the_config_is_printed_escaped(where, verb, tmp_path):
    if where == "format":
        config = build_config()
        config["quantization_config"]["format"] = "\ud800"
    else:
        config = build_config(ignore=["\ud800"])
    root = make_checkpoint(tmp_path / "ckpt", config=config)
    proc = run(verb, str(root))
    assert b"Traceback" not in proc.stderr, proc.stderr.decode()
    assert proc.returncode in (EXIT_OK, EXIT_INVALID_ARTIFACT)
    assert "\\ud800" in proc.stdout.decode("utf-8")


class _AsciiOnly:
    """A stdout that cannot be reconfigured and refuses all non-ASCII."""

    encoding = "ascii"

    def __init__(self):
        self.written = []

    def write(self, text):
        text.encode("ascii")
        self.written.append(text)

    def flush(self):
        pass

    def isatty(self):
        return False


def test_an_unwritable_output_is_one_line_on_stderr(tmp_path, capsys, monkeypatch):
    config = build_config()
    config["quantization_config"]["format"] = "café"
    root = make_checkpoint(tmp_path / "ckpt", config=config)
    stdout = _AsciiOnly()
    monkeypatch.setattr(sys, "stdout", stdout)
    code = main(["validate", str(root), "--no-dequantize"])
    err = capsys.readouterr().err
    assert code == EXIT_USAGE
    assert stdout.written == []
    assert err.count("\n") == 1 and "cannot write the output" in err
