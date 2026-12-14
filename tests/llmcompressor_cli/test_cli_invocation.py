# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Subprocess tests for the CLI.

Everything here runs ``python -m llmcompressor_cli`` as a real process, so the
thing CI exercises is the thing a user types -- including the exit status, the
stdout/stderr split and the colour gate, none of which an in-process call
observes.

Each test states the property it guards. Format-sensitive properties are
parametrised over the layouts in ``conftest.LAYOUTS``.
"""

import ast
import json
import os
import re
import struct
import subprocess
import sys
from pathlib import Path

import pytest

from .conftest import (
    GROUP_SIZE,
    LAYOUTS,
    ROWS,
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

_ANSI = re.compile(r"\x1b\[[0-9;]*m")
_SRC = Path(__file__).resolve().parents[2] / "src"


def run(*args, env=None, cwd=None):
    """Invoke the CLI as a subprocess and return the CompletedProcess."""
    merged = dict(os.environ)
    merged.pop("FORCE_COLOR", None)
    merged.update({"NO_COLOR": "1", "PYTHONIOENCODING": "utf-8"})
    if env:
        merged.update(env)
    return subprocess.run(
        [sys.executable, "-m", "llmcompressor_cli", *args],
        capture_output=True,
        text=True,
        env=merged,
        cwd=cwd,
    )


def validate_json(root, *extra):
    return json.loads(run("validate", str(root), *extra, "--json").stdout)


def report_json(root, *extra):
    return json.loads(run("report", str(root), *extra, "--json").stdout)


def checks_of(payload, fragment):
    return [c for c in payload["checks"] if fragment in c["name"]]


def write_raw_shard(path, entries, data, header_extra=None):
    """Write a shard with exactly the header given, for malformed-layout tests.

    ``entries`` maps name -> header entry, written verbatim.
    """
    header = dict(header_extra or {})
    header.update(entries)
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * ((8 - len(raw) % 8) % 8)
    Path(path).write_bytes(struct.pack("<Q", len(raw)) + raw + data)


def one_module_checkpoint(root, tensors, config=None, layout="mxfp8"):
    """A single-shard checkpoint holding exactly ``tensors``."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    write_safetensors(root / "model.safetensors", tensors)
    (root / "config.json").write_text(
        json.dumps(config or build_config(layout=layout, ignore=[]))
    )
    return root


# ---------------------------------------------------------------- plumbing --


def test_bare_invocation_prints_help_and_exits_usage():
    proc = run()
    assert proc.returncode == EXIT_USAGE
    for verb in ("validate", "report", "schemes"):
        assert verb in proc.stdout


def test_help_documents_the_exit_code_contract_and_experimental_status():
    proc = run("--help")
    assert proc.returncode == EXIT_OK
    assert "exit codes" in proc.stdout
    assert "3  validated and FAILED" in proc.stdout
    assert "Experimental" in proc.stdout


def test_version_reports_the_library_version():
    from importlib.metadata import version

    proc = run("--version")
    assert proc.returncode == EXIT_OK
    assert proc.stdout.strip() == f"llm-compressor {version('llmcompressor')}"


@pytest.mark.parametrize(
    "args",
    [
        ("frobnicate",),
        ("validate",),
        ("report",),
        ("schemes", "--bogus"),
    ],
)
def test_every_usage_error_exits_1(args):
    """argparse would exit 2, which the contract reserves; usage errors are 1."""
    proc = run(*args)
    assert proc.returncode == EXIT_USAGE, (proc.returncode, proc.stderr)
    assert "Traceback" not in proc.stderr


@pytest.mark.parametrize(
    "flag,value",
    [
        ("--max-abs", "abc"),
        ("--max-abs", "nan"),
        ("--max-abs", "inf"),
        ("--max-abs", "-1"),
        ("--max-abs", "0"),
        ("--max-problems", "-1"),
        ("--max-problems", "1.5"),
    ],
)
def test_a_nonsensical_bound_is_a_usage_error(flag, value, good_checkpoint):
    """Run against a checkpoint that passes, so only the argument parser can
    turn this into exit 1: a bound accepted unchecked would validate the
    checkpoint and exit 0."""
    proc = run("validate", str(good_checkpoint), flag, value)
    assert proc.returncode == EXIT_USAGE, (proc.returncode, proc.stdout)
    assert f"error: argument {flag}" in proc.stderr
    assert "Traceback" not in proc.stderr
    assert proc.stdout == ""


def test_an_internal_error_is_one_line_on_stderr_and_exit_1(
    good_checkpoint, monkeypatch, capsys
):
    """A bug in a verb is exit 1 with a one-line message, never a traceback
    and never exit 3: nothing was learned about the checkpoint."""
    import importlib

    cli_main = importlib.import_module("llmcompressor_cli.main")

    def boom(args):
        raise RuntimeError("synthetic failure")

    monkeypatch.setitem(cli_main._VERBS, "validate", boom)
    assert cli_main.main(["validate", str(good_checkpoint)]) == EXIT_USAGE
    out, err = capsys.readouterr()
    assert out == ""
    assert err.count("\n") == 1, err
    assert err.startswith("llmcompressor validate: internal error (RuntimeError: ")
    assert "synthetic failure" in err
    assert "Traceback" not in err


def test_the_package_main_stays_callable(capsys):
    """``llmcompressor_cli.main`` is the function, not the submodule, even after
    the submodule has been imported."""
    import llmcompressor_cli

    assert llmcompressor_cli.main(["schemes"]) == EXIT_OK
    assert llmcompressor_cli.main(["schemes"]) == EXIT_OK
    assert callable(llmcompressor_cli.main)
    assert "MXFP8" in capsys.readouterr().out


# ----------------------------------------------------------------- schemes --


def test_schemes_lists_names_one_per_line():
    proc = run("schemes")
    assert proc.returncode == EXIT_OK
    names = proc.stdout.strip().splitlines()
    assert len(names) > 10
    assert "MXFP8" in names
    assert all(" " not in n for n in names)


def test_schemes_enumerates_through_the_public_api():
    """``PRESET_SCHEMES`` is not in ``quant_scheme.__all__``: names come from
    ``preset_name_to_scheme``'s own KeyError message, confirmed with
    ``is_preset_scheme``, and must be exactly the dict's keys."""
    payload = json.loads(run("schemes", "--json").stdout)
    assert payload["enumeration_source"] == "public"

    from compressed_tensors.quantization import quant_scheme

    assert "PRESET_SCHEMES" not in quant_scheme.__all__
    assert {s["name"] for s in payload["schemes"]} == set(quant_scheme.PRESET_SCHEMES)


def test_schemes_info_is_a_table_including_mxfp8():
    proc = run("schemes", "--info")
    assert proc.returncode == EXIT_OK
    assert "SCHEME" in proc.stdout and "GEOMETRY" in proc.stdout
    mxfp8 = [ln for ln in proc.stdout.splitlines() if ln.startswith("MXFP8 ")]
    assert mxfp8, proc.stdout
    assert "group/32" in mxfp8[0]
    assert "uint8" in mxfp8[0]


def test_schemes_json_is_versioned_and_matches_the_table():
    payload = json.loads(run("schemes", "--json").stdout)
    assert payload["schema_version"] == 1
    assert payload["count"] == len(payload["schemes"])
    by_name = {s["name"]: s for s in payload["schemes"]}
    assert by_name["MXFP8"]["geometry"] == "group/32"
    assert by_name["W4A16"]["weights_only"] is True
    assert by_name["W8A8"]["weights_only"] is False
    # Quantizes nothing, so it is not weights-only either.
    assert by_name["UNQUANTIZED"]["weights_only"] is False
    # Integers are signed whatever the symmetry; asymmetry adds a zero point.
    assert by_name["W4A16_ASYM"]["weight"] == "int4 asym"
    assert by_name["W4A16"]["weight"] == "int4"


# =====================================================================
# Every format the library emits passes, and is fully checked
# =====================================================================


@pytest.mark.parametrize("layout", VALID_LAYOUTS)
def test_validate_passes_every_supported_format(layout, tmp_path):
    root = make_checkpoint(tmp_path / layout, layout=layout)
    proc = run("validate", str(root))
    assert proc.returncode == EXIT_OK, f"{layout}:\n{proc.stdout}{proc.stderr}"
    assert "PASS" in proc.stdout


@pytest.mark.parametrize("layout", VALID_LAYOUTS)
def test_the_numerical_check_runs_on_every_compressed_tensors_format(layout, tmp_path):
    """Decompression is delegated to the format's own compressor, so packed
    nibbles, fp6, int32 words and block grids are all decoded by the reference
    implementation."""
    root = make_checkpoint(tmp_path / layout, layout=layout)
    deq = checks_of(validate_json(root), "with its format's compressor")
    assert deq, f"{layout}: no decompression check recorded"
    assert deq[0]["status"] == "ok", f"{layout}: {deq[0]}"


@pytest.mark.parametrize("layout", VALID_LAYOUTS)
def test_every_quantized_module_carries_its_formats_tensors(layout, tmp_path):
    root = make_checkpoint(tmp_path / layout, layout=layout)
    required = checks_of(validate_json(root), "tensors their format requires")
    assert required and required[0]["status"] == "ok", required


@pytest.mark.parametrize("layout", VALID_LAYOUTS)
def test_report_describes_every_supported_format(layout, tmp_path):
    root = make_checkpoint(tmp_path / layout, layout=layout)
    proc = run("report", str(root), "--json")
    assert proc.returncode == EXIT_OK, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["modules"]["quantized"] == 4, layout
    assert payload["format"] == LAYOUTS[layout].fmt


def test_w4a16_pack_quantized_geometry_matches(tmp_path):
    """pack-quantized stores ceil(K * num_bits / 32) int32 words, so the
    logical K comes from ``weight_shape``, not from a nibble factor of 2."""
    root = make_checkpoint(tmp_path / "w4a16", layout="w4a16_pack")
    assert run("validate", str(root)).returncode == EXIT_OK
    geometry = checks_of(validate_json(root), "geometry")
    assert geometry and geometry[0]["status"] == "ok", geometry


def test_mixed_precision_groups_are_each_checked_against_their_own_format(tmp_path):
    """Each module resolves to the group whose name targets select it, so a
    mixed-precision checkpoint gets geometry, required tensors and
    decompression checked per group rather than skipped."""
    groups = {
        "attn": {
            "targets": [r"re:.*self_attn.*"],
            "weights": LAYOUTS["mxfp8"].weights,
            "format": "mxfp8-quantized",
        },
        "mlp": {
            "targets": [r"re:.*mlp.*"],
            "weights": LAYOUTS["mxfp4"].weights,
            "format": "mxfp4-pack-quantized",
        },
    }
    tensors = quantized_module("model.layers.0.self_attn.q_proj", layout="mxfp8")
    tensors.update(quantized_module("model.layers.0.mlp.down_proj", layout="mxfp4"))
    config = build_config(fmt="mixed-precision", config_groups=groups, ignore=[])
    root = one_module_checkpoint(tmp_path / "mixed", tensors, config=config)

    proc = run("validate", str(root))
    assert proc.returncode == EXIT_OK, proc.stdout
    payload = validate_json(root)
    assert checks_of(payload, "geometry")[0]["status"] == "ok"
    assert checks_of(payload, "tensors their format requires")[0]["status"] == "ok"
    assert checks_of(payload, "with its format's compressor")[0]["status"] == "ok"

    overhead = report_json(root)["scale_overhead"]
    assert overhead["agrees"] is True
    assert overhead["measured_bytes_per_element"] == pytest.approx(1 / 32)


def test_mixed_precision_and_legacy_formats_are_known(tmp_path):
    """The compressor registry has no entry for these, but they are real
    formats; mixed-precision is what model_free_ptq writes for more than one."""
    for fmt in ("mixed-precision", "sparse-bitmask", "sparse-24-bitmask", "marlin-24"):
        root = make_checkpoint(tmp_path / fmt, config=build_config(fmt=fmt))
        payload = validate_json(root, "--no-dequantize")
        assert checks_of(payload, "known compression format")[0]["status"] == "ok"


def test_an_invented_format_fails(tmp_path):
    root = make_checkpoint(
        tmp_path / "fake", config=build_config(fmt="totally-made-up-quantized")
    )
    proc = run("validate", str(root))
    assert proc.returncode == EXIT_INVALID_ARTIFACT
    assert "is not a compression format" in proc.stdout


def test_format_names_are_matched_exactly(tmp_path):
    """``CompressionFormat`` is case-sensitive, so a near-miss spelling is not a
    known format."""
    root = make_checkpoint(
        tmp_path / "case", config=build_config(fmt="MXFP8-Quantized")
    )
    assert run("validate", str(root)).returncode == EXIT_INVALID_ARTIFACT


def test_only_exact_formats_reach_the_compressor_registry(tmp_path, monkeypatch):
    """A format string read from a checkpoint is looked up in the compressor
    registry only when it is exactly a ``CompressionFormat`` value.

    The near-miss is the top-level format, inherited by a group that declares
    none: a group's own ``format`` is a ``CompressionFormat`` field of
    ``QuantizationScheme``, so a near-miss there fails scheme validation before
    any lookup even with the guard gone, and cannot show whether it holds. The
    near-miss lower-cases to a real format, so asserting only that every
    lookup named a real format would also pass if it were normalised before
    the lookup; the lookups are therefore counted -- exactly one, for the one
    group whose format is spelled exactly."""
    from compressed_tensors.compressors import BaseCompressor

    from llmcompressor_cli import validate as validate_module
    from llmcompressor_cli._config import parse_quantization_config
    from llmcompressor_cli._formats import known_formats

    asked = []
    original = BaseCompressor.get_value_from_registry

    def recording(cls, name, *args, **kwargs):
        asked.append(name)
        return original(name, *args, **kwargs)

    monkeypatch.setattr(
        BaseCompressor, "get_value_from_registry", classmethod(recording)
    )
    groups = {
        "good": {
            "targets": ["re:.*down_proj$"],
            "weights": LAYOUTS["mxfp8"].weights,
            "format": "mxfp8-quantized",
        },
        "inherits": {
            "targets": ["re:.*q_proj$"],
            "weights": LAYOUTS["mxfp8"].weights,
        },
    }
    config = build_config(fmt="MXFP8-Quantized", config_groups=groups)
    root = make_checkpoint(tmp_path / "exact", config=config)

    result = validate_module.validate(root)
    assert not result.ok
    assert "format 'MXFP8-Quantized' is not a compression format" in result.problems
    assert asked == ["mxfp8-quantized"]

    asked.clear()
    parsed = parse_quantization_config(config)
    schemes = validate_module._schemes_for(parsed, known_formats()[0])
    assert set(schemes) == {"good"}
    assert asked == ["mxfp8-quantized"]


# =====================================================================
# Not a compressed-tensors checkpoint: exit 1, not a refusal
# =====================================================================


def test_a_non_compressed_tensors_quant_method_is_out_of_scope(tmp_path):
    """HF-native fp8 (DeepSeek-style, with ``weight_scale_inv``), GPTQ, AWQ and
    the rest declare their own ``quant_method``. They are not defective; they
    are not compressed-tensors checkpoints."""
    tensors = quantized_module("model.layers.0.mlp.down_proj", layout="fp8_block_inv")
    config = {
        "model_type": "deepseek_v3",
        "quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128]},
    }
    root = one_module_checkpoint(tmp_path / "hf-fp8", tensors, config=config)
    for verb in ("validate", "report"):
        proc = run(verb, str(root))
        assert proc.returncode == EXIT_USAGE, (verb, proc.stdout)
        assert "quant_method is 'fp8'" in proc.stderr


@pytest.mark.parametrize("where", ["compression_config", "text_config"])
def test_the_quantization_config_is_found_where_compressed_tensors_looks(
    where, tmp_path
):
    config = build_config()
    qconfig = config.pop("quantization_config")
    if where == "compression_config":
        config["compression_config"] = qconfig
    else:
        config["text_config"] = {"quantization_config": qconfig}
    root = make_checkpoint(tmp_path / where, config=config)
    assert run("validate", str(root)).returncode == EXIT_OK


def test_validate_rejects_a_directory_that_is_not_a_checkpoint(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "llama"}))
    proc = run("validate", str(tmp_path))
    assert proc.returncode == EXIT_USAGE
    assert "no quantization_config" in proc.stderr


def test_a_config_without_weights_is_not_a_checkpoint(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps(build_config()))
    for verb in ("validate", "report"):
        proc = run(verb, str(tmp_path))
        assert proc.returncode == EXIT_USAGE
        assert "no safetensors weight files" in proc.stderr


def test_validate_rejects_a_missing_directory(tmp_path):
    proc = run("validate", str(tmp_path / "nope"))
    assert proc.returncode == EXIT_USAGE
    assert "config.json" in proc.stderr


def test_an_unreadable_config_is_a_usage_error_not_a_traceback(tmp_path):
    root = tmp_path / "badconfig"
    root.mkdir()
    (root / "config.json").write_bytes(b'{"model_type": "\xff\xfe"}')
    for verb in ("validate", "report"):
        proc = run(verb, str(root))
        assert "Traceback" not in proc.stderr, proc.stderr
        assert proc.returncode == EXIT_USAGE
        assert "UTF-8" in proc.stderr


# =====================================================================
# A check that did not run never reads as a pass
# =====================================================================


@pytest.mark.parametrize(
    "label,weights",
    [
        ("attn_head", {"strategy": "attn_head", "num_bits": 8, "type": "float"}),
        ("block_no_structure", {"strategy": "block", "num_bits": 8, "type": "float"}),
        ("group_no_size", {"strategy": "group", "num_bits": 8, "type": "float"}),
        ("future_strategy", {"strategy": "something_new", "num_bits": 8}),
    ],
)
def test_geometry_that_compared_nothing_is_a_skip(label, weights, tmp_path):
    """Each config leaves no expectation to form; each scale is one nothing
    could make legal. The geometry check must skip, not report a match."""
    tensors = {
        "model.layers.0.mlp.down_proj.weight": ("F8_E4M3", (8, 4096), b"\x38" * 32768),
        "model.layers.0.mlp.down_proj.weight_scale": ("U8", (8, 2), b"\x7f" * 16),
    }
    config = build_config(ignore=[])
    config["quantization_config"]["config_groups"]["group_0"]["weights"] = weights
    root = one_module_checkpoint(tmp_path / label, tensors, config=config)
    payload = validate_json(root)
    geometry = checks_of(payload, "geometry")
    assert geometry and geometry[0]["status"] == "skip", f"{label}: {geometry}"
    assert payload["summary"]["ran"] == (
        payload["summary"]["passed"] + payload["summary"]["failed"]
    )


def test_a_failure_outside_a_check_never_reads_as_zero_failed(tmp_path):
    root = make_checkpoint(tmp_path / "bad-shard")
    shard = sorted(root.glob("*.safetensors"))[1]
    shard.write_bytes(struct.pack("<Q", 8) + b"NOTJSON!")
    proc = run("validate", str(root))
    assert proc.returncode == EXIT_INVALID_ARTIFACT
    assert "FAILED (0 of" not in proc.stdout
    payload = validate_json(root)
    assert payload["ok"] is False
    assert payload["summary"]["failed"] > 0
    assert payload["summary"]["problems"] > 0


def test_json_summary_invariant_holds_on_every_failure_mode(tmp_path):
    """``ok: false`` implies ``summary.failed > 0``, across unrelated defects."""
    lost = quantized_module("model.layers.0.mlp.down_proj", layout="w4a16_pack")
    lost.pop("model.layers.0.mlp.down_proj.weight_scale")
    mutations = {
        "name-targeted weight left dense": make_checkpoint(
            tmp_path / "m1",
            targets=[r"re:.*(mlp|self_attn).*"],
            extra_tensors=dense_module("model.layers.9.mlp.up_proj"),
        ),
        "nan scale": make_checkpoint(tmp_path / "m2", scale_byte=SCALE_NAN_BYTE),
        "multi-shard, no index": make_checkpoint(tmp_path / "m3", write_index=False),
        "lost scale": one_module_checkpoint(
            tmp_path / "m4", lost, config=build_config(layout="w4a16_pack", ignore=[])
        ),
    }
    for label, root in mutations.items():
        payload = validate_json(root)
        assert payload["ok"] is False, label
        assert payload["summary"]["failed"] > 0, f"{label}: {payload['summary']}"


def test_a_passing_checks_json_carries_no_failure_text(good_checkpoint):
    for check in validate_json(good_checkpoint)["checks"]:
        if check["status"] == "ok":
            assert check["detail"] == "", check


def test_every_problem_is_recorded_and_only_rendering_truncates(tmp_path):
    tensors = {}
    for i in range(40):
        tensors.update(quantized_module(f"model.layers.{i}.mlp.down_proj"))
        tensors[f"model.layers.{i}.mlp.down_proj.weight_scale"] = (
            "U8",
            (ROWS, 4),
            b"\x7f" * (ROWS * 4),
        )
    root = one_module_checkpoint(tmp_path / "forty", tensors)
    payload = validate_json(root, "--no-dequantize")
    assert payload["summary"]["problems"] >= 40
    proc = run("validate", str(root), "--no-dequantize", "--max-problems", "5")
    assert "... and" in proc.stdout


# =====================================================================
# A refusal is a defect in the artifact, not a gap in this tool's knowledge
# =====================================================================


def test_a_weight_outside_every_target_is_accounted_for(tmp_path):
    """A module no target selects is left dense on purpose and is
    deliberately absent from ``ignore``."""
    root = make_checkpoint(
        tmp_path / "scoped",
        targets=[r"re:.*(mlp|self_attn).*"],
        extra_tensors=dense_module("vision_tower.layers.0.attn.qkv"),
    )
    proc = run("validate", str(root))
    assert proc.returncode == EXIT_OK, proc.stdout
    payload = validate_json(root)
    assert payload["counts"]["out_of_scope"] >= 1
    assert payload["counts"]["unquantized_quantizable"] == 0


def test_a_weight_selected_by_name_and_left_dense_fails(tmp_path):
    root = make_checkpoint(
        tmp_path / "in-scope",
        targets=[r"re:.*(mlp|self_attn).*"],
        extra_tensors=dense_module("model.layers.9.mlp.up_proj"),
    )
    proc = run("validate", str(root))
    assert proc.returncode == EXIT_INVALID_ARTIFACT, proc.stdout
    assert "up_proj" in proc.stdout
    assert "selected by name" in proc.stdout


def test_a_quantized_module_no_target_selects_fails(tmp_path):
    """A serving engine finds no scheme for it, builds it dense, and then
    meets a scale tensor it does not expect."""
    root = make_checkpoint(tmp_path / "unselected", targets=[r"re:.*mlp.*"])
    proc = run("validate", str(root))
    assert proc.returncode == EXIT_INVALID_ARTIFACT, proc.stdout
    assert "no config group's targets select it" in proc.stdout


def test_a_quantized_module_the_ignore_list_matches_fails(tmp_path):
    """A serving engine skips an ignored module's scheme, builds it dense and
    then meets a scale tensor it does not expect."""
    tensors = quantized_module("model.layers.0.mlp.down_proj")
    tensors.update(quantized_module("lm_head"))
    root = one_module_checkpoint(tmp_path / "ignored", tensors, config=build_config())
    proc = run("validate", str(root))
    assert proc.returncode == EXIT_INVALID_ARTIFACT, proc.stdout
    assert (
        "lm_head: quantized, but the config's ignore list matches it "
        "('re:.*lm_head$')" in proc.stdout
    )
    check = checks_of(validate_json(root), "selected by a config group")
    assert [(c["status"], c["detail"]) for c in check] == [
        ("FAIL", "1 ignored, 0 unselected")
    ]


def test_a_dense_weight_under_class_targets_is_undecided_not_a_failure(tmp_path):
    """The oneshot layout: ``targets: ["Linear"]``, ``ignore: ["lm_head"]`` and a
    dense ``embed_tokens``. ``oneshot`` matches real ``nn.Linear`` modules, so
    it leaves embeddings and MoE routers dense without listing them; a
    checkpoint does not record classes, so the check is a skip that names
    the module."""
    root = make_checkpoint(tmp_path / "oneshot-like", ignore=["lm_head"])
    proc = run("validate", str(root))
    assert proc.returncode == EXIT_OK, proc.stdout
    payload = validate_json(root)
    assert payload["counts"]["class_targeted_dense"] == 1
    accounting = checks_of(payload, "every 2-D weight")
    assert accounting and accounting[0]["status"] == "skip", accounting
    assert "model.embed_tokens" in accounting[0]["detail"]


def test_full_accounting_under_class_targets_is_a_pass(good_checkpoint):
    accounting = checks_of(validate_json(good_checkpoint), "every 2-D weight")
    assert accounting and accounting[0]["status"] == "ok", accounting


def test_one_d_norms_are_never_counted_as_quantizable(good_checkpoint):
    counts = validate_json(good_checkpoint)["counts"]
    assert counts["unquantized_quantizable"] == 0
    assert counts["class_targeted_dense"] == 0


def test_an_exact_module_name_target_counts_as_a_name(tmp_path):
    root = make_checkpoint(
        tmp_path / "exact",
        targets=["Linear", "model.layers.9.mlp.up_proj"],
        extra_tensors=dense_module("model.layers.9.mlp.up_proj"),
    )
    assert run("validate", str(root)).returncode == EXIT_INVALID_ARTIFACT


def test_a_kv_cache_only_checkpoint_passes(tmp_path):
    """No config group quantizes weights, so no module is expected to carry a
    weight scale; the KV scales are still scanned."""
    tensors = dense_module("model.layers.0.mlp.down_proj")
    tensors["model.layers.0.self_attn.k_scale"] = ("F32", (1,), struct.pack("<f", 1.0))
    tensors["model.layers.0.self_attn.v_scale"] = ("F32", (1,), struct.pack("<f", 1.0))
    config = build_config(ignore=[], fmt="dense")
    config["quantization_config"]["config_groups"] = {}
    config["quantization_config"]["kv_cache_scheme"] = {
        "num_bits": 8,
        "type": "float",
        "symmetric": True,
        "strategy": "tensor",
        "dynamic": False,
    }
    root = one_module_checkpoint(tmp_path / "kv", tensors, config=config)
    proc = run("validate", str(root))
    assert proc.returncode == EXIT_OK, proc.stdout
    payload = validate_json(root)
    assert checks_of(payload, "payload + weight_scale")[0]["status"] == "skip"
    assert checks_of(payload, "non-finite")[0]["status"] == "ok"


def test_unanchored_ignore_patterns_behave_like_upstream():
    """``re:`` patterns use ``re.match``: anchored at the start, not required
    to consume the whole name."""
    from llmcompressor_cli._config import _local_match_name

    pairs = [
        ("model.layers.0.self_attn.k_proj", "re:.*self_attn", True),
        ("model.layers.0.mlp.gate", "re:.*mlp.gate", True),
        ("model.layers.0.mlp.down_proj", "re:.*self_attn", False),
        ("lm_head", "re:.*lm_head$", True),
        ("model.lm_head", "re:.*lm_head$", True),
        ("lm_head.weight", "re:.*lm_head$", False),
    ]
    for name, pattern, expected in pairs:
        assert _local_match_name(name, pattern) is expected, (name, pattern)


def test_the_fallback_matcher_agrees_with_upstream():
    from compressed_tensors.utils.match import match_name

    from llmcompressor_cli._config import _local_match_name

    names = [
        "model.layers.0.self_attn.k_proj",
        "model.layers.0.mlp.gate",
        "model.layers.0.mlp.gate_proj",
        "lm_head",
        "model.embed_tokens",
        "vision_tower.layers.3.attn.qkv",
    ]
    patterns = [
        "re:.*self_attn",
        r"re:.*mlp\.gate$",
        r"re:.*lm_head$",
        r"re:.*embed_tokens$",
        "re:.*vision_tower.*",
        "lm_head",
    ]
    for name in names:
        for pattern in patterns:
            assert _local_match_name(name, pattern) == match_name(name, pattern)


# ======================================================
# Quantized modules carry what their format needs
# ======================================================


def _without(layout, leaf):
    tensors = quantized_module("model.layers.0.mlp.down_proj", layout=layout)
    tensors.pop(f"model.layers.0.mlp.down_proj.{leaf}")
    return tensors


@pytest.mark.parametrize(
    "layout,leaf",
    [("nvfp4", "weight_global_scale"), ("w4a16_pack", "weight_shape")],
)
def test_a_missing_required_tensor_fails(layout, leaf, tmp_path):
    """vLLM's default loader does not check a quantized model for weights
    missing from the checkpoint, so a quantized module's missing tensor loads
    uninitialised; ``validate`` is where this is caught."""
    root = one_module_checkpoint(
        tmp_path / leaf,
        _without(layout, leaf),
        config=build_config(layout=layout, ignore=[]),
    )
    proc = run("validate", str(root))
    assert proc.returncode == EXIT_INVALID_ARTIFACT, proc.stdout
    assert f"missing ['{leaf}']" in proc.stdout


def test_a_module_that_lost_its_weight_scale_fails(tmp_path):
    """Without its scale it would otherwise read as a dense weight."""
    root = one_module_checkpoint(
        tmp_path / "noscale",
        _without("w4a16_pack", "weight_scale"),
        config=build_config(layout="w4a16_pack", ignore=[]),
    )
    proc = run("validate", str(root))
    assert proc.returncode == EXIT_INVALID_ARTIFACT, proc.stdout
    assert "but no weight_scale" in proc.stdout


def test_weight_scale_inv_under_a_compressed_tensors_format_fails(tmp_path):
    """No compressed-tensors compressor reads that spelling, so the module has
    no scale a loader would use."""
    root = make_checkpoint(tmp_path / "inv", layout="fp8_block_inv")
    proc = run("validate", str(root))
    assert proc.returncode == EXIT_INVALID_ARTIFACT, proc.stdout
    assert "but no weight_scale" in proc.stdout


def test_an_asymmetric_scheme_without_zero_points_fails(tmp_path):
    weights = dict(LAYOUTS["w4a16_pack"].weights, symmetric=False)
    groups = {"g": {"targets": ["Linear"], "weights": weights}}
    root = one_module_checkpoint(
        tmp_path / "asym",
        quantized_module("model.layers.0.mlp.down_proj", layout="w4a16_pack"),
        config=build_config(layout="w4a16_pack", config_groups=groups, ignore=[]),
    )
    proc = run("validate", str(root))
    assert proc.returncode == EXIT_INVALID_ARTIFACT, proc.stdout
    assert "weight_zero_point" in proc.stdout


def test_static_input_activations_require_an_input_scale(tmp_path):
    weights = dict(LAYOUTS["fp8_channel"].weights)
    static = {
        "num_bits": 8,
        "type": "float",
        "symmetric": True,
        "strategy": "tensor",
        "dynamic": False,
    }
    groups = {
        "g": {"targets": ["Linear"], "weights": weights, "input_activations": static}
    }
    root = one_module_checkpoint(
        tmp_path / "static",
        quantized_module("model.layers.0.mlp.down_proj", layout="fp8_channel"),
        config=build_config(layout="fp8_channel", config_groups=groups, ignore=[]),
    )
    proc = run("validate", str(root))
    assert proc.returncode == EXIT_INVALID_ARTIFACT, proc.stdout
    assert "input_scale" in proc.stdout


def test_a_packed_width_that_contradicts_weight_shape_fails(tmp_path):
    tensors = quantized_module("model.layers.0.mlp.down_proj", layout="w4a16_pack")
    tensors["model.layers.0.mlp.down_proj.weight_packed"] = (
        "I32",
        (ROWS, 1),
        b"\x00" * 32,
    )
    root = one_module_checkpoint(
        tmp_path / "width", tensors, config=build_config(layout="w4a16_pack", ignore=[])
    )
    proc = run("validate", str(root))
    assert proc.returncode == EXIT_INVALID_ARTIFACT, proc.stdout
    assert "weight_packed is 1 wide" in proc.stdout


@pytest.mark.parametrize(
    "dense_leaf,members",
    [("k_proj", ("q_proj", "k_proj", "v_proj")), ("up_proj", ("gate_proj", "up_proj"))],
)
def test_fused_siblings_with_different_status_fail(dense_leaf, members, tmp_path):
    """A serving engine packs q/k/v (and gate/up) into one weight and refuses a
    group whose shards disagree."""
    parent = "model.layers.0.self_attn" if "q_proj" in members else "model.layers.0.mlp"
    tensors = {}
    for leaf in members:
        if leaf == dense_leaf:
            tensors.update(dense_module(f"{parent}.{leaf}"))
        else:
            tensors.update(quantized_module(f"{parent}.{leaf}"))
    root = one_module_checkpoint(
        tmp_path / dense_leaf,
        tensors,
        config=build_config(ignore=[rf"re:.*{dense_leaf}$"]),
    )
    proc = run("validate", str(root))
    assert proc.returncode == EXIT_INVALID_ARTIFACT, proc.stdout
    assert "share one quantization scheme" in proc.stdout


# ======================================================
# The config itself
# ======================================================


@pytest.mark.parametrize(
    "mutate",
    [
        lambda q: q.update(config_groups=[1, 2]),
        lambda q: q.update(ignore="lm_head"),
        lambda q: q["config_groups"]["group_0"]["weights"].update(group_size="abc"),
        lambda q: q["config_groups"]["group_0"]["weights"].update(group_size=0.5),
        lambda q: q["config_groups"]["group_0"]["weights"].update(block_structure="x"),
    ],
)
def test_a_malformed_config_field_is_a_finding_not_a_traceback(mutate, tmp_path):
    config = build_config()
    mutate(config["quantization_config"])
    root = make_checkpoint(tmp_path / "malformed", config=config)
    proc = run("validate", str(root))
    assert "Traceback" not in proc.stderr, proc.stderr
    assert proc.returncode == EXIT_INVALID_ARTIFACT, proc.stdout
    rep = run("report", str(root))
    assert "Traceback" not in rep.stderr, rep.stderr
    assert rep.returncode == EXIT_OK


def test_an_ignore_pattern_that_does_not_compile_fails(tmp_path):
    """Every upstream matcher raises on it, so it does not "match nothing"."""
    root = make_checkpoint(
        tmp_path / "badre",
        ignore=[r"re:.*lm_head$", r"re:.*embed_tokens$", "re:.*vision_tower("],
    )
    proc = run("validate", str(root))
    assert proc.returncode == EXIT_INVALID_ARTIFACT, proc.stdout
    assert "does not compile" in proc.stdout


def test_compressed_tensors_must_parse_the_config(good_checkpoint):
    parses = checks_of(validate_json(good_checkpoint), "compressed-tensors parses")
    assert parses and parses[0]["status"] == "ok"


# ======================================================
# Shards are accepted only if safetensors would open them
# ======================================================


def _good_entries():
    entries = {
        "model.layers.0.mlp.down_proj.weight": {
            "dtype": "F8_E4M3",
            "shape": [8, 64],
            "data_offsets": [0, 512],
        },
        "model.layers.0.mlp.down_proj.weight_scale": {
            "dtype": "U8",
            "shape": [8, 2],
            "data_offsets": [512, 528],
        },
    }
    data = b"\x38" * 512 + b"\x7f" * 16
    return entries, data


@pytest.mark.parametrize(
    "label,mutate",
    [
        ("trailing", lambda e, d: (e, d + b"\x00" * 16)),
        (
            "gap",
            lambda e, d: (
                {
                    **e,
                    "model.layers.0.mlp.down_proj.weight_scale": {
                        **e["model.layers.0.mlp.down_proj.weight_scale"],
                        "data_offsets": [576, 592],
                    },
                },
                d[:512] + b"\x00" * 64 + d[512:],
            ),
        ),
        (
            "overlap",
            lambda e, d: (
                {
                    **e,
                    "model.layers.0.mlp.down_proj.weight_scale": {
                        **e["model.layers.0.mlp.down_proj.weight_scale"],
                        "data_offsets": [496, 512],
                    },
                },
                d[:512],
            ),
        ),
        (
            "float offsets",
            lambda e, d: (
                {
                    **e,
                    "model.layers.0.mlp.down_proj.weight_scale": {
                        **e["model.layers.0.mlp.down_proj.weight_scale"],
                        "data_offsets": [512.0, 528],
                    },
                },
                d,
            ),
        ),
        (
            "negative",
            lambda e, d: (
                {
                    **e,
                    "model.layers.0.mlp.down_proj.weight": {
                        **e["model.layers.0.mlp.down_proj.weight"],
                        "data_offsets": [-8, 512],
                    },
                },
                d,
            ),
        ),
    ],
)
def test_a_shard_safetensors_would_refuse_fails(label, mutate, tmp_path):
    entries, data = mutate(*_good_entries())
    root = tmp_path / label.replace(" ", "-")
    root.mkdir()
    write_raw_shard(root / "model.safetensors", entries, data)
    (root / "config.json").write_text(json.dumps(build_config(ignore=[])))
    proc = run("validate", str(root))
    assert proc.returncode == EXIT_INVALID_ARTIFACT, f"{label}:\n{proc.stdout}"
    assert "Traceback" not in proc.stderr


def test_metadata_must_map_strings_to_strings(tmp_path):
    entries, data = _good_entries()
    root = tmp_path / "meta"
    root.mkdir()
    write_raw_shard(
        root / "model.safetensors", entries, data, {"__metadata__": {"a": 1}}
    )
    (root / "config.json").write_text(json.dumps(build_config(ignore=[])))
    proc = run("validate", str(root))
    assert proc.returncode == EXIT_INVALID_ARTIFACT
    assert "__metadata__" in proc.stdout


@pytest.mark.parametrize("shape", [[8, None], [[8], [64]], ["8", 64], [8, -1]])
def test_a_malformed_shape_is_a_finding_not_a_traceback(shape, tmp_path):
    entries, data = _good_entries()
    entries["model.layers.0.mlp.down_proj.weight"]["shape"] = shape
    root = tmp_path / "shape"
    root.mkdir()
    write_raw_shard(root / "model.safetensors", entries, data)
    (root / "config.json").write_text(json.dumps(build_config(ignore=[])))
    proc = run("validate", str(root))
    assert "Traceback" not in proc.stderr, proc.stderr
    assert proc.returncode == EXIT_INVALID_ARTIFACT
    assert run("report", str(root)).returncode == EXIT_OK


def test_validate_fails_on_a_truncated_shard(tmp_path):
    root = make_checkpoint(tmp_path / "truncated")
    shard = sorted(root.glob("*.safetensors"))[0]
    blob = shard.read_bytes()
    shard.write_bytes(blob[: len(blob) // 2])
    proc = run("validate", str(root))
    assert proc.returncode == EXIT_INVALID_ARTIFACT, proc.stdout
    assert "truncated" in proc.stdout


def test_validate_fails_on_a_header_that_lies_about_its_length(tmp_path):
    root = make_checkpoint(tmp_path / "liar")
    shard = sorted(root.glob("*.safetensors"))[0]
    blob = bytearray(shard.read_bytes())
    blob[0:8] = struct.pack("<Q", 1 << 60)
    shard.write_bytes(bytes(blob))
    proc = run("validate", str(root))
    assert proc.returncode == EXIT_INVALID_ARTIFACT
    assert "byte header" in proc.stdout


def test_a_tensor_name_in_two_shards_fails(tmp_path):
    root = make_checkpoint(tmp_path / "dup-name")
    shards = sorted(root.glob("model-*.safetensors"))
    extra = quantized_module("model.layers.0.self_attn.q_proj")
    write_safetensors(shards[1], extra)  # shard 1 now repeats shard 0's names
    proc = run("validate", str(root))
    assert proc.returncode == EXIT_INVALID_ARTIFACT
    assert "in both" in proc.stdout


# ------------------------------------------------------------- dtypes --


def test_an_e8m0_scale_is_understood_and_scanned(tmp_path):
    tensors = quantized_module("model.layers.0.mlp.down_proj")
    tensors["model.layers.0.mlp.down_proj.weight_scale"] = (
        "F8_E8M0",
        (ROWS, 2),
        b"\x7f" * (ROWS * 2),
    )
    root = one_module_checkpoint(tmp_path / "e8m0", tensors)
    assert run("validate", str(root), "--no-dequantize").returncode == EXIT_OK

    tensors["model.layers.0.mlp.down_proj.weight_scale"] = (
        "F8_E8M0",
        (ROWS, 2),
        b"\xff" * (ROWS * 2),
    )
    root = one_module_checkpoint(tmp_path / "e8m0-nan", tensors)
    proc = run("validate", str(root), "--no-dequantize")
    assert proc.returncode == EXIT_INVALID_ARTIFACT
    assert "non-finite" in proc.stdout


def test_a_dtype_tag_safetensors_refuses_fails_even_without_dequantize(tmp_path):
    """Not a gap in this tool's table: the installed loader cannot open it."""
    tensors = quantized_module("model.layers.0.mlp.down_proj")
    tensors["model.extra.weight"] = ("F7_FUTURE", (8,), b"\x00" * 8)
    root = one_module_checkpoint(tmp_path / "future", tensors)
    proc = run("validate", str(root), "--no-dequantize")
    assert proc.returncode == EXIT_INVALID_ARTIFACT, proc.stdout
    assert "can load" in proc.stdout
    assert "F7_FUTURE" in proc.stdout


def test_a_dtype_tag_only_this_table_lacks_is_a_note(tmp_path, monkeypatch):
    """A tag newer than the table, which safetensors itself accepts, is a gap
    in this tool's knowledge and must never become a refusal."""
    from llmcompressor_cli import _checkpoint
    from llmcompressor_cli.validate import validate

    tensors = quantized_module("model.layers.0.mlp.down_proj")
    tensors["model.extra.weight"] = ("F8_E8M0", (8,), b"\x7f" * 8)
    root = one_module_checkpoint(tmp_path / "newer", tensors)
    monkeypatch.delitem(_checkpoint.DTYPE_BITS, "F8_E8M0")
    result = validate(root, dequantize=False)
    assert result.ok, result.problems
    notes = [c for c in result.checks if c.status == "note"]
    assert any("accepted by safetensors" in c.detail for c in notes)


# ------------------------------------------------------------- the index --


def test_multi_shard_without_an_index_fails(tmp_path):
    root = make_checkpoint(tmp_path / "no-index", write_index=False)
    proc = run("validate", str(root))
    assert proc.returncode == EXIT_INVALID_ARTIFACT, proc.stdout
    assert "no *safetensors.index.json" in proc.stdout


def test_single_shard_without_an_index_is_fine(tmp_path):
    root = make_checkpoint(tmp_path / "one", shards=1, write_index=False)
    proc = run("validate", str(root))
    assert proc.returncode == EXIT_OK, proc.stdout
    assert "needs none" in proc.stdout


def test_a_consolidated_index_name_is_honoured(tmp_path):
    root = make_checkpoint(
        tmp_path / "mistral", index_name="consolidated.safetensors.index.json"
    )
    proc = run("validate", str(root))
    assert proc.returncode == EXIT_OK, proc.stdout
    assert "consolidated.safetensors.index.json maps all" in proc.stdout


def test_the_standard_index_wins_when_several_exist(tmp_path):
    root = make_checkpoint(tmp_path / "both")
    (root / "consolidated.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 1}, "weight_map": {"x": "nope"}})
    )
    proc = run("validate", str(root))
    assert proc.returncode == EXIT_OK, proc.stdout
    assert "model.safetensors.index.json maps all" in proc.stdout


@pytest.mark.parametrize(
    "body",
    [
        "{not json",
        json.dumps({"weight_map": []}),
        json.dumps({"weight_map": {}, "metadata": []}),
    ],
)
def test_a_corrupt_index_fails(body, tmp_path):
    root = make_checkpoint(tmp_path / "corrupt-index")
    (root / "model.safetensors.index.json").write_text(body)
    proc = run("validate", str(root))
    assert proc.returncode == EXIT_INVALID_ARTIFACT, proc.stdout
    assert run("report", str(root)).returncode == EXIT_OK


def test_an_index_naming_a_missing_file_fails(tmp_path):
    """vLLM raises FileNotFoundError for weight files the index references
    but the directory lacks."""
    root = make_checkpoint(tmp_path / "renamed")
    shard = sorted(root.glob("model-*.safetensors"))[1]
    shard.rename(root / "renamed.safetensors")
    proc = run("validate", str(root))
    assert proc.returncode == EXIT_INVALID_ARTIFACT, proc.stdout
    assert "which does not exist" in proc.stdout


def test_an_index_mapping_a_tensor_to_the_wrong_file_fails(tmp_path):
    root = make_checkpoint(tmp_path / "swapped")
    index_path = root / "model.safetensors.index.json"
    index = json.loads(index_path.read_text())
    a, b = (
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.1.self_attn.q_proj.weight",
    )
    index["weight_map"][a], index["weight_map"][b] = (
        index["weight_map"][b],
        index["weight_map"][a],
    )
    index_path.write_text(json.dumps(index))
    proc = run("validate", str(root))
    assert proc.returncode == EXIT_INVALID_ARTIFACT, proc.stdout
    assert "the index maps it to" in proc.stdout


def test_a_total_size_mismatch_is_a_note_not_a_failure(tmp_path):
    """No loader reads total_size, and producers disagree on what it counts."""
    root = make_checkpoint(tmp_path / "bad-total", total_size=12345)
    proc = run("validate", str(root))
    assert proc.returncode == EXIT_OK, proc.stdout
    assert "matches neither convention" in proc.stdout


def test_a_total_size_counting_file_bytes_agrees(tmp_path):
    """The convention compressed-tensors' save_mtp_tensors_to_checkpoint
    writes: shard file sizes, headers included."""
    root = make_checkpoint(tmp_path / "files")
    file_bytes = sum(p.stat().st_size for p in root.glob("model-*.safetensors"))
    index_path = root / "model.safetensors.index.json"
    index = json.loads(index_path.read_text())
    index["metadata"]["total_size"] = file_bytes
    index_path.write_text(json.dumps(index))
    proc = run("validate", str(root))
    assert proc.returncode == EXIT_OK, proc.stdout
    assert "equals the shard file sizes" in proc.stdout
    assert report_json(root)["bytes"]["index_agrees"] is True


def test_an_absent_total_size_is_not_reported_as_agreeing(tmp_path):
    root = make_checkpoint(tmp_path / "no-total")
    index_path = root / "model.safetensors.index.json"
    index = json.loads(index_path.read_text())
    index["metadata"] = {}
    index_path.write_text(json.dumps(index))
    proc = run("validate", str(root))
    assert proc.returncode == EXIT_OK
    assert "states no integer metadata.total_size" in proc.stdout
    assert "total_size equals" not in proc.stdout


def test_a_second_copy_of_the_weights_is_not_double_counted(tmp_path):
    root = make_checkpoint(tmp_path / "dup")
    first = sorted(root.glob("model-*.safetensors"))[0]
    (root / "consolidated.safetensors").write_bytes(first.read_bytes())
    proc = run("validate", str(root))
    assert proc.returncode == EXIT_OK, proc.stdout
    assert "not part of the checkpoint a loader reads" in proc.stdout
    rep = report_json(root)
    assert rep["bytes"]["index_agrees"] is True
    assert rep["scale_overhead"]["agrees"] is True


def test_a_sidecar_without_an_index_is_not_counted(tmp_path):
    """Without an index a loader reads model.safetensors only."""
    root = make_checkpoint(tmp_path / "sidecar", shards=1, write_index=False)
    write_safetensors(
        root / "adapter_model.safetensors",
        {"base_model.layers.0.lora_A.weight": ("BF16", (8, 8), b"\x00" * 128)},
    )
    proc = run("validate", str(root))
    assert proc.returncode == EXIT_OK, proc.stdout
    payload = validate_json(root)
    assert payload["counts"]["shards"] == 1


# ------------------------------------------------------- NaN and the sample --


@pytest.mark.parametrize("layout", ["mxfp8", "nvfp4", "w4a16_pack", "fp8_block"])
def test_validate_fails_on_a_nan_scale(layout, tmp_path):
    root = make_checkpoint(tmp_path / layout, layout=layout, scale_byte=SCALE_NAN_BYTE)
    proc = run("validate", str(root))
    assert proc.returncode == EXIT_INVALID_ARTIFACT, proc.stdout
    assert "non-finite" in proc.stdout


def test_the_nonfinite_count_is_the_true_total_not_the_sample(tmp_path):
    rows, k = 8, 1024
    groups = k // GROUP_SIZE
    tensors = {
        "model.layers.0.mlp.down_proj.weight": (
            "F8_E4M3",
            (rows, k),
            b"\x38" * (rows * k),
        ),
        "model.layers.0.mlp.down_proj.weight_scale": (
            "U8",
            (rows, groups),
            b"\xff" * (rows * groups),
        ),
    }
    root = one_module_checkpoint(tmp_path / "all-nan", tensors)
    scan = [c for c in validate_json(root)["checks"] if "non-finite" in c["name"]]
    assert scan and scan[0]["status"] == "FAIL"
    assert f"{rows * groups} non-finite" in scan[0]["detail"], scan[0]["detail"]


def test_nan_in_an_activation_or_kv_scale_is_caught(tmp_path):
    nan32 = struct.pack("<f", float("nan"))
    tensors = quantized_module("model.layers.0.mlp.down_proj")
    for leaf in ("input_scale", "k_scale", "v_scale"):
        tensors[f"model.layers.0.self_attn.{leaf}"] = ("F32", (1,), nan32)
    root = one_module_checkpoint(tmp_path / "kv-nan", tensors)
    proc = run("validate", str(root))
    assert proc.returncode == EXIT_INVALID_ARTIFACT, proc.stdout
    assert "non-finite" in proc.stdout


def test_packed_payload_bytes_are_not_read_as_nan_scales(tmp_path):
    """``weight_packed`` is the payload: 0xFF is an ordinary pair of nibbles."""
    tensors = {
        "model.layers.0.mlp.down_proj.weight_packed": (
            "U8",
            (ROWS, 32),
            b"\xff" * (ROWS * 32),
        ),
        "model.layers.0.mlp.down_proj.weight_scale": (
            "U8",
            (ROWS, 2),
            b"\x7f" * (ROWS * 2),
        ),
    }
    root = one_module_checkpoint(tmp_path / "ff", tensors, layout="mxfp4")
    proc = run("validate", str(root), "--no-dequantize")
    assert proc.returncode == EXIT_OK, proc.stdout
    assert "no non-finite" in proc.stdout


def test_a_dtype_the_scanner_cannot_decode_is_named(tmp_path):
    tensors = quantized_module("model.layers.0.mlp.down_proj")
    tensors["model.layers.0.mlp.down_proj.weight_scale"] = ("U16", (8, 2), b"\x00" * 32)
    root = one_module_checkpoint(tmp_path / "u16", tensors)
    payload = validate_json(root, "--no-dequantize")
    assert any("cannot decode" in c["name"] for c in payload["checks"])


@pytest.mark.parametrize("dtype,blob", [("F8_E5M2", b"\xff"), ("F64", b"\xff" * 8)])
def test_every_scannable_dtype_is_actually_scanned(dtype, blob, tmp_path):
    tensors = quantized_module("model.layers.0.mlp.down_proj")
    tensors["model.layers.0.mlp.down_proj.weight_scale"] = (dtype, (8, 2), blob * 16)
    root = one_module_checkpoint(tmp_path / dtype, tensors)
    proc = run("validate", str(root), "--no-dequantize")
    assert proc.returncode == EXIT_INVALID_ARTIFACT, proc.stdout
    assert "non-finite" in proc.stdout


def test_decompression_catches_a_payload_that_decodes_to_nan(tmp_path):
    """Every scale is healthy, but the fp8 payload holds NaN codes, which only
    decompression reveals."""
    tensors = quantized_module("model.layers.0.mlp.down_proj")
    tensors["model.layers.0.mlp.down_proj.weight"] = (
        "F8_E4M3",
        (ROWS, 64),
        b"\x7f" * (ROWS * 64),
    )
    root = one_module_checkpoint(tmp_path / "nan-payload", tensors)
    proc = run("validate", str(root))
    assert proc.returncode == EXIT_INVALID_ARTIFACT, proc.stdout
    assert "non-finite value(s) after decompression" in proc.stdout


def test_a_model_that_decompresses_to_zero_fails(tmp_path):
    """An E8M0 scale of 0x00 is 2**-127: finite, and a zero model in all but
    name."""
    root = make_checkpoint(tmp_path / "zero", scale_byte=0x00)
    proc = run("validate", str(root))
    assert proc.returncode == EXIT_INVALID_ARTIFACT, proc.stdout
    assert "near-)zero" in proc.stdout


def test_a_peak_above_max_abs_fails_and_the_bound_is_honoured(tmp_path):
    """E8M0 code 147 is 2**20, so every 1.0 payload value decompresses to
    1048576: finite, non-zero, and above the default 1e4 bound. The same
    checkpoint passes once the bound is raised above that peak, so the failure
    is the threshold and nothing else."""
    root = make_checkpoint(tmp_path / "huge", scale_byte=127 + 20)
    proc = run("validate", str(root))
    assert proc.returncode == EXIT_INVALID_ARTIFACT, proc.stdout
    assert "peak |w| = 1.049e+06 exceeds 10000" in proc.stdout

    proc = run("validate", str(root), "--max-abs", "1e7")
    assert proc.returncode == EXIT_OK, proc.stdout
    deq = checks_of(validate_json(root, "--max-abs", "1e7"), "decompressed")
    assert [c["status"] for c in deq] == ["ok"]
    assert "peak |w| = 1.049e+06" in deq[0]["name"]


def test_a_k_compressed_tensors_cannot_decompress_is_a_skip_not_a_pass(tmp_path):
    """compressed-tensors' own compressor refuses a K that is not a multiple of
    the group size. That is reported as a skip naming its error, never as a
    successful decompression."""
    rows, k = 8, 70
    groups = -(-k // GROUP_SIZE)
    tensors = {
        "model.layers.0.mlp.down_proj.weight": (
            "F8_E4M3",
            (rows, k),
            b"\x38" * (rows * k),
        ),
        "model.layers.0.mlp.down_proj.weight_scale": (
            "U8",
            (rows, groups),
            bytes([127]) * (rows * groups),
        ),
    }
    root = one_module_checkpoint(tmp_path / "ragged", tensors)
    payload = validate_json(root)
    assert checks_of(payload, "geometry")[0]["status"] == "ok"
    deq = checks_of(payload, "dequantize")
    assert deq and deq[0]["status"] == "skip"
    assert "could not decompress" in deq[0]["detail"]


def test_an_over_wide_scale_grid_is_a_geometry_failure(tmp_path):
    tensors = quantized_module("model.layers.0.mlp.down_proj")
    tensors["model.layers.0.mlp.down_proj.weight_scale"] = (
        "U8",
        (8, 128),
        b"\x7f" * 1024,
    )
    root = one_module_checkpoint(tmp_path / "over-wide", tensors)
    proc = run("validate", str(root))
    assert proc.returncode == EXIT_INVALID_ARTIFACT, proc.stdout
    assert "weight_scale is [8, 128]" in proc.stdout


def test_validate_names_skipped_checks_in_the_headline(good_checkpoint):
    proc = run("validate", str(good_checkpoint), "--no-dequantize")
    assert proc.returncode == EXIT_OK
    assert "SKIPPED, not run" in proc.stdout


def test_validate_json_carries_every_check_and_a_summary(good_checkpoint):
    payload = validate_json(good_checkpoint)
    assert payload["schema_version"] == 1
    assert payload["ok"] is True
    summary = payload["summary"]
    assert summary["failed"] == 0 and summary["problems"] == 0
    # The fixture has no fused sibling set, so that check compared nothing.
    skipped = [c["name"] for c in payload["checks"] if c["status"] == "skip"]
    assert skipped == ["fused siblings share one quantization scheme"], skipped
    assert summary["skipped"] == 1
    assert summary["ran"] == summary["passed"] + summary["failed"]
    assert payload["counts"]["quantized"] == 4
    assert payload["counts"]["passthrough"] >= 1
    assert {c["status"] for c in payload["checks"]} <= {"ok", "FAIL", "skip", "note"}


def test_a_failed_verdict_survives_a_reader_that_closes_early(tmp_path):
    """``validate --json | head`` must still exit 3: the verdict is computed
    before anything is written."""
    tensors = {}
    for i in range(3000):
        tensors.update(quantized_module(f"model.layers.{i}.mlp.down_proj"))
        tensors[f"model.layers.{i}.mlp.down_proj.weight_scale"] = (
            "U8",
            (ROWS, 4),
            b"\x7f" * (ROWS * 4),
        )
    root = one_module_checkpoint(tmp_path / "big", tensors)
    env = dict(os.environ, NO_COLOR="1")
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "llmcompressor_cli",
            "validate",
            str(root),
            "--json",
            "--no-dequantize",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
    )
    proc.stdout.read(64)
    proc.stdout.close()
    proc.wait(timeout=600)
    assert proc.returncode == EXIT_INVALID_ARTIFACT
    assert b"Traceback" not in proc.stderr.read()


class _ClosedPipeWithoutFileDescriptor:
    """A stdout replacement, as a test runner or embedding host installs, that
    has no ``fileno()`` and whose reader has gone."""

    encoding = "utf-8"

    def write(self, text):
        raise BrokenPipeError

    def flush(self):
        pass


@pytest.mark.parametrize("args", [("schemes",), ("schemes", "--json")])
def test_a_closed_pipe_without_a_file_descriptor_keeps_the_exit_code(args, monkeypatch):
    from llmcompressor_cli.main import main

    monkeypatch.setattr(sys, "stdout", _ClosedPipeWithoutFileDescriptor())
    assert main(list(args)) == EXIT_OK


# ------------------------------------------------------------------ report --


def test_report_never_judges_a_readable_checkpoint(tmp_path):
    root = make_checkpoint(tmp_path / "broken", scale_byte=SCALE_NAN_BYTE)
    assert run("report", str(root)).returncode == EXIT_OK
    assert run("validate", str(root)).returncode == EXIT_INVALID_ARTIFACT


def test_report_rejects_a_missing_src_directory(good_checkpoint, tmp_path):
    proc = run("report", str(good_checkpoint), "--src", str(tmp_path / "typo"))
    assert proc.returncode == EXIT_USAGE
    assert "no such directory" in proc.stderr


def test_report_attributes_each_ignored_module_to_its_pattern(good_checkpoint):
    payload = report_json(good_checkpoint)
    assert payload["ignore"]["matched"][r"re:.*lm_head$"] == 1
    assert payload["ignore"]["matched"][r"re:.*embed_tokens$"] == 1
    assert payload["modules"]["ignored"] == 2


def test_report_credits_every_matching_pattern_not_just_the_first(tmp_path):
    root = make_checkpoint(
        tmp_path / "overlap",
        ignore=[r"re:.*lm_head$", r"re:.*head$", r"re:.*embed_tokens$"],
    )
    payload = report_json(root)
    assert payload["ignore"]["matched"][r"re:.*head$"] == 1
    assert payload["ignore"]["unmatched"] == []


def test_report_never_credits_a_pattern_with_a_quantized_module(tmp_path):
    tensors = quantized_module("model.layers.0.mlp.down_proj")
    tensors.update(quantized_module("lm_head"))
    root = one_module_checkpoint(
        tmp_path / "contradiction", tensors, config=build_config()
    )
    payload = report_json(root)
    assert payload["ignore"]["matched"].get(r"re:.*lm_head$", 0) == 0
    assert payload["modules"]["quantized_but_ignored"] == 1
    assert any("quantized anyway" in w for w in payload["warnings"])


def test_report_reports_default_ignore_membership(good_checkpoint):
    ignore = report_json(good_checkpoint)["ignore"]
    assert ignore["library_default_available"] is True
    assert r"re:.*lm_head$" in ignore["in_library_default"]
    assert ignore["not_in_library_default"] == []


def test_unknown_default_ignore_membership_is_null_not_empty(good_checkpoint, tmp_path):
    """When llmcompressor cannot be imported, membership is unknown, which is
    not the same as "in no default"."""
    block = tmp_path / "block"
    block.mkdir()
    (block / "sitecustomize.py").write_text(
        "import sys\n"
        "from importlib.abc import MetaPathFinder\n"
        "class B(MetaPathFinder):\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name == 'llmcompressor' or name.startswith('llmcompressor.'):\n"
        "            raise ImportError('blocked')\n"
        "sys.meta_path.insert(0, B())\n"
    )
    # Prepended, not substituted: the suite may be pointed at another
    # compressed-tensors through PYTHONPATH, and this subprocess must keep it.
    inherited = os.environ.get("PYTHONPATH", "")
    env = {
        "PYTHONPATH": os.pathsep.join(
            p for p in (str(block), str(_SRC), inherited) if p
        )
    }
    proc = run("report", str(good_checkpoint), "--json", env=env)
    ignore = json.loads(proc.stdout)["ignore"]
    assert ignore["library_default_available"] is False
    assert ignore["in_library_default"] is None
    assert ignore["not_in_library_default"] is None
    assert "origin unknown" in run("report", str(good_checkpoint), env=env).stdout


def test_unmatched_default_patterns_are_expected_and_caller_ones_are_flagged(tmp_path):
    from llmcompressor.entrypoints.model_free.converter import DEFAULT_IGNORE

    root = make_checkpoint(
        tmp_path / "dense", ignore=list(DEFAULT_IGNORE) + [r"re:.*\.nonexistent$"]
    )
    proc = run("report", str(root))
    assert proc.returncode == EXIT_OK
    assert "match nothing here, which is expected" in proc.stdout
    assert "1 pattern(s) outside DEFAULT_IGNORE match nothing here" in proc.stdout


def test_a_tied_lm_head_is_not_called_a_typo(tmp_path):
    """oneshot's usual ``ignore: ["lm_head"]`` on a model with tied embeddings
    matches nothing, because a tied lm_head is not stored."""
    tensors = quantized_module("model.layers.0.mlp.down_proj")
    tensors.update(dense_module("model.embed_tokens"))
    config = build_config(ignore=["lm_head"])
    config["tie_word_embeddings"] = True
    root = one_module_checkpoint(tmp_path / "tied", tensors, config=config)
    proc = run("report", str(root))
    assert proc.returncode == EXIT_OK
    assert "tied to the input embeddings" in proc.stdout
    assert "usually a typo" not in proc.stdout


_IMPORTS_LLMCOMPRESSOR = (
    "import sys\n"
    "from llmcompressor_cli.main import main\n"
    "code = main(['report', sys.argv[1], '--json'])\n"
    "print('llmcompressor' in sys.modules, file=sys.stderr)\n"
    "sys.exit(code)\n"
)


def _report_imports_llmcompressor(root) -> bool:
    """Whether ``report`` imported the library, observed in a fresh process.

    The verb's own ``library_default_available`` cannot say: it is null
    whenever there is no ignore list, whether or not the import ran."""
    proc = subprocess.run(
        [sys.executable, "-c", _IMPORTS_LLMCOMPRESSOR, str(root)],
        capture_output=True,
        text=True,
        env={**os.environ, "NO_COLOR": "1"},
    )
    assert proc.returncode == EXIT_OK, proc.stderr
    json.loads(proc.stdout)
    verdict = proc.stderr.strip().splitlines()[-1]
    assert verdict in ("True", "False"), proc.stderr
    return verdict == "True"


def test_report_skips_the_library_import_when_there_is_nothing_to_attribute(tmp_path):
    root = make_checkpoint(tmp_path / "no-ignore", ignore=[])
    assert report_json(root)["ignore"]["library_default_available"] is None
    assert _report_imports_llmcompressor(root) is False
    # The probe can see the import: with patterns to attribute, it happens.
    assert _report_imports_llmcompressor(make_checkpoint(tmp_path / "ignore")) is True


def test_report_quantized_modules_ratio_counts_the_scales(
    good_checkpoint, source_checkpoint
):
    """bf16 -> fp8 halves the payload exactly; the scales are part of what
    quantizing those modules costs, so the ratio is 2 / (1 + 1/32)."""
    payload = report_json(good_checkpoint, "--src", str(source_checkpoint))
    modules = payload["ratios"]["quantized_modules"]
    assert modules > payload["ratios"]["overall"]
    assert modules == pytest.approx(2 / (1 + 1 / GROUP_SIZE))
    b = payload["bytes"]
    assert b["out_quantized_modules"] == (
        b["out_quantized_payload"]
        + b["out_quantized_qparams"]
        + b["out_quantized_other"]
    )


def test_report_ratio_covers_only_modules_present_on_both_sides(
    good_checkpoint, tmp_path
):
    """Fused or renamed modules (split MoE experts, say) exist on one side
    only; comparing totals would set unlike against unlike."""
    src = tmp_path / "partial-src"
    src.mkdir()
    write_safetensors(
        src / "model.safetensors", dense_module("model.layers.0.self_attn.q_proj")
    )
    (src / "config.json").write_text(json.dumps({"model_type": "llama"}))
    payload = report_json(good_checkpoint, "--src", str(src))
    assert payload["bytes"]["quantized_modules_compared"] == 1
    assert payload["ratios"]["quantized_modules"] == pytest.approx(2 / (1 + 1 / 32))
    assert any("only 1 of 4" in w for w in payload["warnings"])


def test_report_warns_when_src_shares_no_modules_with_the_output(tmp_path):
    out = make_checkpoint(tmp_path / "split")
    src = tmp_path / "fused"
    src.mkdir()
    write_safetensors(
        src / "model.safetensors", dense_module("model.layers.0.self_attn.qkv_proj")
    )
    (src / "config.json").write_text(json.dumps({"model_type": "llama"}))
    payload = report_json(out, "--src", str(src))
    assert payload["ratios"]["quantized_modules"] is None
    assert any("shares no module names" in w for w in payload["warnings"])


def test_report_omits_ratios_rather_than_inventing_them(good_checkpoint):
    payload = report_json(good_checkpoint)
    assert payload["ratios"]["overall"] is None
    assert payload["bytes"]["src_total"] is None
    assert "not measured" in run("report", str(good_checkpoint)).stdout


@pytest.mark.parametrize(
    "layout,implied",
    [
        ("mxfp8", 1 / 32),
        ("w4a16_pack", 2 / 32),
        ("nvfp4", 1 / 16),  # the per-module global scale is excluded
        ("fp8_block", 2 / (128 * 128)),
    ],
)
def test_report_scale_overhead_agrees_with_the_declared_tile(layout, implied, tmp_path):
    root = make_checkpoint(tmp_path / layout, layout=layout)
    overhead = report_json(root)["scale_overhead"]
    assert overhead["implied_bytes_per_element"] == pytest.approx(implied)
    if layout == "fp8_block":
        # The fixture's 8x64 weights fill one partial 128x128 tile each.
        assert overhead["agrees"] is False
    else:
        assert overhead["agrees"] is True


def test_report_reads_the_legacy_block_spelling(tmp_path):
    weights = dict(LAYOUTS["fp8_block"].weights, block_structure="128x128")
    groups = {"g": {"targets": ["Linear"], "weights": weights}}
    root = make_checkpoint(
        tmp_path / "block-str",
        layout="fp8_block",
        config=build_config(layout="fp8_block", config_groups=groups),
    )
    overhead = report_json(root)["scale_overhead"]
    assert overhead["implied_bytes_per_element"] == pytest.approx(2 / (128 * 128))


def test_report_has_no_implied_overhead_for_a_channel_strategy(tmp_path):
    root = make_checkpoint(tmp_path / "channel", layout="fp8_channel")
    assert report_json(root)["scale_overhead"]["implied_bytes_per_element"] is None


def test_report_counts_only_the_wide_passthrough_modules(tmp_path):
    root = make_checkpoint(
        tmp_path / "f32", extra_tensors=dense_module("model.wide", dtype="F32")
    )
    payload = report_json(root)
    assert payload["modules"]["passthrough_wide"] == 1
    warning = [w for w in payload["warnings"] if "wide source dtype" in w]
    assert warning and warning[0].startswith("1 of "), warning


# ------------------------------------------------------------------ colour --


@pytest.mark.parametrize("args", [("schemes", "--info"), ("validate",), ("report",)])
def test_colour_stripped_output_is_byte_identical(args, good_checkpoint):
    full = list(args) + ([] if args[0] == "schemes" else [str(good_checkpoint)])
    plain = run(*full, env={"NO_COLOR": "1"})
    coloured = run(*full, env={"NO_COLOR": "", "FORCE_COLOR": "1"})
    assert plain.returncode == coloured.returncode
    assert "\x1b[" in coloured.stdout, "FORCE_COLOR produced no escapes"
    assert _ANSI.sub("", coloured.stdout) == plain.stdout


def test_force_colour_zero_disables_colour(good_checkpoint):
    proc = run("report", str(good_checkpoint), env={"NO_COLOR": "", "FORCE_COLOR": "0"})
    assert "\x1b[" not in proc.stdout


def test_json_stdout_carries_nothing_but_json(good_checkpoint):
    """Importing the library can log to stdout; that must never land in front
    of a ``--json`` payload."""
    for verb in ("validate", "report", "schemes"):
        target = [] if verb == "schemes" else [str(good_checkpoint)]
        proc = run(verb, *target, "--json", env={"NO_COLOR": "", "FORCE_COLOR": "1"})
        assert proc.stdout.lstrip().startswith("{"), proc.stdout[:200]
        json.loads(proc.stdout)
        assert "\x1b[" not in proc.stdout


# ------------------------------------------------------- library hygiene ----


def test_importing_the_cli_does_not_import_the_library_or_torch():
    """The read-only verbs must start where the llmcompressor package does not
    import, which is why the CLI is a sibling package rather than a
    subpackage."""
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, llmcompressor_cli.main;"
            "print('llmcompressor' in sys.modules, 'torch' in sys.modules)",
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "False False"


def test_nothing_in_the_library_imports_the_cli():
    offenders = []
    for path in (_SRC / "llmcompressor").rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            if any(
                n == "llmcompressor_cli" or n.startswith("llmcompressor_cli.")
                for n in names
            ):
                offenders.append(str(path))
    assert offenders == [], offenders


def test_cli_imports_only_public_symbols():
    """Every name the CLI imports from llmcompressor or compressed_tensors is in
    the ``__all__`` of the module that *defines* it -- resolved through
    ``obj.__module__``, since the package ``__init__`` files re-export with
    ``import *`` and define no ``__all__`` of their own. The one exception is
    ``schemes.py``'s documented ``PRESET_SCHEMES`` fallback."""
    import importlib

    allowed = {("compressed_tensors.quantization.quant_scheme", "PRESET_SCHEMES")}
    offenders, checked = [], 0
    for path in sorted((_SRC / "llmcompressor_cli").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom) or not node.module:
                continue
            if node.module.split(".")[0] not in ("llmcompressor", "compressed_tensors"):
                continue
            module = importlib.import_module(node.module)
            for alias in node.names:
                if (node.module, alias.name) in allowed:
                    continue
                obj = getattr(module, alias.name)
                home = importlib.import_module(getattr(obj, "__module__", node.module))
                public = set(getattr(home, "__all__", ()))
                checked += 1
                if alias.name.startswith("_") or alias.name not in public:
                    offenders.append(f"{path.name}: {node.module}.{alias.name}")
    assert checked >= 7, "the test found too few imports to be checking anything"
    assert offenders == [], offenders
