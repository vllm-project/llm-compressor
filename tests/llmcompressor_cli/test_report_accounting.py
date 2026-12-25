# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""``report``'s accounting: what each ignore pattern matched, why a pattern
that matched nothing is expected to, which modules the scale overhead is
measured over, and which ``total_size`` convention an index follows; and,
for ``schemes``, that a preset with no weight arguments has no symmetry.

Most tests call :func:`report` and :func:`render` in process, because the
property under test is the accounting itself; one test drives the CLI to show
the keys they cover reach ``--json`` intact.
"""

import json
import os
import struct
import subprocess
import sys
from pathlib import Path

import pytest

from llmcompressor_cli._render import strip_ansi
from llmcompressor_cli.report import render, report

from .conftest import (
    HIDDEN,
    LAYERS,
    LAYOUTS,
    ROWS,
    build_config,
    dense_module,
    make_checkpoint,
    quantized_module,
    write_safetensors,
)

_SRC = Path(__file__).resolve().parents[2] / "src"


def _checkpoint(root, tensors, config):
    """A single-shard checkpoint holding exactly ``tensors``."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    write_safetensors(root / "model.safetensors", tensors)
    (root / "config.json").write_text(json.dumps(config))
    return root


def _plain(rep):
    return render(rep, color=False)


def _default_ignore():
    from llmcompressor.entrypoints.model_free.converter import DEFAULT_IGNORE

    return list(DEFAULT_IGNORE)


def _tied_config(ignore):
    config = build_config(ignore=ignore)
    config["tie_word_embeddings"] = True
    return config


def _pattern_line(text, pattern):
    lines = [ln for ln in text.splitlines() if ln.strip().startswith(pattern + " ")]
    assert len(lines) == 1, text
    return lines[0]


# ------------------------------------------------ patterns that hit quantized --


def test_a_pattern_that_matched_only_quantized_modules_is_not_unmatched(tmp_path):
    """An MoE router listed in ``ignore`` and quantized all the same: the
    pattern matched, so it must not be explained as covering an architecture
    this model does not have."""
    tensors = quantized_module("model.layers.0.mlp.gate")
    tensors.update(quantized_module("model.layers.0.mlp.down_proj"))
    tensors.update(dense_module("lm_head"))
    config = build_config(ignore=[r"re:.*mlp\.gate$", r"re:.*lm_head$"])
    rep = report(_checkpoint(tmp_path / "moe", tensors, config))

    ignore = rep["ignore"]
    assert ignore["quantized_anyway"] == {r"re:.*mlp\.gate$": 1}
    assert ignore["matched"] == {r"re:.*lm_head$": 1}
    assert ignore["unmatched"] == []
    assert ignore["unmatched_expected"] == []
    assert ignore["unmatched_reason"] == {}

    text = _plain(rep)
    line = _pattern_line(text, r"re:.*mlp\.gate$")
    assert "0 module(s), 1 quantized anyway" in line
    assert "match nothing here" not in text


def test_a_stored_and_quantized_lm_head_is_not_excused_by_tying(tmp_path):
    """``ignore: ["lm_head"]`` on a tied model whose head is stored and was
    quantized anyway: the tied-head note would explain away the defect."""
    tensors = quantized_module("model.layers.0.mlp.down_proj")
    tensors.update(quantized_module("lm_head"))
    tensors.update(dense_module("model.embed_tokens"))
    rep = report(_checkpoint(tmp_path / "tied", tensors, _tied_config(["lm_head"])))

    assert rep["ignore"]["quantized_anyway"] == {"lm_head": 1}
    assert rep["ignore"]["unmatched"] == []
    text = _plain(rep)
    assert "tied to the input embeddings" not in text
    assert "1 quantized anyway" in _pattern_line(text, "lm_head")


def test_a_caller_pattern_that_hit_quantized_modules_is_not_called_a_typo(tmp_path):
    root = make_checkpoint(
        tmp_path / "qproj",
        ignore=[r"re:.*lm_head$", r"re:.*embed_tokens$", r"re:.*q_proj$"],
    )
    rep = report(root)
    assert rep["ignore"]["quantized_anyway"] == {r"re:.*q_proj$": LAYERS}
    assert rep["modules"]["quantized_but_ignored"] == LAYERS
    text = _plain(rep)
    assert "usually a typo" not in text
    assert f"0 module(s), {LAYERS} quantized anyway" in text


def test_a_pattern_that_hit_both_kinds_reports_both_counts(tmp_path):
    tensors = quantized_module("model.layers.0.mlp.down_proj")
    tensors.update(dense_module("model.layers.1.mlp.down_proj"))
    config = build_config(ignore=[r"re:.*down_proj$"])
    rep = report(_checkpoint(tmp_path / "both", tensors, config))
    assert rep["ignore"]["matched"] == {r"re:.*down_proj$": 1}
    assert rep["ignore"]["quantized_anyway"] == {r"re:.*down_proj$": 1}
    assert "1 module(s), 1 quantized anyway" in _plain(rep)


# ------------------------------------------------------------- tied heads --


@pytest.mark.parametrize(
    "embed,pattern",
    [
        # transformers < 4.52 nested naming: the head sits under the LM.
        ("language_model.model.embed_tokens", "language_model.lm_head"),
        ("language_model.model.embed_tokens", r"re:.*language_model\.lm_head$"),
        # current naming: the head is at the root, the embedding nested.
        ("model.language_model.embed_tokens", "lm_head"),
        ("model.embed_tokens", "lm_head"),
    ],
)
def test_a_tied_unstored_head_is_expected_to_match_nothing(embed, pattern, tmp_path):
    prefix = embed.rsplit(".embed_tokens", 1)[0]
    tensors = quantized_module(f"{prefix}.layers.0.mlp.down_proj")
    tensors.update(dense_module(embed))
    rep = report(_checkpoint(tmp_path / "tied", tensors, _tied_config([pattern])))

    assert rep["ignore"]["unmatched"] == [pattern]
    assert rep["ignore"]["unmatched_reason"] == {pattern: "tied-lm-head"}
    assert rep["ignore"]["unmatched_expected"] == [pattern]
    text = _plain(rep)
    assert "tied to the input embeddings" in text
    assert "usually a typo" not in text


@pytest.mark.parametrize("top_level", [None, False])
def test_a_tie_recorded_only_in_text_config_is_read(top_level, tmp_path):
    """A vision-language config saved before transformers v5 can keep the flag
    in ``text_config`` alone; transformers' LlavaConfig and Qwen2_5_VLConfig
    read it from there whenever the top-level value is false or absent."""
    tensors = quantized_module("language_model.model.layers.0.mlp.down_proj")
    tensors.update(dense_module("language_model.model.embed_tokens"))
    config = build_config(ignore=["language_model.lm_head"])
    config["text_config"] = {"tie_word_embeddings": True}
    if top_level is not None:
        config["tie_word_embeddings"] = top_level
    rep = report(_checkpoint(tmp_path / "vlm", tensors, config))

    assert rep["ignore"]["tied_word_embeddings"] is True
    assert rep["ignore"]["unmatched_reason"] == {
        "language_model.lm_head": "tied-lm-head"
    }
    assert "tied to the input embeddings" in _plain(rep)


def test_an_untied_text_config_is_not_read_as_tied(tmp_path):
    tensors = quantized_module("language_model.model.layers.0.mlp.down_proj")
    tensors.update(dense_module("language_model.model.embed_tokens"))
    config = build_config(ignore=["language_model.lm_head"])
    config["text_config"] = {"tie_word_embeddings": False}
    rep = report(_checkpoint(tmp_path / "vlm", tensors, config))

    assert rep["ignore"]["tied_word_embeddings"] is False
    assert rep["ignore"]["unmatched_reason"] == {"language_model.lm_head": None}


def test_a_pattern_that_misses_a_stored_head_is_not_excused_by_tying(tmp_path):
    """The head is stored, under a nested name the pattern does not match: the
    tying does not explain that miss."""
    tensors = quantized_module("language_model.model.layers.0.mlp.down_proj")
    tensors.update(dense_module("language_model.model.embed_tokens"))
    tensors.update(dense_module("language_model.lm_head"))
    rep = report(_checkpoint(tmp_path / "stored", tensors, _tied_config(["lm_head"])))

    assert rep["ignore"]["unmatched_reason"] == {"lm_head": None}
    assert rep["ignore"]["unmatched_expected"] == []
    text = _plain(rep)
    assert "tied to the input embeddings" not in text
    assert "usually a typo" in text


def test_an_untied_model_gets_no_tied_head_excuse(tmp_path):
    tensors = quantized_module("model.layers.0.mlp.down_proj")
    tensors.update(dense_module("model.embed_tokens"))
    config = build_config(ignore=["lm_head"])
    rep = report(_checkpoint(tmp_path / "untied", tensors, config))
    assert rep["ignore"]["unmatched_reason"] == {"lm_head": None}


def test_a_tied_default_lm_head_pattern_gets_the_tied_explanation(tmp_path):
    """model_free_ptq on a tied model storing only embed_tokens: DEFAULT_IGNORE's
    lm_head entry misses because of the tying, not because the model lacks an
    architecture."""
    defaults = _default_ignore()
    lm_head = [p for p in defaults if "lm_head" in p]
    assert lm_head, defaults
    tensors = quantized_module("model.layers.0.mlp.down_proj")
    tensors.update(dense_module("model.embed_tokens"))
    rep = report(_checkpoint(tmp_path / "mf", tensors, _tied_config(defaults)))

    reasons = rep["ignore"]["unmatched_reason"]
    for pattern in lm_head:
        assert reasons[pattern] == "tied-lm-head"
    others = [p for p in rep["ignore"]["unmatched"] if p not in lm_head]
    assert others and all(reasons[p] == "default-ignore" for p in others)
    assert rep["ignore"]["unmatched_expected"] == rep["ignore"]["unmatched"]

    text = _plain(rep)
    assert (
        f"{len(others)} DEFAULT_IGNORE pattern(s) match nothing here, which is "
        "expected" in text
    )
    assert "tied to the input embeddings" in text


# ------------------------------------------------------- repeated patterns --


def test_a_repeated_ignore_pattern_counts_each_module_once(tmp_path):
    ignore = ["lm_head", r"re:.*embed_tokens$", "lm_head"]
    rep = report(make_checkpoint(tmp_path / "dup", ignore=ignore))

    assert rep["ignore"]["patterns"] == ignore
    assert rep["ignore"]["repeated"] == ["lm_head"]
    assert rep["ignore"]["matched"] == {"lm_head": 1, r"re:.*embed_tokens$": 1}
    assert rep["ignore"]["not_in_library_default"] == ["lm_head"]
    assert rep["modules"]["ignored"] == 2
    assert any("more than once" in w for w in rep["warnings"])

    text = _plain(rep)
    assert sum(ln.strip().startswith("lm_head ") for ln in text.splitlines()) == 1


def test_a_repeated_unmatched_pattern_is_listed_once(tmp_path):
    ignore = [r"re:.*lm_head$", r"re:.*embed_tokens$", "nope", "nope"]
    rep = report(make_checkpoint(tmp_path / "dup-miss", ignore=ignore))
    assert rep["ignore"]["unmatched"] == ["nope"]
    assert "1 pattern(s) outside DEFAULT_IGNORE match nothing" in _plain(rep)


# ------------------------------------------------- nothing weight-quantized --


def _kv_cache_only(root):
    tensors = dense_module("model.layers.0.mlp.down_proj")
    tensors["model.layers.0.self_attn.k_scale"] = ("F32", (1,), struct.pack("<f", 1))
    tensors["model.layers.0.self_attn.v_scale"] = ("F32", (1,), struct.pack("<f", 1))
    config = build_config(ignore=[], fmt="dense")
    config["quantization_config"]["config_groups"] = {}
    config["quantization_config"]["kv_cache_scheme"] = {
        "num_bits": 8,
        "type": "float",
        "symmetric": True,
        "strategy": "tensor",
        "dynamic": False,
    }
    return _checkpoint(root, tensors, config)


def test_a_weight_free_checkpoint_with_src_claims_no_layout_difference(tmp_path):
    out = _kv_cache_only(tmp_path / "kv")
    src = _checkpoint(
        tmp_path / "src", dense_module("model.layers.0.mlp.down_proj"), {}
    )
    rep = report(out, src_dir=src)
    assert rep["modules"]["quantized"] == 0
    assert rep["ratios"]["quantized_modules"] is None
    assert not any("differently laid-out" in w for w in rep["warnings"])
    assert rep["warnings"] == []

    text = _plain(rep)
    assert "none (nothing was weight-quantized)" in text
    assert "see the warning below" not in text


def test_quantized_modules_absent_from_src_still_warn(tmp_path):
    out = make_checkpoint(tmp_path / "split")
    src = _checkpoint(
        tmp_path / "fused", dense_module("model.layers.0.self_attn.qkv_proj"), {}
    )
    rep = report(out, src_dir=src)
    assert any("shares no module names" in w for w in rep["warnings"])
    assert "see the warning below" in _plain(rep)


# ---------------------------------------------------- scale-overhead subset --


def _mixed(down_targets, up_targets, *, down_format="nvfp4-pack-quantized"):
    """down_proj in NVFP4 and up_proj in per-channel FP8, as two groups."""
    nvfp4 = {"targets": down_targets, "weights": LAYOUTS["nvfp4"].weights}
    if down_format is not None:
        nvfp4["format"] = down_format
    groups = {
        "group_0": nvfp4,
        "group_1": {
            "targets": up_targets,
            "weights": LAYOUTS["fp8_channel"].weights,
            "format": "float-quantized",
        },
    }
    return build_config(ignore=[], fmt="mixed-precision", config_groups=groups)


def _mixed_tensors(down_layout="nvfp4"):
    tensors = quantized_module("model.layers.0.mlp.down_proj", layout=down_layout)
    tensors.update(quantized_module("model.layers.0.mlp.up_proj", layout="fp8_channel"))
    return tensors


# Per-channel BF16 scales over one ROWS x HIDDEN weight.
_FP8_CHANNEL_OVERHEAD = (ROWS * 2) / (ROWS * HIDDEN)


def test_a_resolved_packed_module_is_measured_exactly(tmp_path):
    """The control: each module resolves to one group, so the NVFP4 width is
    unpacked by its group's own format."""
    config = _mixed([r"re:.*down_proj$"], [r"re:.*up_proj$"])
    rep = report(_checkpoint(tmp_path / "resolved", _mixed_tensors(), config))
    ov = rep["scale_overhead"]
    nvfp4_scale = ROWS * (HIDDEN // 16)  # one F8 byte per 16 elements
    want = (nvfp4_scale + ROWS * 2) / (2 * ROWS * HIDDEN)
    assert ov["measured_bytes_per_element"] == pytest.approx(want)
    assert ov["unmeasured_modules"] == 0
    assert ov["approximate"] is False


@pytest.mark.parametrize(
    "label,down_targets,up_targets,down_format",
    [
        # No name target selects down_proj, and class-name targets in two
        # groups could: a checkpoint does not record which class it is.
        ("ambiguous", ["Linear"], [r"re:.*up_proj$", "Conv1D"], "nvfp4-pack-quantized"),
        # The group resolves but carries no format under mixed-precision.
        ("no-format", [r"re:.*down_proj$"], [r"re:.*up_proj$"], None),
        # The group resolves but its format has no packing to invert.
        ("unpacked-format", [r"re:.*down_proj$"], [r"re:.*up_proj$"], "dense"),
    ],
)
def test_a_packed_module_without_a_decided_packing_is_unmeasured(
    label, down_targets, up_targets, down_format, tmp_path
):
    """Counting the stored width as K would halve NVFP4's element count and
    report the result as exact. The module is left out of both sides of the
    ratio instead, and the figure is marked approximate."""
    config = _mixed(down_targets, up_targets, down_format=down_format)
    rep = report(_checkpoint(tmp_path / label, _mixed_tensors(), config))
    ov = rep["scale_overhead"]
    assert ov["unmeasured_modules"] == 1
    assert ov["approximate"] is True
    # Only up_proj is measured: its scales over its elements, nothing else.
    assert ov["measured_bytes_per_element"] == pytest.approx(_FP8_CHANNEL_OVERHEAD)
    warning = [w for w in rep["warnings"] if "no logical weight shape" in w]
    assert warning and "model.layers.0.mlp.down_proj" in warning[0]
    assert "covers the other 1" in warning[0]
    # The geometry line still describes every scale the modules carry.
    assert rep["geometry"]["scale_dtypes"] == ["BF16", "F8_E4M3"]
    assert "B/elem, approximate" in _plain(rep)


def test_overlapping_name_targets_resolve_as_the_loader_does(tmp_path):
    """Two groups' name targets select down_proj; compressed-tensors applies
    the first in sorted order (``re:.*down_proj$`` before ``re:.*mlp.*``), so
    its NVFP4 packing decides the element count and the figure is exact."""
    config = _mixed([r"re:.*down_proj$"], [r"re:.*mlp.*"])
    rep = report(_checkpoint(tmp_path / "overlap", _mixed_tensors(), config))
    ov = rep["scale_overhead"]
    nvfp4_scale = ROWS * (HIDDEN // 16)
    want = (nvfp4_scale + ROWS * 2) / (2 * ROWS * HIDDEN)
    assert ov["measured_bytes_per_element"] == pytest.approx(want)
    assert ov["unmeasured_modules"] == 0
    assert ov["approximate"] is False


def test_weight_shape_measures_a_packed_module_whatever_its_group(tmp_path):
    """``weight_shape`` is the logical shape itself, so no group is needed."""
    config = _mixed([r"re:.*down_proj$"], [r"re:.*mlp.*"], down_format="pack-quantized")
    config["quantization_config"]["config_groups"]["group_0"]["weights"] = LAYOUTS[
        "w4a16_pack"
    ].weights
    tensors = _mixed_tensors(down_layout="w4a16_pack")
    rep = report(_checkpoint(tmp_path / "shape", tensors, config))
    ov = rep["scale_overhead"]
    assert ov["unmeasured_modules"] == 0
    assert ov["approximate"] is False
    w4_scale = ROWS * (HIDDEN // 32) * 2  # one BF16 per 32 elements
    want = (w4_scale + ROWS * 2) / (2 * ROWS * HIDDEN)
    assert ov["measured_bytes_per_element"] == pytest.approx(want)


_NVFP4_OVERHEAD = (ROWS * (HIDDEN // 16)) / (ROWS * HIDDEN)


@pytest.mark.parametrize(
    "label,down_targets,up_targets",
    [
        # Two groups' name targets both select down_proj.
        ("named", [r"re:.*down_proj$"], [r"re:.*mlp.*"]),
        # Two groups carry class targets, so neither resolves for any module.
        ("classed", ["Linear"], ["Linear"]),
    ],
)
def test_claimants_that_pack_alike_decide_the_packing(
    label, down_targets, up_targets, tmp_path
):
    """No single group resolves, but every group packs NVFP4, so whichever
    governs down_proj its K is twice the stored width."""
    weights = LAYOUTS["nvfp4"].weights
    groups = {
        "group_0": {"targets": down_targets, "weights": weights},
        "group_1": {"targets": up_targets, "weights": weights},
    }
    config = build_config(ignore=[], fmt="nvfp4-pack-quantized", config_groups=groups)
    tensors = quantized_module("model.layers.0.mlp.down_proj", layout="nvfp4")
    tensors.update(quantized_module("model.layers.0.mlp.up_proj", layout="nvfp4"))
    rep = report(_checkpoint(tmp_path / label, tensors, config))
    ov = rep["scale_overhead"]
    assert ov["unmeasured_modules"] == 0
    assert ov["approximate"] is False
    assert ov["measured_bytes_per_element"] == pytest.approx(_NVFP4_OVERHEAD)
    assert not any("no logical weight shape" in w for w in rep["warnings"])


def test_a_packed_module_no_group_claims_is_unmeasured(tmp_path):
    """No group's targets select down_proj, so no loader would unpack it under
    any of this config's formats: its K is not decided here."""
    groups = {
        "group_0": {
            "targets": [r"re:.*up_proj$"],
            "weights": LAYOUTS["nvfp4"].weights,
        }
    }
    config = build_config(ignore=[], fmt="nvfp4-pack-quantized", config_groups=groups)
    tensors = quantized_module("model.layers.0.mlp.down_proj", layout="nvfp4")
    tensors.update(quantized_module("model.layers.0.mlp.up_proj", layout="nvfp4"))
    rep = report(_checkpoint(tmp_path / "unclaimed", tensors, config))
    ov = rep["scale_overhead"]
    assert ov["unmeasured_modules"] == 1
    assert ov["approximate"] is True
    assert ov["measured_bytes_per_element"] == pytest.approx(_NVFP4_OVERHEAD)


def test_nothing_measurable_measures_nothing(tmp_path):
    tensors = quantized_module("model.layers.0.mlp.down_proj", layout="nvfp4")
    config = _mixed(["Linear"], ["Conv1D"])
    rep = report(_checkpoint(tmp_path / "none", tensors, config))
    ov = rep["scale_overhead"]
    assert ov["measured_bytes_per_element"] is None
    assert ov["agrees"] is None
    assert ov["unmeasured_modules"] == 1
    assert any("no scale overhead is measured" in w for w in rep["warnings"])
    lines = _plain(rep).splitlines()
    assert not any(ln.strip().startswith("scale overhead") for ln in lines)


# ------------------------------------------------------ index total_size --


def _set_total_size(root, value):
    path = root / "model.safetensors.index.json"
    index = json.loads(path.read_text())
    index["metadata"]["total_size"] = value
    path.write_text(json.dumps(index))


def test_total_size_counting_file_bytes_is_printed_as_file_bytes(tmp_path):
    root = make_checkpoint(tmp_path / "files")
    file_bytes = sum(p.stat().st_size for p in root.glob("model-*.safetensors"))
    _set_total_size(root, file_bytes)
    rep = report(root)
    byt = rep["bytes"]
    assert byt["out_file_bytes"] == file_bytes
    assert byt["index_matches"] == "file_bytes"
    assert byt["index_agrees"] is True
    assert byt["out_total"] != file_bytes
    line = [ln for ln in _plain(rep).splitlines() if "index total_size" in ln][0]
    assert (
        f"declared {file_bytes} = shard file bytes (tensor bytes "
        f"{byt['out_total']}) -- agrees" in line
    )
    assert " vs measured " not in line


def test_total_size_counting_tensor_bytes_keeps_the_tensor_line(tmp_path):
    rep = report(make_checkpoint(tmp_path / "tensors"))
    byt = rep["bytes"]
    assert byt["index_matches"] == "tensor_bytes"
    assert (
        f"declared {byt['out_total']} vs measured {byt['out_total']} tensor bytes "
        "-- agrees" in _plain(rep)
    )


def test_total_size_matching_neither_convention_differs(tmp_path):
    root = make_checkpoint(tmp_path / "neither", total_size=12345)
    rep = report(root)
    assert rep["bytes"]["index_matches"] is None
    assert rep["bytes"]["index_agrees"] is False
    assert "tensor bytes -- differs" in _plain(rep)


# ---------------------------------------------------------------- schemes --


def test_a_scheme_without_weights_has_no_symmetry():
    from llmcompressor_cli.schemes import collect

    by_name = {s["name"]: s for s in collect()["schemes"]}
    assert by_name["UNQUANTIZED"]["symmetric"] is None
    assert by_name["W4A16"]["symmetric"] is True
    assert by_name["W4A16_ASYM"]["symmetric"] is False


# ----------------------------------------------------------------- output --


def _every_accounting_render_path(tmp_path):
    """Reports exercising every render path these tests cover."""
    reps = []
    tensors = quantized_module("model.layers.0.mlp.gate")
    tensors.update(dense_module("lm_head"))
    config = build_config(ignore=[r"re:.*mlp\.gate$", r"re:.*lm_head$"])
    reps.append(report(_checkpoint(tmp_path / "a", tensors, config)))

    tensors = quantized_module("model.layers.0.mlp.down_proj")
    tensors.update(dense_module("model.embed_tokens"))
    reps.append(
        report(_checkpoint(tmp_path / "b", tensors, _tied_config(_default_ignore())))
    )

    out = _kv_cache_only(tmp_path / "c")
    src = _checkpoint(
        tmp_path / "c-src", dense_module("model.layers.0.mlp.down_proj"), {}
    )
    reps.append(report(out, src_dir=src))

    config = _mixed([r"re:.*down_proj$"], [r"re:.*mlp.*"])
    reps.append(report(_checkpoint(tmp_path / "d", _mixed_tensors(), config)))

    root = make_checkpoint(tmp_path / "e", ignore=["lm_head", "lm_head"])
    _set_total_size(root, sum(p.stat().st_size for p in root.glob("*.safetensors")))
    reps.append(report(root))
    return reps


def test_accounting_lines_are_byte_identical_with_colour_stripped(tmp_path):
    for rep in _every_accounting_render_path(tmp_path):
        coloured = render(rep, color=True)
        assert "\x1b[" in coloured
        assert strip_ansi(coloured) == render(rep, color=False)


def test_the_accounting_keys_reach_json_through_the_cli(tmp_path):
    root = make_checkpoint(
        tmp_path / "cli",
        ignore=[r"re:.*lm_head$", r"re:.*embed_tokens$", r"re:.*q_proj$"],
    )
    env = dict(os.environ)
    env.pop("FORCE_COLOR", None)
    env.update(
        {
            "NO_COLOR": "1",
            "PYTHONIOENCODING": "utf-8",
            "PYTHONPATH": os.pathsep.join(
                [str(_SRC)] + [p for p in [env.get("PYTHONPATH")] if p]
            ),
        }
    )
    proc = subprocess.run(
        [sys.executable, "-m", "llmcompressor_cli", "report", str(root), "--json"],
        capture_output=True,
        text=True,
        env=env,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["schema_version"] == 1
    ignore = payload["ignore"]
    assert ignore["quantized_anyway"] == {r"re:.*q_proj$": LAYERS}
    assert ignore["repeated"] == []
    assert ignore["unmatched_reason"] == {}
    assert payload["bytes"]["index_matches"] == "tensor_bytes"
    assert payload["bytes"]["out_file_bytes"] > payload["bytes"]["out_total"]
    assert payload["scale_overhead"]["unmeasured_modules"] == 0
