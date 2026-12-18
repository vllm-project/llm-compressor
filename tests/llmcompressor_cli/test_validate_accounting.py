# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""How ``validate`` reads a config and accounts for every module.

Covers the config-parse and format checks (and when they do not apply), the
per-module accounting, the fused-sibling check, and the two pieces of
``_config`` they rest on: the resolver that decides which config group governs
a module, and the normalisation of a group's ``group_size``.

Behaviour that decides an exit status runs the real command as a subprocess;
the resolver and the normaliser are checked in-process against the upstream
code they mirror.
"""

import json
import os
import struct
import subprocess
import sys
from collections import OrderedDict
from pathlib import Path

import pytest

from .conftest import (
    LAYOUTS,
    ROWS,
    build_config,
    dense_module,
    norm_module,
    quantized_module,
    write_safetensors,
)

EXIT_OK = 0
EXIT_INVALID_ARTIFACT = 3


def run(*args):
    env = dict(os.environ)
    env.pop("FORCE_COLOR", None)
    env.update({"NO_COLOR": "1", "PYTHONIOENCODING": "utf-8"})
    return subprocess.run(
        [sys.executable, "-m", "llmcompressor_cli", *args],
        capture_output=True,
        text=True,
        env=env,
    )


def validate_json(root, *extra):
    proc = run("validate", str(root), *extra, "--json")
    return proc.returncode, json.loads(proc.stdout)


def checks_of(payload, fragment):
    return [c for c in payload["checks"] if fragment in c["name"]]


def one_shard(root, tensors, config):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    write_safetensors(root / "model.safetensors", tensors)
    (root / "config.json").write_text(json.dumps(config))
    return root


def weights(layout="mxfp8", **overrides):
    return dict(LAYOUTS[layout].weights, **overrides)


def group(targets, layout="mxfp8", **overrides):
    return {"targets": list(targets), "weights": weights(layout, **overrides)}


ATTN = "model.layers.0.self_attn"
MLP = "model.layers.0.mlp"


# ==================================================================
# compressed-tensors' parser: unknown fields, and when it applies
# ==================================================================


def test_unknown_fields_in_a_config_group_are_a_note_not_a_failure(tmp_path):
    """An object group is also reported against ``config_groups``' other
    union branch, ``list[str]``; that error must not turn a newer release's
    extra field into a refusal."""
    config = build_config(ignore=[])
    g = config["quantization_config"]["config_groups"]["group_0"]
    g["weights"]["a_field_added_next_release"] = 1
    g["a_group_field_added_next_release"] = "x"
    root = one_shard(tmp_path / "newer", quantized_module(f"{MLP}.down_proj"), config)

    code, payload = validate_json(root, "--no-dequantize")
    assert code == EXIT_OK, payload["problems"]
    note = checks_of(payload, "does not know some fields")
    assert note and note[0]["status"] == "note", payload["checks"]
    assert (
        "config_groups.group_0.weights.a_field_added_next_release"
        in (note[0]["detail"])
    )
    assert (
        "config_groups.group_0.a_group_field_added_next_release" in (note[0]["detail"])
    )
    assert "list[str]" not in note[0]["detail"]


def test_a_real_error_beside_an_unknown_field_still_fails(tmp_path):
    config = build_config(ignore=[])
    g = config["quantization_config"]["config_groups"]["group_0"]
    g["weights"]["a_field_added_next_release"] = 1
    g["weights"]["type"] = "not-a-quantization-type"
    root = one_shard(tmp_path / "bad", quantized_module(f"{MLP}.down_proj"), config)

    code, payload = validate_json(root, "--no-dequantize")
    assert code == EXIT_INVALID_ARTIFACT
    parses = checks_of(payload, "compressed-tensors parses")
    assert parses and parses[0]["status"] == "FAIL"
    rejected = [p for p in payload["problems"] if "rejects" in p]
    assert rejected and "config_groups.group_0.weights.type" in rejected[0]
    assert "list[str]" not in rejected[0]


def _reap_config():
    """What ``save_pretrained`` writes after REAP expert pruning alone:
    ``_apply_expert_sparsity`` builds ``QuantizationConfig(config_groups={})``,
    whose format defaults to "fakequant"."""
    return {
        "architectures": ["Qwen3MoeForCausalLM"],
        "model_type": "qwen3_moe",
        "quantization_config": {
            "config_groups": {},
            "format": "fakequant",
            "global_compression_ratio": None,
            "ignore": [],
            "kv_cache_scheme": None,
            "moe_sparsity_config": {"method": "prune", "num_experts": [6, 6]},
            "quant_method": "compressed-tensors",
            "quantization_status": "initialized",
            "sparsity_config": {},
            "transform_config": {},
            "version": "0.20.2",
        },
    }


def _transform_only_config():
    """What a QuIP or SpinQuant run with no quantization writes: no
    config_groups and no format, because ``update_config`` writes the
    quantization_config whenever a transform_config is set."""
    return {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "quantization_config": {
            "quant_method": "compressed-tensors",
            "sparsity_config": {},
            "transform_config": {"config_groups": {"R1": {"type": "hadamard"}}},
            "version": "0.20.2",
        },
    }


def _dense_tensors():
    tensors = dict(dense_module(f"{MLP}.experts.0.down_proj"))
    tensors.update(dense_module(f"{MLP}.experts.0.gate_proj"))
    tensors.update(dense_module(f"{MLP}.experts.0.up_proj"))
    tensors.update(norm_module("model.layers.0.input_layernorm"))
    return tensors


@pytest.mark.parametrize(
    "label,config",
    [("reap", _reap_config()), ("transform-only", _transform_only_config())],
)
def test_a_checkpoint_that_quantizes_nothing_passes_with_skips(label, config, tmp_path):
    root = one_shard(tmp_path / label, _dense_tensors(), config)
    proc = run("validate", str(root))
    assert proc.returncode == EXIT_OK, proc.stdout
    assert "SKIPPED, not run" in proc.stdout

    _, payload = validate_json(root)
    assert payload["summary"]["failed"] == 0
    fmt = checks_of(payload, "is a known compression format")
    assert fmt[0]["status"] == "skip" and "nothing is quantized" in fmt[0]["detail"]
    parses = checks_of(payload, "compressed-tensors parses")
    assert parses[0]["status"] == "skip"
    assert "no config_groups or kv_cache_scheme" in parses[0]["detail"]
    for fragment in ("payload + weight_scale", "selected by a config group"):
        assert checks_of(payload, fragment)[0]["status"] == "skip", fragment


def test_a_kv_cache_scheme_still_needs_a_real_format(tmp_path):
    """With a kv_cache_scheme something is quantized, so the format is
    consulted and an unknown one is still a defect."""
    tensors = dense_module(f"{MLP}.down_proj")
    tensors[f"{ATTN}.k_scale"] = ("F32", (1,), struct.pack("<f", 1.0))
    tensors[f"{ATTN}.v_scale"] = ("F32", (1,), struct.pack("<f", 1.0))
    config = build_config(ignore=[], fmt="fakequant")
    config["quantization_config"]["config_groups"] = {}
    config["quantization_config"]["kv_cache_scheme"] = {
        "num_bits": 8,
        "type": "float",
        "symmetric": True,
        "strategy": "tensor",
        "dynamic": False,
    }
    root = one_shard(tmp_path / "kv", tensors, config)
    proc = run("validate", str(root))
    assert proc.returncode == EXIT_INVALID_ARTIFACT, proc.stdout
    assert "'fakequant' is not a compression format" in proc.stdout


# ==================================================================
# group_size: -1 is compressed-tensors' spelling of channel
# ==================================================================


@pytest.mark.parametrize("strategy", ["channel", None])
def test_group_size_minus_one_is_the_channel_spelling(strategy, tmp_path):
    """What oneshot writes for ``QuantizationArgs(group_size=-1)``:
    compressed-tensors infers channel and keeps -1 in config.json. Without a
    strategy, compressed-tensors infers the same one at load."""
    w = weights("fp8_channel", group_size=-1, strategy=strategy)
    groups = {"g": {"targets": ["Linear"], "weights": w}}
    config = build_config(layout="fp8_channel", ignore=[], config_groups=groups)
    root = one_shard(
        tmp_path / f"channel-{strategy}",
        quantized_module(f"{MLP}.down_proj", layout="fp8_channel"),
        config,
    )
    code, payload = validate_json(root)
    assert code == EXIT_OK, payload["problems"]
    assert checks_of(payload, "expected types")[0]["status"] == "ok"
    geometry = checks_of(payload, "geometry")
    assert geometry[0]["status"] == "ok", geometry
    assert "channel geometry" in geometry[0]["name"]


@pytest.mark.parametrize("value", [-2, True, 1.5, "32"])
def test_a_group_size_that_is_not_an_integer_of_at_least_minus_one_is_malformed(
    value,
):
    from llmcompressor_cli._config import _normalise_args

    problems: list = []
    out = _normalise_args("w", {"group_size": value}, problems)
    assert problems and "group_size" in problems[0], problems
    assert out["group_size"] is None


def test_group_size_normalisation_mirrors_upstream():
    """-1 becomes no group size, with the strategy upstream infers from it; a
    positive size and 0 are left as written for compressed-tensors' own
    validator to judge."""
    from llmcompressor_cli._config import _normalise_args

    problems: list = []
    assert _normalise_args("w", {"group_size": -1}, problems) == {
        "group_size": None,
        "strategy": "channel",
    }
    out = _normalise_args("w", {"group_size": -1, "strategy": "group"}, problems)
    assert out == {"group_size": None, "strategy": "group"}
    assert _normalise_args("w", {"group_size": 0}, problems)["group_size"] == 0
    assert _normalise_args("w", {"group_size": 32}, problems)["group_size"] == 32
    assert problems == []

    from compressed_tensors.quantization import QuantizationArgs

    inferred = QuantizationArgs.model_validate({"group_size": -1})
    assert inferred.strategy == "channel"
    with pytest.raises(Exception):
        QuantizationArgs.model_validate({"group_size": -2})


# ==================================================================
# the resolver follows the scheme compressed-tensors applies
# ==================================================================


def _parsed(groups, ignore=()):
    from llmcompressor_cli._config import parse_quantization_config

    config = build_config(ignore=list(ignore), config_groups=groups)
    return parse_quantization_config(config)


def _resolve(groups, module, modules=None):
    from llmcompressor_cli._config import make_resolver, matcher

    parsed = _parsed(groups)
    match_name, _ = matcher()
    resolve, _, _ = make_resolver(parsed, set(modules or [module]), match_name)
    found, how = resolve(module)
    return (found.gid if found is not None else None), how


DOWN = f"{MLP}.down_proj"

RESOLVER_CASES = [
    # Two regexes select it: sorted by string, "re:.*_proj$" comes first.
    ({"a": group([r"re:.*_proj$"]), "b": group([r"re:.*down_proj$"])}, "a", "name"),
    ({"a": group([r"re:.*down_proj$"]), "b": group([r"re:.*_proj$"])}, "b", "name"),
    # An exact name wins over any regex, whatever the group order.
    ({"a": group([r"re:.*_proj$"]), "b": group([DOWN])}, "b", "name"),
    # A name target wins over a class target.
    ({"a": group(["Linear"]), "b": group([r"re:.*down_proj$"])}, "b", "name"),
    # The same target string in two groups belongs to the later one.
    (
        {"a": group([r"re:.*down_proj$"]), "b": group([r"re:.*down_proj$"])},
        "b",
        "name",
    ),
    ({"a": group(["Linear"]), "b": group(["Linear"])}, "b", "class"),
]


@pytest.mark.parametrize("groups,expected,how", RESOLVER_CASES)
def test_the_resolver_picks_the_group_compressed_tensors_applies(groups, expected, how):
    """Checked against ``match_targets`` itself, with the target map built the
    way ``apply_quantization_config`` builds it and the first match taken, as
    ``_scheme_from_targets`` does."""
    import torch
    from compressed_tensors.utils.match import match_targets

    target_to_gid: OrderedDict = OrderedDict()
    for gid, g in groups.items():
        for target in g["targets"]:
            target_to_gid[target] = gid
    upstream = target_to_gid[
        match_targets(DOWN, torch.nn.Linear(1, 1), target_to_gid)[0]
    ]
    assert upstream == expected

    assert _resolve(groups, DOWN) == (expected, how)


def test_only_class_targets_in_several_groups_are_ambiguous():
    groups = {"a": group(["Linear"]), "b": group(["Embedding"])}
    assert _resolve(groups, DOWN) == (None, "ambiguous")
    assert _resolve({"a": group([r"re:.*q_proj$"])}, DOWN) == (None, "none")


def test_a_dense_weight_two_groups_select_by_name_fails(tmp_path):
    groups = {
        "group_0": group([r"re:.*_proj$"]),
        "group_1": group([r"re:.*down_proj$"]),
    }
    tensors = quantized_module(f"{ATTN}.q_proj")
    tensors.update(dense_module(DOWN))
    root = one_shard(
        tmp_path / "overlap", tensors, build_config(config_groups=groups, ignore=[])
    )
    proc = run("validate", str(root))
    assert proc.returncode == EXIT_INVALID_ARTIFACT, proc.stdout
    assert f"{DOWN}: 2-D weight selected by name" in proc.stdout


def test_a_quantized_module_two_groups_select_is_fully_checked(tmp_path):
    """Resolving overlapping targets the way the loader does gives every
    quantized module a governing group, so none drops out of the
    required-tensor, geometry and numerical checks."""
    groups = {
        "group_0": group([r"re:.*_proj$"]),
        "group_1": group([r"re:.*down_proj$"]),
    }
    tensors = quantized_module(f"{ATTN}.q_proj")
    tensors.update(quantized_module(DOWN))
    root = one_shard(
        tmp_path / "overlap", tensors, build_config(config_groups=groups, ignore=[])
    )
    code, payload = validate_json(root)
    assert code == EXIT_OK, payload["problems"]
    assert checks_of(payload, "tensors their format requires")[0]["name"].startswith(
        "2 of 2"
    )
    assert checks_of(payload, "geometry")[0]["name"].startswith("2 of 2")

    report = run("report", str(root), "--json")
    assert report.returncode == EXIT_OK, report.stderr
    assert json.loads(report.stdout)["scale_overhead"]["agrees"] is True


# ==================================================================
# what counts as a quantized layout, and as a weight
# ==================================================================


@pytest.mark.parametrize("dtype", ["I8", "U8"])
def test_an_integer_payload_that_lost_its_scale_fails(dtype, tmp_path):
    """Under class targets a dense-looking module is only a skip, so an int8
    payload must itself count as evidence of quantization."""
    config = build_config(
        layout="fp8_channel",
        fmt="int-quantized",
        ignore=[],
        config_groups={"g": group(["Linear"], "fp8_channel", type="int")},
    )
    tensors = {
        f"{DOWN}.weight": ("I8", (ROWS, 64), b"\x01" * ROWS * 64),
        f"{DOWN}.weight_scale": ("BF16", (ROWS, 1), b"\x80\x3f" * ROWS),
        f"{MLP}.up_proj.weight": (dtype, (ROWS, 64), b"\x01" * ROWS * 64),
    }
    root = one_shard(tmp_path / dtype, tensors, config)
    proc = run("validate", str(root), "--no-dequantize")
    assert proc.returncode == EXIT_INVALID_ARTIFACT, proc.stdout
    assert f"{MLP}.up_proj: carries quantized tensors ['weight'] but no " in (
        proc.stdout
    )


@pytest.mark.parametrize(
    "dtype,evidence",
    [
        ("I8", True),
        ("U8", True),
        ("I32", True),
        ("F8_E4M3", True),
        ("F4", True),
        ("BF16", False),
        ("F32", False),
        ("BOOL", False),
        ("NOT_A_DTYPE", False),
    ],
)
def test_which_payload_dtypes_are_evidence_of_quantization(dtype, evidence):
    from llmcompressor_cli._checkpoint import ModuleView, TensorRef

    view = ModuleView(DOWN)
    view.tensors["weight"] = TensorRef(f"{DOWN}.weight", "s", dtype, (2, 2), 4)
    assert view.has_quantized_layout is evidence


def test_a_2d_norm_a_name_target_matches_is_not_a_quantizable_weight(tmp_path):
    """Cohere's qk-norm is (heads, head_dim). ``match_quantizable_tensors``
    skips every module whose name ends in "norm", so model_free leaves it
    dense under ``re:.*self_attn.*``."""
    groups = {
        "attn": group([r"re:.*self_attn.*"], "fp8_channel")
        | {"format": "float-quantized"},
        "rest": group(["Linear"], "w4a16_pack") | {"format": "pack-quantized"},
    }
    tensors = quantized_module(f"{ATTN}.q_proj", layout="fp8_channel")
    tensors[f"{ATTN}.q_norm.weight"] = ("BF16", (8, 64), b"\x80\x3f" * 512)
    tensors[f"{ATTN}.k_norm.weight"] = ("BF16", (2, 64), b"\x80\x3f" * 128)
    tensors.update(quantized_module(DOWN, layout="w4a16_pack"))
    config = build_config(fmt="mixed-precision", config_groups=groups, ignore=[])
    root = one_shard(tmp_path / "qknorm", tensors, config)

    code, payload = validate_json(root)
    assert code == EXIT_OK, payload["problems"]
    assert payload["counts"]["unquantized_quantizable"] == 0
    assert payload["counts"]["class_targeted_dense"] == 0
    accounting = checks_of(payload, "every 2-D weight")
    assert accounting and accounting[0]["status"] == "ok", accounting


def test_the_norm_exclusion_matches_upstream():
    import torch
    from compressed_tensors.utils.match import match_quantizable_tensors

    from llmcompressor_cli._checkpoint import ModuleView, TensorRef

    names = [
        f"{ATTN}.q_norm",
        "model.layers.0.input_layernorm",
        "model.norm",
        f"{ATTN}.q_proj",
        "model.layers.0.self_attn.normalizer",
    ]
    tensors = {f"{n}.weight": torch.zeros(2, 2) for n in names}
    kept = {m for m, _ in match_quantizable_tensors(tensors, ignore=[])}
    for name in names:
        view = ModuleView(name)
        view.tensors["weight"] = TensorRef(f"{name}.weight", "s", "BF16", (2, 2), 8)
        assert view.is_weight_bearing == (name in kept), name


# ==================================================================
# layouts this tool does not read are a skip, never "no weight_scale"
# ==================================================================


def test_a_legacy_sparse_bitmask_module_is_not_a_lost_scale(tmp_path):
    tensors = {
        f"{DOWN}.compressed": ("F8_E4M3", (8, 32), b"\x38" * 256),
        f"{DOWN}.bitmask": ("U8", (8, 8), b"\x55" * 64),
        f"{DOWN}.shape": ("I64", (2,), struct.pack("<qq", 8, 64)),
        f"{DOWN}.weight_scale": ("BF16", (8, 1), b"\x80\x3f" * 8),
    }
    config = build_config(layout="fp8_channel", ignore=[])
    config["quantization_config"]["sparsity_config"] = {
        "format": "sparse-24-bitmask",
        "sparsity_structure": "2:4",
        "targets": ["Linear"],
    }
    root = one_shard(tmp_path / "sparse24", tensors, config)

    proc = run("validate", str(root))
    assert proc.returncode == EXIT_OK, proc.stdout
    assert "but no weight_scale" not in proc.stdout
    _, payload = validate_json(root)
    unread = checks_of(payload, "uses a layout this tool reads")
    assert unread and unread[0]["status"] == "skip"
    assert (
        "sparsity_config.format declares the legacy 'sparse-24-bitmask'"
        in (unread[0]["detail"])
    )
    assert checks_of(payload, "payload + weight_scale")[0]["status"] == "skip"


def test_a_marlin_24_module_is_not_a_lost_scale(tmp_path):
    tensors = {
        f"{DOWN}.weight_packed": ("I32", (4, 64), b"\x00" * 1024),
        f"{DOWN}.scale_packed": ("BF16", (2, 8), b"\x80\x3f" * 16),
        f"{DOWN}.meta": ("I16", (8, 4), b"\x00" * 64),
    }
    config = build_config(layout="w4a16_pack", fmt="marlin-24", ignore=[])
    root = one_shard(tmp_path / "marlin", tensors, config)
    code, payload = validate_json(root)
    assert code == EXIT_OK, payload["problems"]
    unread = checks_of(payload, "uses a layout this tool reads")
    assert unread and "format declares the legacy 'marlin-24'" in unread[0]["detail"]


def test_a_scale_beside_an_unknown_payload_is_a_skip_beside_real_modules(tmp_path):
    """Without a legacy format declared, the other modules are still checked
    and the lost-scale check still compares them."""
    tensors = quantized_module(f"{ATTN}.q_proj")
    tensors[f"{DOWN}.weight_codes"] = ("U8", (8, 64), b"\x00" * 512)
    tensors[f"{DOWN}.weight_scale"] = ("U8", (8, 2), bytes([127]) * 16)
    root = one_shard(tmp_path / "unknown", tensors, build_config(ignore=[]))
    code, payload = validate_json(root)
    assert code == EXIT_OK, payload["problems"]
    assert checks_of(payload, "payload + weight_scale")[0]["status"] == "ok"
    assert checks_of(payload, "without a weight_scale")[0]["status"] == "ok"
    unread = checks_of(payload, "uses a layout this tool reads")
    assert unread and unread[0]["status"] == "skip"
    assert DOWN in unread[0]["detail"]


@pytest.mark.parametrize(
    "extra",
    [{}, {"bias": ("BF16", (8,), b"\x80\x3f" * 8)}],
    ids=["scale-only", "with-bias"],
)
def test_a_weight_scale_beside_no_weight_at_all_fails(extra, tmp_path):
    """Only a quantization parameter and the module's bias are left: nothing
    could hold the weight, in any layout."""
    tensors = quantized_module(f"{ATTN}.q_proj")
    tensors[f"{DOWN}.weight_scale"] = ("U8", (8, 2), bytes([127]) * 16)
    tensors.update({f"{DOWN}.{leaf}": v for leaf, v in extra.items()})
    root = one_shard(tmp_path / "noweight", tensors, build_config(ignore=[]))
    proc = run("validate", str(root))
    assert proc.returncode == EXIT_INVALID_ARTIFACT, proc.stdout
    assert f"{DOWN}: carries " in proc.stdout
    assert "but no weight tensor" in proc.stdout
    assert "but no weight_scale" not in proc.stdout


def test_a_module_that_really_lost_its_scale_still_fails(tmp_path):
    tensors = quantized_module(f"{ATTN}.q_proj")
    tensors[f"{DOWN}.weight"] = ("F8_E4M3", (8, 64), b"\x38" * 512)
    root = one_shard(tmp_path / "lost", tensors, build_config(ignore=[]))
    proc = run("validate", str(root))
    assert proc.returncode == EXIT_INVALID_ARTIFACT, proc.stdout
    assert f"{DOWN}: carries quantized tensors ['weight'] but no weight_scale" in (
        proc.stdout
    )


# ==================================================================
# fused siblings: compare schemes, not group ids, and never nothing
# ==================================================================


def _qkv(**layouts):
    tensors = {}
    for leaf in ("q_proj", "k_proj", "v_proj"):
        spec = layouts.get(leaf, "mxfp8")
        if spec == "dense":
            tensors.update(dense_module(f"{ATTN}.{leaf}"))
        else:
            tensors.update(quantized_module(f"{ATTN}.{leaf}", layout=spec))
    return tensors


@pytest.mark.parametrize(
    "b_weights",
    [
        weights(),
        # Spelled out in one group, left to the default in the other.
        {k: v for k, v in weights().items() if v is not None} | {"observer": "minmax"},
    ],
    ids=["identical", "same-after-defaults"],
)
def test_one_scheme_declared_by_two_groups_is_not_a_split(b_weights, tmp_path):
    groups = {
        "a": group([r"re:.*q_proj$"]),
        "b": {"targets": [r"re:.*k_proj$", r"re:.*v_proj$"], "weights": b_weights},
    }
    root = one_shard(
        tmp_path / "two-groups", _qkv(), build_config(config_groups=groups, ignore=[])
    )
    code, payload = validate_json(root)
    assert code == EXIT_OK, payload["problems"]
    fused = checks_of(payload, "fused sibling set(s)")
    assert fused and fused[0]["status"] == "ok", payload["checks"]
    assert fused[0]["name"].startswith("1 fused sibling set(s) (qkv_proj)")


def test_different_schemes_across_siblings_fail(tmp_path):
    """Each module matches its own group's geometry, so the only defect is the
    split: vLLM would build the packed qkv_proj from q_proj's scheme."""
    groups = {
        "a": group([r"re:.*q_proj$"], "fp8_channel"),
        "b": group([r"re:.*k_proj$", r"re:.*v_proj$"], "fp8_block"),
    }
    tensors = _qkv(q_proj="fp8_channel", k_proj="fp8_block", v_proj="fp8_block")
    config = build_config(
        layout="fp8_channel", fmt="float-quantized", config_groups=groups, ignore=[]
    )
    root = one_shard(tmp_path / "split", tensors, config)
    code, payload = validate_json(root)
    assert code == EXIT_INVALID_ARTIFACT
    failed = [c["name"] for c in payload["checks"] if c["status"] == "FAIL"]
    assert failed == ["fused siblings share one quantization scheme"], failed
    assert any("whose schemes differ" in p for p in payload["problems"])


def _mla_split(root, architecture):
    """q_a_proj quantized and kv_a_proj_with_mqa left dense by the ignore
    list, under a config naming ``architecture``."""
    tensors = quantized_module(f"{ATTN}.q_a_proj")
    tensors.update(dense_module(f"{ATTN}.kv_a_proj_with_mqa"))
    config = build_config(ignore=[r"re:.*kv_a_proj_with_mqa$"])
    config["architectures"] = [architecture]
    config["q_lora_rank"] = 32
    return one_shard(root, tensors, config)


def test_mla_fused_qkv_a_proj_siblings_must_agree(tmp_path):
    """vLLM fuses q_a_proj and kv_a_proj_with_mqa whenever q_lora_rank is set,
    and refuses an ignore list that splits them."""
    root = _mla_split(tmp_path / "mla", "DeepseekV3ForCausalLM")
    proc = run("validate", str(root))
    assert proc.returncode == EXIT_INVALID_ARTIFACT, proc.stdout
    assert f"{ATTN}.fused_qkv_a_proj: kv_a_proj_with_mqa dense, q_a_proj quantized" in (
        proc.stdout
    )


def test_an_architecture_that_keeps_the_mla_projections_apart_is_not_split(
    tmp_path,
):
    """MiniCPM3 has q_a_proj and kv_a_proj_with_mqa under one parent too, but
    vLLM builds them as two separate layers, so a split is no defect there."""
    root = _mla_split(tmp_path / "minicpm3", "MiniCPM3ForCausalLM")
    code, payload = validate_json(root)
    assert code == EXIT_OK, payload["problems"]
    fused = checks_of(payload, "fused sibling")
    assert fused and fused[0]["status"] == "skip", fused
    assert "fused_qkv_a_proj" not in fused[0]["detail"]


def test_mla_without_q_lora_rank_has_no_fused_qkv_a_proj(tmp_path):
    """Without q_lora_rank MLA has a q_proj, which vLLM does not fuse with
    kv_a_proj_with_mqa."""
    tensors = quantized_module(f"{ATTN}.q_proj")
    tensors.update(dense_module(f"{ATTN}.kv_a_proj_with_mqa"))
    root = one_shard(
        tmp_path / "mla-plain",
        tensors,
        build_config(ignore=[r"re:.*kv_a_proj_with_mqa$"]),
    )
    code, payload = validate_json(root)
    assert code == EXIT_OK, payload["problems"]


def test_a_fused_check_that_compared_nothing_is_a_skip(tmp_path):
    root = one_shard(tmp_path / "lone", quantized_module(DOWN), build_config(ignore=[]))
    _, payload = validate_json(root)
    fused = checks_of(payload, "fused sibling")
    assert fused and fused[0]["status"] == "skip", fused
    assert "no fused sibling set is present" in fused[0]["detail"]


def test_the_fused_check_counts_what_it_compared(tmp_path):
    tensors = _qkv()
    for leaf in ("gate_proj", "up_proj"):
        tensors.update(quantized_module(f"{MLP}.{leaf}"))
    root = one_shard(tmp_path / "both", tensors, build_config(ignore=[]))
    code, payload = validate_json(root)
    assert code == EXIT_OK, payload["problems"]
    fused = checks_of(payload, "fused sibling")
    assert fused[0]["status"] == "ok"
    assert fused[0]["name"] == (
        "2 fused sibling set(s) (gate_up_proj, qkv_proj) share one quantization scheme"
    )


def test_siblings_no_single_group_governs_are_not_compared(tmp_path):
    """Class targets in two groups: which one governs q/k/v cannot be read
    from the checkpoint, so the check must not claim they agree."""
    groups = {
        "a": group(["Linear"]),
        "b": group(["SomeOtherLinear"], "mxfp4") | {"format": "mxfp4-pack-quantized"},
    }
    root = one_shard(
        tmp_path / "classes",
        _qkv(),
        build_config(fmt="mixed-precision", config_groups=groups, ignore=[]),
    )
    _, payload = validate_json(root, "--no-dequantize")
    fused = checks_of(payload, "fused sibling")
    assert fused and fused[0]["status"] == "skip", fused
    assert "no single config group governs" in fused[0]["detail"]
