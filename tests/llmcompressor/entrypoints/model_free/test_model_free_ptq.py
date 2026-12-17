import json
import os
import random
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from compressed_tensors.quantization import (
    QuantizationArgs,
    QuantizationScheme,
)
from compressed_tensors.utils.match import match_name
from safetensors import safe_open
from safetensors.torch import load_file

import llmcompressor.entrypoints.model_free as _MODEL_FREE_MODULE
from llmcompressor import model_free_ptq, oneshot
from llmcompressor.modifiers.quantization import QuantizationModifier
from tests.testing_utils import match_target_names, requires_gpu


@pytest.mark.parametrize("max_workers", (1, 4, "auto"))
def test_model_free_ptq_forwards_max_workers(max_workers, tmp_path):
    with (
        patch.object(_MODEL_FREE_MODULE, "get_checkpoint_files", return_value={}),
        patch.object(_MODEL_FREE_MODULE, "validate_safetensors_index"),
        patch.object(_MODEL_FREE_MODULE, "get_weight_map", return_value={}),
        patch.object(_MODEL_FREE_MODULE, "convert_checkpoint") as convert_checkpoint,
    ):
        model_free_ptq(
            "source",
            tmp_path,
            scheme="FP8_dynamic",
            max_workers=max_workers,
            device="cpu",
        )

    convert_checkpoint.assert_called_once()
    assert convert_checkpoint.call_args.kwargs["max_workers"] == max_workers


@pytest.mark.parametrize(
    "observer",
    ["minmax", "static_minmax", "memoryless_minmax", "mse", "memoryless_mse"],
)
def test_model_free_ptq_weight_observers(observer, tmp_path):
    from transformers import LlamaConfig, LlamaForCausalLM

    config = LlamaConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    LlamaForCausalLM(config).save_pretrained(tmp_path / "source")

    scheme = _get_tiny_w4a16_quant()
    scheme.weights.observer = observer
    model_free_ptq(
        tmp_path / "source",
        tmp_path / "output",
        scheme=scheme,
        max_workers=1,
        device="cpu",
    )

    tensors = load_file(tmp_path / "output" / "model.safetensors")
    assert "model.layers.0.self_attn.q_proj.weight_scale" in tensors


def _get_tiny_w4a16_quant():
    return QuantizationScheme(
        targets=["re:.*self_attn.(q|k|o|v)_proj"],
        weights=QuantizationArgs(
            num_bits=4,
            type="int",
            strategy="group",
            group_size=16,
            symmetric=True,
            dynamic=False,
        ),
    )


def _get_tiny_block_quant():
    return QuantizationScheme(
        targets=["re:.*mlp.(down|gate|up)_proj"],
        weights=QuantizationArgs(
            num_bits=8,
            type="float",
            strategy="block",
            symmetric=True,
            dynamic=False,
            block_structure=[16, 16],
        ),
    )


@requires_gpu
@pytest.mark.parametrize(
    "model,scheme",
    [
        ("Qwen/Qwen3-0.6B", _get_tiny_w4a16_quant()),
        ("Qwen/Qwen3-0.6B", "FP8_dynamic"),
        ("Qwen/Qwen3-0.6B", _get_tiny_block_quant()),
        ("Qwen/Qwen3-0.6B", "NVFP4A16"),
        # Also check an MoE model with 3D tensors
        ("inference-optimization/Qwen3-1.6B-A0.9B", _get_tiny_w4a16_quant()),
    ],
)
def test_model_free_ptq_matches_oneshot(model, scheme, tmp_path):
    ignore = ["model.embed_tokens", "lm_head"]
    device = "cuda:0"

    ptq_outdir = tmp_path / "ptq_out"
    oneshot_outdir = tmp_path / "oneshot_out"

    model_free_ptq(
        model,
        ptq_outdir,
        scheme=scheme,
        max_workers=2,
        device=device,
        ignore=ignore,
    )

    if isinstance(scheme, str):
        recipe = QuantizationModifier(targets="Linear", scheme=scheme, ignore=ignore)
    else:
        config_groups = {"config_group_0": scheme}
        recipe = QuantizationModifier(config_groups=config_groups, ignore=ignore)

    oneshot(
        model=model,
        precision="auto",
        recipe=recipe,
        output_dir=oneshot_outdir,
    )

    _assert_safetensors_index_equal(
        ptq_outdir,
        oneshot_outdir,
    )

    _assert_qconfig_equal(ptq_outdir / "config.json", oneshot_outdir / "config.json")


@requires_gpu
@pytest.mark.parametrize(
    "schemes",
    [(_get_tiny_w4a16_quant(), _get_tiny_block_quant())],
)
def test_stacked_model_free_ptq_matches_oneshot(schemes, tmp_path):
    """
    Test that model_free_ptq can be stacked, also tests that
    model_free_ptq can be run on a pre-existing CT checkpoint
    """

    model = "Qwen/Qwen3-0.6B"
    ignore = ["model.embed_tokens", "lm_head"]
    device = "cuda:0"

    ptq_outdirs = [tmp_path / f"ptq_out_{idx}" for idx in range(len(schemes))]
    oneshot_outdir = tmp_path / "oneshot_out"

    for idx, scheme in enumerate(schemes):
        model_free_ptq(
            model if idx == 0 else ptq_outdirs[idx - 1],
            ptq_outdirs[idx],
            scheme=scheme,
            max_workers=2,
            device=device,
            ignore=ignore,
        )

    config_groups = {
        f"config_group_{idx}": scheme for idx, scheme in enumerate(schemes)
    }
    recipe = QuantizationModifier(config_groups=config_groups, ignore=ignore)

    oneshot(
        model=model,
        recipe=recipe,
        output_dir=oneshot_outdir,
    )

    ptq_outdir = ptq_outdirs[-1]
    ptq_st_files = _get_safetensors_files(ptq_outdir)
    oneshot_st_files = _get_safetensors_files(oneshot_outdir)
    assert set(ptq_st_files) == set(oneshot_st_files)

    _assert_safetensors_index_equal(
        ptq_outdir,
        oneshot_outdir,
    )

    _assert_qconfig_equal(ptq_outdir / "config.json", oneshot_outdir / "config.json")


def _get_safetensors_files(dir_path: str) -> list[str]:
    return [
        file_name
        for file_name in os.listdir(dir_path)
        if file_name.endswith("safetensors")
    ]


def _assert_safetensors_index_equal(a_dir: Path, b_dir: Path):
    """
    model_free_ptq and oneshot don't have the same safetensors writing logic,
    such that
    - model_free_ptq could save in 10 model-x-of-00010.safetensors files
    - meanwhile oneshot could save in 15 model-x-of-00015.safetensors files

    Rather than asserting that all safetensors files are the exact same, assert that all
    tensor names are equivalent and verify that a subset of tensor values are the same,
    even if they might live in differently named safetensors files.

    If a single model.safetensors file is found for both, just that will be used
    """

    if os.path.exists(a_dir / "model.safetensors") and os.path.exists(
        b_dir / "model.safetensors"
    ):
        _assert_safetensors_equal(
            a_dir / "model.safetensors", b_dir / "model.safetensors"
        )
        return

    with open(str(a_dir / "model.safetensors.index.json"), "r") as f:
        a_sti_data = json.load(f)
    with open(str(b_dir / "model.safetensors.index.json"), "r") as f:
        b_sti_data = json.load(f)

    # assert all keys are equal (values might be different because they point to
    # different safetensors files)
    weight_map_keys = list(a_sti_data["weight_map"].keys())
    assert set(a_sti_data.keys()) == set(b_sti_data.keys()), "Incompatible keys"
    assert set(weight_map_keys) == set(
        b_sti_data["weight_map"].keys()
    ), "Incompatible weight map keys"

    # assert a subset of randomly selected safetensors are equivalent
    for key in random.sample(weight_map_keys, len(weight_map_keys) // 10):
        a_st_file = a_sti_data["weight_map"][key]
        b_st_file = b_sti_data["weight_map"][key]

        a_tensor = load_file(a_dir / a_st_file)[key]
        b_tensor = load_file(b_dir / b_st_file)[key]

        assert (
            torch.equal(a_tensor, b_tensor) and a_tensor.dtype == b_tensor.dtype
        ), f"key {key} has non-matching tensors {a_tensor} {b_tensor}"


def _assert_safetensors_equal(a_path: str, b_path: str) -> bool:
    a = load_file(a_path)
    b = load_file(b_path)

    # sometimes models have lm_heads, despite using tied embeddings
    # this can cause oneshot to skip writing the lm_head
    if "lm_head.weight" in a and "lm_head.weight" not in b:
        del a["lm_head.weight"]

    assert a.keys() == b.keys(), (
        sorted(a.keys() - b.keys()),
        sorted(b.keys() - a.keys()),
    )

    for key in a.keys():
        value_equal = torch.equal(a[key].to(torch.bfloat16), b[key].to(torch.bfloat16))
        dtype_equal = a[key].dtype == b[key].dtype

        assert value_equal and dtype_equal, (key, value_equal, dtype_equal)


def _module_names_from_checkpoint(dir_path: Path) -> set[str]:
    """
    Module names of a saved checkpoint, derived from its tensor names by
    stripping the parameter each tensor belongs to (``weight``,
    ``weight_scale``, ``weight_packed``, ...)
    """
    index_path = dir_path / "model.safetensors.index.json"
    if index_path.exists():
        with open(index_path, "r") as f:
            tensor_names = json.load(f)["weight_map"].keys()
    else:
        with safe_open(dir_path / "model.safetensors", framework="pt") as f:
            tensor_names = list(f.keys())

    return {name.rsplit(".", 1)[0] for name in tensor_names}


def _assert_qconfig_equal(a_path: str, b_path: str):
    with open(a_path, "r") as f:
        config_a: dict = json.load(f)

    with open(b_path, "r") as f:
        config_b: dict = json.load(f)

    a_qconfig = config_a.pop("quantization_config")
    b_qconfig = config_b.pop("quantization_config")
    a_config_groups = a_qconfig.pop("config_groups")
    b_config_groups = b_qconfig.pop("config_groups")
    a_ignore = a_qconfig.pop("ignore")
    b_ignore = b_qconfig.pop("ignore")

    # QuantizationModifier updates ignore lists with any non-targeted layers
    # model_free_ptq does not. Rather than asserting sets are equal,
    # confirm none conflict with targets
    all_ignores = set(a_ignore).union(set(b_ignore))

    assert len(a_config_groups) == len(b_config_groups)
    a_schemes = list(a_config_groups.values())
    b_schemes = list(b_config_groups.values())

    # both checkpoints describe the same modules (their safetensors indices
    # were already compared), so both target lists can be resolved against
    # the same module names
    module_names = _module_names_from_checkpoint(Path(a_path).parent)

    for a_scheme, b_scheme in zip(a_schemes, b_schemes):
        # TODO: remove this pop after
        # https://github.com/vllm-project/compressed-tensors/pull/489 lands and
        # src/llmcompressor/entrypoints/model_free/validate.py stops
        # writing observer fields
        a_scheme["weights"].pop("observer", None)
        b_scheme["weights"].pop("observer", None)

        a_targets = a_scheme.pop("targets")
        b_targets = b_scheme.pop("targets")

        assert a_scheme == b_scheme

        if a_targets != b_targets:
            # oneshot saves through compressed-tensors, which folds the
            # targeted module names into exact regexes, while model_free_ptq
            # keeps the targets as written. Either way, both lists must
            # cover the same modules
            assert match_target_names(a_targets, module_names) == match_target_names(
                b_targets, module_names
            )

        for ignore in all_ignores:
            for target in a_targets + b_targets:
                assert not match_name(ignore, target)
