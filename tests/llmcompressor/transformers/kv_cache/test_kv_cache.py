import os
from pathlib import Path

import pytest
from compressed_tensors.quantization import is_cached_attention_module
from transformers import AutoConfig, AutoModelForCausalLM

from llmcompressor import oneshot
from llmcompressor.core import reset_session
from tests.testing_utils import requires_gpu, requires_version

NUM_CALIBRATION_SAMPLES = 16
MAX_SEQUENCE_LENGTH = 512

MODEL_IDS = [
    "nm-testing/tinysmokeqwen3",
    "nm-testing/tinysmokellama-3.2",
]


@pytest.fixture(scope="module")
def oneshot_fixture():
    def _oneshot_fixture(tmp_path: Path):
        num_bits = 8
        _type = "float"
        strategy = "tensor"
        dynamic = False
        symmetric = True
        recipe = f"""
        quant_stage:
            quant_modifiers:
                QuantizationModifier:
                    kv_cache_scheme:
                        num_bits: {num_bits}
                        type: {_type}
                        strategy: {strategy}
                        dynamic: {dynamic}
                        symmetric: {symmetric}
        """
        used_args = dict(
            num_bits=num_bits,
            _type=_type,
            strategy=strategy,
            dynamic=dynamic,
            symmetric=symmetric,
        )
        oneshot_args = dict(
            recipe=recipe,
            dataset="open_platypus",
            splits=f"train[:{NUM_CALIBRATION_SAMPLES}]",
            num_calibration_samples=NUM_CALIBRATION_SAMPLES,
            max_seq_length=MAX_SEQUENCE_LENGTH,
        )
        for model_id in MODEL_IDS:
            oneshot_args["output_dir"] = os.path.join(tmp_path, model_id)
            used_args["output_dir"] = oneshot_args["output_dir"]
            yield oneshot(model=model_id, **oneshot_args), used_args

    return _oneshot_fixture


@pytest.fixture(scope="module")
def kv_cache_fixture():
    def _kv_cache_fixture(recipe: str, tmp_path: Path):
        num_bits = 8
        _type = "float"
        strategy = "tensor"
        dynamic = False
        symmetric = True

        recipe = recipe.format(
            num_bits=num_bits,
            _type=_type,
            strategy=strategy,
            dynamic=dynamic,
            symmetric=symmetric,
        )

        model_id = "nm-testing/tinysmokeqwen3"

        output_dir = os.path.join(tmp_path, model_id[-1].replace("-", "_"))

        oneshot(
            model=model_id,
            dataset="perfectblend",
            splits="train[:512]",
            recipe=recipe,
            max_seq_length=MAX_SEQUENCE_LENGTH,
            num_calibration_samples=NUM_CALIBRATION_SAMPLES,
            output_dir=output_dir,
        )
        reset_session()

        yield (
            output_dir,
            {
                "num_bits": num_bits,
                "_type": _type,
                "strategy": strategy,
                "dynamic": dynamic,
                "symmetric": symmetric,
                "output_dir": output_dir,
            },
        )

    return _kv_cache_fixture


@requires_version("transformers", ">=5.22")
def test_kv_cache_config_format(oneshot_fixture, tmp_path):
    _, used_args = next(oneshot_fixture(tmp_path))
    output_dir = used_args["output_dir"]
    config = AutoConfig.from_pretrained(str(output_dir))
    quant_config = config.quantization_config
    assert quant_config is not None
    assert quant_config["kv_cache_scheme"] is not None

    kv_cache_scheme = quant_config["kv_cache_scheme"]
    assert kv_cache_scheme["num_bits"] == used_args["num_bits"]
    assert kv_cache_scheme["type"] == used_args["_type"]
    assert kv_cache_scheme["strategy"] == used_args["strategy"]
    assert kv_cache_scheme["dynamic"] == used_args["dynamic"]
    assert kv_cache_scheme["symmetric"] == used_args["symmetric"]


@requires_version("transformers", ">=5.22")
def test_kv_cache_model_state_dict_attr(oneshot_fixture, tmp_path):
    model, used_args = next(oneshot_fixture(tmp_path))
    output_dir = str(used_args["output_dir"])
    # hub kernels are unsupported on the meta device
    model = AutoModelForCausalLM.from_pretrained(
        output_dir, device_map="meta", use_kernels=False
    )

    counts = 0
    for name, submodule in model.named_modules():
        if is_cached_attention_module(submodule):
            counts += 1
            assert hasattr(submodule, "v_scale")
            assert hasattr(submodule, "k_scale")
    assert counts > 0


@requires_version("transformers", ">=5.22")
def test_kv_cache_gptq_config_format(kv_cache_fixture, tmp_path):
    recipe = """
    quant_stage:
        quant_modifiers:
            QuantizationModifier:
                kv_cache_scheme:
                    num_bits: {num_bits}
                    type: {_type}
                    strategy: {strategy}
                    dynamic: {dynamic}
                    symmetric: {symmetric}
    """

    output_dir, used_args = next(kv_cache_fixture(recipe, tmp_path))

    config = AutoConfig.from_pretrained(output_dir)
    quant_config = config.quantization_config
    assert quant_config is not None
    assert quant_config.get("kv_cache_scheme") is not None

    kv_cache_scheme = quant_config["kv_cache_scheme"]
    assert kv_cache_scheme["num_bits"] == used_args["num_bits"]
    assert kv_cache_scheme["type"] == used_args["_type"]
    assert kv_cache_scheme["strategy"] == used_args["strategy"]
    assert kv_cache_scheme["dynamic"] == used_args["dynamic"]
    assert kv_cache_scheme["symmetric"] == used_args["symmetric"]

    # hub kernels are unsupported on the meta device.
    model = AutoModelForCausalLM.from_pretrained(
        output_dir, device_map="meta", use_kernels=False
    )

    counts = 0
    for name, submodule in model.named_modules():
        if is_cached_attention_module(submodule):
            counts += 1
            assert hasattr(submodule, "v_scale")
            assert hasattr(submodule, "k_scale")

    assert counts > 0


@requires_gpu
@requires_version("transformers", ">=5.22")
def test_kv_cache_gptq_model_state_dict_attr(kv_cache_fixture, tmp_path):
    recipe = """
    quant_stage:
        quant_modifiers:
            GPTQModifier:
                ignore: ["lm_head"]
                config_groups:
                    group_0:
                        weights:
                            num_bits: 4
                            type: "int"
                            symmetric: true
                            strategy: "channel"
                            actorder: False
                        targets: ["Linear"]
                kv_cache_scheme:
                    num_bits: {num_bits}
                    type: {_type}
                    strategy: {strategy}
                    dynamic: {dynamic}
                    symmetric: {symmetric}
    """

    output_dir, _ = next(kv_cache_fixture(recipe, tmp_path))

    # load without dequantizing so that the kv cache scales are kept as module
    # attributes. note: transformers>=5.23 loads a plain dense model (dropping
    # the kv cache scales) when `CompressedTensorsConfig(dequantize=True)` is
    # used, since dequantize now implies a fully dense model
    model = AutoModelForCausalLM.from_pretrained(output_dir)

    counts = 0
    for name, submodule in model.named_modules():
        if is_cached_attention_module(submodule):
            counts += 1
            assert hasattr(submodule, "v_scale")
            assert hasattr(submodule, "k_scale")

    assert counts > 0
