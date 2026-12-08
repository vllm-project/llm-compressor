import pytest
import torch
from compressed_tensors.compressors.base import compress_module, decompress_module
from compressed_tensors.quantization import (
    QuantizationArgs,
    QuantizationStrategy,
    QuantizationType,
    codebook_dequantize,
    codebook_quantize,
    enable_quantization,
    initialize_module_for_quantization,
    preset_name_to_scheme,
)

from llmcompressor.core import State
from llmcompressor.modifiers.gptq.lutb import GPTQLutBModifier
from llmcompressor.modifiers.gptq.lutb_delayed import (
    quantize_weight_lut_b_delayed,
)
from llmcompressor.modifiers.quantization import QuantizationModifier
from llmcompressor.modifiers.quantization.calibration import (
    initialize_observer,
    observe,
    update_qparams,
)


def _lutb_args(sub_block_structure=None):
    return QuantizationArgs(
        num_bits=3,
        type=QuantizationType.CODEBOOK,
        strategy=QuantizationStrategy.BLOCK,
        block_structure=[8, 64],
        sub_block_structure=sub_block_structure,
        scale_dtype=torch.uint8,
    )


@pytest.mark.parametrize(
    "preset_name, expected_sub_block",
    [
        ("LUTB", None),
        ("LUTB_BLOCK32", [1, 32]),
    ],
)
def test_rtn_modifier_resolves_lutb_presets(preset_name, expected_sub_block):
    model = torch.nn.Sequential(torch.nn.Linear(64, 8, bias=False))
    modifier = QuantizationModifier(targets="Linear", scheme=preset_name)
    modifier.on_initialize(State(model=model))

    scheme = model[0].quantization_scheme
    assert scheme.weights.sub_block_structure == expected_sub_block
    initialize_observer(model[0], "weight")
    observe(model[0], "weight")
    update_qparams(model[0], "weight")
    enable_quantization(model[0])
    output = model(torch.randn(2, 64))
    assert output.shape == (2, 8)
    assert torch.isfinite(output).all()


@pytest.mark.parametrize(
    "sub_block_structure, expected_scale_shape",
    [(None, (2, 1)), ([1, 32], (2, 1, 16))],
)
def test_gptq_lutb_uses_hessian_diagonal_as_importance(
    sub_block_structure, expected_scale_shape, monkeypatch
):
    torch.manual_seed(0)
    module = torch.nn.Linear(64, 16, bias=False, dtype=torch.bfloat16)
    importance = torch.linspace(0.1, 4.0, 64)
    hessian = torch.diag(importance)
    args = _lutb_args(sub_block_structure)

    import llmcompressor.observers.codebook_fitting as codebook_fitting

    calculate_codebook_fn = codebook_fitting.fit_lut_b_codebook
    received_importance = []

    def calculate_codebook_spy(*args, **kwargs):
        received_importance.append(kwargs.get("importance"))
        return calculate_codebook_fn(*args, **kwargs)

    monkeypatch.setattr(
        codebook_fitting, "fit_lut_b_codebook", calculate_codebook_spy
    )
    base = GPTQLutBModifier(use_imatrix=False)
    weighted = GPTQLutBModifier(use_imatrix=True)
    _, base_params, base_fallback = base._quantize_weight(module, args, hessian.clone())
    _, weighted_params, weighted_fallback = weighted._quantize_weight(
        module, args, hessian.clone()
    )

    assert not base_fallback
    assert not weighted_fallback
    assert torch.isfinite(weighted_params["weight"]).all()
    assert received_importance[0] is None
    torch.testing.assert_close(received_importance[1], importance)
    assert weighted_params["weight_codebook"].shape == (2, 1, 8)
    assert weighted_params["weight_scale"].shape == expected_scale_shape


@pytest.mark.parametrize(
    "preset_name, expected_scale_shape",
    [
        ("LUTB", (2, 1)),
        ("LUTB_BLOCK32", (2, 1, 16)),
    ],
)
def test_gptq_lutb_codebooks_and_scales_survive_compression(
    preset_name, expected_scale_shape
):
    torch.manual_seed(2)
    module = torch.nn.Linear(64, 16, bias=False, dtype=torch.bfloat16)
    scheme = preset_name_to_scheme(preset_name, ["Linear"])
    initialize_module_for_quantization(module, scheme)
    importance = torch.linspace(0.1, 4.0, 64)
    _, qparams, _ = GPTQLutBModifier(use_imatrix=True)._quantize_weight(
        module, scheme.weights, torch.diag(importance)
    )

    module.weight.data.copy_(qparams["weight"])
    module.weight_codebook.data.copy_(qparams["weight_codebook"])
    module.weight_scale.data.copy_(qparams["weight_scale"])
    compress_module(module)

    torch.testing.assert_close(module.weight_codebook, qparams["weight_codebook"])
    torch.testing.assert_close(module.weight_scale, qparams["weight_scale"])
    packed = module.weight_packed
    expected = codebook_dequantize(
        packed, module.weight_codebook, module.weight_scale, scheme.weights
    )
    torch.testing.assert_close(expected, qparams["weight"])
    decompress_module(module)
    torch.testing.assert_close(module.weight, expected)


@pytest.mark.parametrize(
    "sub_block_structure, expected_scale_shape",
    [(None, (2, 2)), ([1, 32], (2, 2, 16))],
)
def test_delayed_gptq_lutb_accepts_column_importance(
    sub_block_structure, expected_scale_shape
):
    torch.manual_seed(1)
    module = torch.nn.Linear(128, 16, bias=False)
    importance = torch.linspace(0.1, 3.0, 128)
    hessian = torch.diag(importance)

    loss, qparams, fallback = quantize_weight_lut_b_delayed(
        module,
        _lutb_args(sub_block_structure),
        hessian,
        importance=importance,
    )

    assert loss >= 0
    assert not fallback
    assert qparams["weight"].shape == module.weight.shape
    assert torch.isfinite(qparams["weight"]).all()
    assert qparams["weight_codebook"].shape == (2, 2, 8)
    assert qparams["weight_scale"].shape == expected_scale_shape


def test_delayed_gptq_lutb_block32_scale_dequantizes():
    torch.manual_seed(3)
    module = torch.nn.Linear(128, 16, bias=False, dtype=torch.bfloat16)
    args = _lutb_args([1, 32])
    _, qparams, fallback = quantize_weight_lut_b_delayed(module, args, torch.eye(128))
    assert not fallback
    packed = codebook_quantize(
        qparams["weight"],
        qparams["weight_codebook"],
        qparams["weight_scale"],
        args,
    )
    expected = codebook_dequantize(
        packed,
        qparams["weight_codebook"],
        qparams["weight_scale"],
        args,
    )
    torch.testing.assert_close(expected, qparams["weight"])
