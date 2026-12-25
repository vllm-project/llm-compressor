import pytest
import torch
from compressed_tensors.compressors.base import compress_module, decompress_module
from compressed_tensors.quantization import (
    codebook_dequantize,
    initialize_module_for_quantization,
    preset_name_to_scheme,
)

from llmcompressor.modifiers.experimental.lutb.gptq import GPTQLutBModifier
from llmcompressor.modifiers.experimental.lutb.quantize import quantize_weight_lut_b


@pytest.mark.parametrize("preset_name", ["LUTB", "LUTB_BLOCK32"])
def test_gptq_lutb_scale_boundaries(preset_name, monkeypatch):
    from llmcompressor.modifiers.experimental.lutb.observers import codebook_fitting

    # Saturate at the last center so each scale or codebook change is visible.
    module = torch.nn.Linear(128, 8, bias=False)
    module.weight.data.fill_(32)
    args = preset_name_to_scheme(preset_name, ["Linear"]).weights
    centers = torch.arange(8, dtype=torch.float32).repeat(1, 2, 1)
    centers[:, 1] *= 2
    expected = centers[..., -1].repeat_interleave(64, dim=1).repeat(8, 1)
    if preset_name == "LUTB_BLOCK32":
        scales = torch.tensor([127, 128], dtype=torch.uint8).repeat(1, 2, 8)
        expected[:, 32:64] *= 2
        expected[:, 96:] *= 2
    else:
        scales = torch.full((1, 2), 127, dtype=torch.uint8)

    monkeypatch.setattr(
        codebook_fitting, "fit_lut_b_codebook", lambda *a, **kw: (centers, scales)
    )
    # A diagonal Hessian isolates the column choices. GPTQ blocks straddle
    # scale boundaries and start inside a previously visited scale block.
    _, params, fallback = quantize_weight_lut_b(
        module, args, torch.eye(128), blocksize=48
    )
    assert not fallback
    assert torch.equal(params["weight"], expected)


@pytest.mark.parametrize(
    "preset_name, expected_scale_shape",
    [
        ("LUTB", (2, 1)),
        ("LUTB_BLOCK32", (2, 1, 16)),
    ],
)
def test_gptq_lutb_uses_hessian_diagonal_as_importance(
    preset_name, expected_scale_shape, monkeypatch
):
    torch.manual_seed(0)
    module = torch.nn.Linear(64, 16, bias=False, dtype=torch.bfloat16)
    importance = torch.linspace(0.1, 4.0, 64)
    hessian = torch.diag(importance)
    args = preset_name_to_scheme(preset_name, ["Linear"]).weights

    from llmcompressor.modifiers.experimental.lutb.observers import (
        codebook_fitting,
    )

    calculate_codebook_fn = codebook_fitting.fit_lut_b_codebook
    received_importance = []

    def calculate_codebook_spy(*args, **kwargs):
        received_importance.append(kwargs.get("importance"))
        return calculate_codebook_fn(*args, **kwargs)

    monkeypatch.setattr(codebook_fitting, "fit_lut_b_codebook", calculate_codebook_spy)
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
def test_gptq_lutb_qparams_survive_compression(preset_name, expected_scale_shape):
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
    assert tuple(module.weight_scale.shape) == expected_scale_shape
    expected = codebook_dequantize(
        module.weight_packed,
        module.weight_codebook,
        module.weight_scale,
        scheme.weights,
    )
    torch.testing.assert_close(expected, qparams["weight"])
    decompress_module(module)
    torch.testing.assert_close(module.weight, expected)
