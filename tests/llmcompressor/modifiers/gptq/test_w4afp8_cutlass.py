import pytest
import torch
from compressed_tensors.quantization import preset_name_to_scheme

from llmcompressor.modifiers.gptq import GPTQModifier
from llmcompressor.modifiers.gptq.gptq_quantize import quantize_weight


@pytest.mark.parametrize(
    "scheme,order,block",
    [
        ("W4A16", None, 128),
        ("W4AFP8", "static", 128),
        ("W4AFP8", None, 64),
    ],
)
def test_cutlass_rejects_incompatible_recipes(scheme, order, block):
    with pytest.raises(ValueError, match="w4afp8_cutlass"):
        GPTQModifier(
            scheme=scheme, actorder=order, block_size=block, w4afp8_cutlass=True
        ).resolve_quantization_config()


@pytest.mark.parametrize("use_groups", [False, True])
def test_cutlass_accepts_equivalent_recipes(use_groups):
    if use_groups:
        recipe = {
            "config_groups": {"proj": preset_name_to_scheme("W4AFP8", ["Linear"])}
        }
    else:
        recipe = {"scheme": {"W4AFP8": ["Linear"]}}
    modifier = GPTQModifier(**recipe, actorder=None, w4afp8_cutlass=True)
    config = modifier.resolve_quantization_config(has_calibration_data=True)
    assert len(config.config_groups) == 1


@pytest.mark.parametrize("invalid", ["no_weights", "no_input", "int8", "static_fp8"])
def test_cutlass_validates_every_group(invalid):
    other = preset_name_to_scheme("W4AFP8", ["up_proj"])
    if invalid == "no_weights":
        other.weights = None
    elif invalid == "no_input":
        other.input_activations = None
    elif invalid == "int8":
        other.input_activations.type = "int"
    else:
        other.input_activations = preset_name_to_scheme(
            "FP8", ["Linear"]
        ).input_activations
    groups = {"gate": preset_name_to_scheme("W4AFP8", ["gate_proj"]), "up": other}
    with pytest.raises(ValueError, match="w4afp8_cutlass"):
        GPTQModifier(
            config_groups=groups, actorder=None, w4afp8_cutlass=True
        ).resolve_quantization_config()


def test_cutlass_selection_and_feedback():
    modifier = GPTQModifier(scheme="W4AFP8", actorder=None, w4afp8_cutlass=True)
    args = next(
        iter(modifier.resolve_quantization_config().config_groups.values())
    ).weights
    scales = torch.tensor([[[0.75, 1.0]], [[0.75, 0.75]]], dtype=torch.bfloat16)
    weights = torch.zeros(2, 1, 256)
    weights[:, :, 0] = -2.59375
    weights[1, 0, 0] = -2.5625
    hessian = torch.eye(256).repeat(2, 1, 1)

    def solve(**kwargs):
        result, losses, fallback = quantize_weight(
            weights.clone(),
            hessian.clone(),
            scales,
            torch.zeros_like(scales),
            None,
            args,
            percdamp=0,
            **kwargs,
        )
        assert not fallback.any()
        return result, losses

    baseline, _ = solve()
    assert baseline[:, 0, 0].tolist() == [-2.25, -2.25]
    result, losses = solve(w4afp8_cutlass=True)
    # Row max 1: 336 rounds to 320, so -4 decodes to -160/56.
    # Row max 0.75: the factor is exact, but -3 * 56 rounds to -160.
    assert result[:, 0, 0].tolist() == [-3.0, -2.25]
    torch.testing.assert_close(
        losses,
        torch.tensor(
            [
                (-2.59375 + 160 / 56) ** 2 / 2,
                (-2.5625 + 160 * 0.75 / 56) ** 2 / 2,
            ]
        ),
    )

    # Isolate product rounding: 0.75 survives conversion but -3 * 56
    # rounds to -160. Without rounding this product, -3 would win.
    weights[1, 0, 0] = -2.59375
    result, _ = solve(w4afp8_cutlass=True)
    assert result[1, 0, 0] == -3.0

    # Correlate column zero with the next group. Feedback from the
    # decoded value adds ~0.133, while the stored carrier would add ~0.203.
    hessian[:, 0, 128] = hessian[:, 128, 0] = 0.5
    weights[:, 0, 128] = 0.33
    result, _ = solve(w4afp8_cutlass=True)
    assert result[0, 0, 128] == 0
    weights[:, 0, 128] = 0.4
    result, _ = solve(w4afp8_cutlass=True)
    assert result[0, 0, 128] == 1

    # A tiny positive scale can round to a zero factor. Keep a zero carrier
    # instead of the first tied code (-8) when all 16 levels collapse.
    scales[0, 0, 0] = 2**-24
    result, _ = solve(w4afp8_cutlass=True)
    assert result.dtype == weights.dtype
    assert result[0, 0, 0] == 0
