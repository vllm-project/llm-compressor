import pytest
import torch
from compressed_tensors.quantization import QuantizationArgs, initialize_qparams

from llmcompressor.modifiers.quantization.calibration import materialize_qparams


@pytest.mark.parametrize("base_name", ["input", "weight", "output", "q", "k", "v"])
def test_materialize_qparams_preserves_identity_and_leaves_other_state_meta(base_name):
    module = torch.nn.Linear(4, 4, device="meta")
    initialize_qparams(
        module,
        base_name,
        QuantizationArgs(
            num_bits=4, type="float", strategy="tensor_group", group_size=2
        ),
        observed_shape=(4, 4),
        observed_dtype=torch.float32,
    )
    qparams = {
        name: param
        for name, param in module.named_parameters()
        if name not in {"weight", "bias"}
    }
    scale = getattr(module, f"{base_name}_scale")
    scale.calibration_tag = object()
    tag = scale.calibration_tag
    module.register_parameter("scale_alias", scale)
    module.child = torch.nn.Linear(4, 4, device="meta")
    initialize_qparams(
        module.child,
        base_name,
        QuantizationArgs(strategy="tensor"),
        observed_shape=(4, 4),
        observed_dtype=torch.float32,
    )

    materialize_qparams(module, torch.device("cpu"))

    for name, param in qparams.items():
        assert module.get_parameter(name) is param
        assert isinstance(param, torch.nn.Parameter)
        assert param.device.type == "cpu"
        assert not param.requires_grad
        torch.testing.assert_close(
            param, torch.full_like(param, 1 if name.endswith("_scale") else 0)
        )
    assert module.scale_alias is scale
    assert scale.calibration_tag is tag
    assert module.weight.is_meta and module.bias.is_meta
    assert all(param.is_meta for param in module.child.parameters())

    # Repeated onloads must leave previously calibrated or loaded qparams intact.
    scale.fill_(0.375)
    materialize_qparams(module, torch.device("cpu"))
    torch.testing.assert_close(scale, torch.full_like(scale, 0.375))
