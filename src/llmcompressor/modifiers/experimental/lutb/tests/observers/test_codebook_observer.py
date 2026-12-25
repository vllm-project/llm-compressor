import torch
from compressed_tensors.quantization import (
    QuantizationArgs,
    QuantizationStrategy,
    QuantizationType,
    initialize_module_for_quantization,
    preset_name_to_scheme,
)

from llmcompressor.modifiers.experimental.lutb.observers import codebook  # noqa: F401
from llmcompressor.modifiers.quantization.calibration import (
    initialize_observer,
    observe,
    update_qparams,
)
from llmcompressor.observers import Observer


def _args(sub_block_structure=None):
    return QuantizationArgs(
        num_bits=3,
        type=QuantizationType.CODEBOOK,
        strategy=QuantizationStrategy.BLOCK,
        block_structure=[8, 64],
        sub_block_structure=sub_block_structure,
        scale_dtype=torch.uint8,
    )


def test_codebook_mse_observer_fits_format_qparams():
    weight = torch.randn(8, 64)
    observer = Observer.load_from_registry(
        "codebook_mse", base_name="weight", args=_args()
    )

    observer(weight)
    qparams = observer.get_qparams()

    assert qparams["codebook"].shape == (1, 1, 8)
    assert qparams["codebook"].dtype == torch.float8_e4m3fn
    assert qparams["scale"].shape == (1, 1)
    assert qparams["scale"].dtype == torch.uint8


def test_codebook_imatrix_observer_uses_collected_activation_importance():
    module = torch.nn.Linear(64, 8, bias=False)
    observer = Observer.load_from_registry(
        "codebook_imatrix", base_name="weight", args=_args([1, 32])
    )
    observer.attach(module)

    inputs = torch.randn(8, 64)
    inputs[:, :32] *= 10
    module(inputs[0])
    module(inputs[1:])
    assert observer._imatrix_count.item() == len(inputs)
    torch.testing.assert_close(observer._imatrix_sum, inputs.square().sum(dim=0))
    observer(module.weight)
    qparams = observer.get_qparams()
    observer.detach(module)

    assert qparams["codebook"].shape == (1, 1, 8)
    assert qparams["scale"].shape == (1, 1, 16)
    assert torch.isfinite(qparams["codebook"].float()).all()
    assert qparams["scale"].dtype == torch.uint8


def test_codebook_fit_options_are_observer_configuration():
    args = _args([1, 32])
    args.observer_kwargs = {"scale_fit_iterations": 0}
    observer = Observer.load_from_registry(
        "codebook_mse",
        base_name="weight",
        args=args,
    )

    assert observer.fit_kwargs["scale_fit_iterations"] == 0
    assert observer.args.observer_kwargs["scale_fit_iterations"] == 0


def test_codebook_observer_lifecycle_populates_module_qparams():
    module = torch.nn.Linear(64, 8, bias=False)
    scheme = preset_name_to_scheme("LUTB_BLOCK32", ["Linear"])
    scheme.weights.observer = "codebook_mse"
    initialize_module_for_quantization(module, scheme)
    initialize_observer(
        module,
        "weight",
        observer_kwargs={"scale_fit_iterations": 0},
    )

    observe(module, "weight")
    update_qparams(module, "weight")

    assert module.weight_codebook.shape == (1, 1, 8)
    assert module.weight_codebook.dtype == torch.float8_e4m3fn
    assert module.weight_scale.shape == (1, 1, 16)
    assert module.weight_scale.dtype == torch.uint8
