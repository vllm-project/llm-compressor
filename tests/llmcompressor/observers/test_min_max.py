import pytest
import torch
from compressed_tensors.quantization.quant_args import QuantizationArgs

from llmcompressor.observers import Observer


@pytest.mark.parametrize(
    "symmetric,expected_scale,expected_zero_point",
    [
        (True, 0.0078, 0),
        (False, 0.0039, -128),
    ],
)
def test_min_max_observer(symmetric, expected_scale, expected_zero_point):
    tensor = torch.tensor([1, 1, 1, 1, 1])
    num_bits = 8

    weights = QuantizationArgs(
        num_bits=num_bits, symmetric=symmetric, observer="minmax"
    )

    observer = weights.observer
    observer = Observer.load_from_registry(observer, base_name="weight", args=weights)
    qparams = observer(tensor).get_qparams()
    scale, zero_point = qparams["scale"], qparams["zero_point"]

    assert round(scale.item(), 4) == expected_scale
    assert round(zero_point.item(), 4) == expected_zero_point


def test_min_max_observer_symmetric_scale_range():
    tensor = torch.rand(4, 4)
    tensor *= 127

    num_bits = 8
    weights = QuantizationArgs(num_bits=num_bits, symmetric=True, observer="minmax")

    observer = weights.observer
    observer = Observer.load_from_registry(observer, base_name="weight", args=weights)
    qparams = observer(tensor).get_qparams()
    scale, zero_point = qparams["scale"], qparams["zero_point"]

    # if symmetric, max symmetric_range = abs(-128) / 255
    assert round(scale.item(), 4) <= 1.0039
    assert round(zero_point.item(), 4) == 0


def test_min_max_observer_value_update():
    inp = torch.tensor([[1, 1, 1, 1, 1]])
    inp_update_max = torch.tensor([[127, 1, 1, 1, 1]])
    inp_update_min = torch.tensor([[-128, 1, 1, 1, 1]])

    delta = 1e-6

    tensors = [
        inp,
        inp,
        inp_update_max,  # update max
        inp,
        inp_update_min,  # update min
    ]

    num_bits = 8
    args = QuantizationArgs(
        num_bits=num_bits, strategy="tensor", symmetric=True, observer="minmax"
    )
    observer = Observer.load_from_registry("minmax", base_name="input", args=args)
    curr_max = 1
    curr_min = 1
    for i, tensor in enumerate(tensors):
        observer(tensor)
        min_vals = observer.min_vals
        max_vals = observer.max_vals
        curr_max = max(max_vals[0], curr_max)
        curr_min = min(min_vals[0], curr_min)

        if i < 2:
            assert curr_max == 1
            assert curr_min == 1
        elif i < 4:
            assert abs(curr_max - 2.2600) < delta
            assert curr_min == 1
        else:
            assert abs(curr_max - 2.2600) < delta
            assert abs(curr_min - (-0.2900)) < delta


@pytest.mark.parametrize("observer", ["minmax", "mse"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("first,rest", [(8.0, 10.0), (20.0, 15.0)])
def test_moving_average_low_precision(observer, dtype, first, rest):
    """The moving average must not depend on the precision of the activations"""
    # a single candidate range, so that both observers average the same values
    observer_kwargs = {"maxshrink": 0.02, "grid": 50} if observer == "mse" else {}

    def get_scale(dtype):
        args = QuantizationArgs(
            num_bits=8,
            type="float",
            strategy="tensor",
            observer=observer,
            observer_kwargs=observer_kwargs,
        )
        obs = Observer.load_from_registry(observer, base_name="input", args=args)
        for value in [first] + [rest] * 300:
            obs(torch.tensor([[value, -value / 2]], dtype=dtype))
        return obs.get_qparams()["scale"]

    scale = get_scale(dtype)
    assert scale.dtype == dtype
    torch.testing.assert_close(
        scale.double(),
        get_scale(torch.float64),
        rtol=2 * torch.finfo(dtype).eps,
        atol=0.0,
    )


@pytest.mark.parametrize("base_name", ["input", "weight"])
def test_moving_average_statistics_dtype(base_name):
    """
    Activation statistics are fp32 from the first observation, since DDP ranks reduce
    them together and may not observe the same number of batches. Weights are only
    observed once and never averaged.
    """
    args = QuantizationArgs(num_bits=8, strategy="tensor", observer="minmax")
    observer = Observer.load_from_registry("minmax", base_name=base_name, args=args)
    observer(torch.randn(4, 8, dtype=torch.bfloat16))

    expected = torch.bfloat16 if base_name == "weight" else torch.float32
    assert observer.min_vals.dtype == observer.max_vals.dtype == expected
    assert observer.get_qparams()["scale"].dtype == torch.bfloat16
    # the observed dtype is deleted together with the statistics
    assert observer._observed_dtype is None
