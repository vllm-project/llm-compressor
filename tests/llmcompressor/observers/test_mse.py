import pytest
import torch
from compressed_tensors.quantization import (
    QuantizationStrategy,
    fake_quantize,
    preset_name_to_scheme,
)
from compressed_tensors.quantization.quant_args import QuantizationArgs
from compressed_tensors.quantization.utils import calculate_qparams, calculate_range
from compressed_tensors.utils import patch_attr
from compressed_tensors.utils.impl_backend import ImplBackend
from compressed_tensors.utils.triton import tl, triton

from llmcompressor.observers import MovingAverageMSEObserver, Observer
from llmcompressor.observers.helpers import flatten_for_calibration
from llmcompressor.observers.mse import MemorylessMSEObserver
from llmcompressor.utils.triton_utils import quantize_dequantize
from tests.testing_utils import requires_gpu_mem


@pytest.mark.parametrize(
    "strategy,symmetric,exp_loss",
    [
        ("tensor", True, 4.8103e-06),
        ("tensor", False, 1.1258e-06),
        ("channel", True, 2.5675e-06),
        ("channel", False, 2.3696e-07),
        ("group", True, 3.1282e-06),
        ("group", False, 1.3794e-07),
        ("block", True, 2.8968e-06),
        ("block", False, 5.6068e-07),
    ],
)
def test_mse_observer(strategy, symmetric, exp_loss):
    tensor = torch.arange(24).reshape((6, 4)) / 24
    num_bits = 8
    weights = QuantizationArgs(
        num_bits=num_bits,
        strategy=strategy,
        symmetric=symmetric,
        group_size=(2 if strategy == "group" else None),
        block_structure=([3, 2] if strategy == "block" else None),
        observer="mse",
    )

    observer = weights.observer
    observer = Observer.load_from_registry(observer, base_name="weight", args=weights)
    assert isinstance(observer, MovingAverageMSEObserver)

    qparams = observer(tensor).get_qparams()
    scale, zero_point = qparams["scale"], qparams["zero_point"]
    q_tensor = fake_quantize(tensor, scale, zero_point, weights)
    mse_loss = torch.sum((tensor - q_tensor).abs_().pow_(2)) / tensor.numel()
    assert mse_loss == pytest.approx(exp_loss, abs=1e-10)


def test_mse_observer_symmetric_scale_range():
    tensor = torch.rand(4, 4)
    tensor *= 127

    num_bits = 8
    weights = QuantizationArgs(num_bits=num_bits, symmetric=True, observer="mse")

    observer = weights.observer
    observer = Observer.load_from_registry(observer, base_name="weight", args=weights)
    qparams = observer(tensor).get_qparams()
    scale, zero_point = qparams["scale"], qparams["zero_point"]

    # if symmetric, max symmetric_range = abs(-128) / 255
    assert round(scale.item(), 4) <= 1.0039
    assert round(zero_point.item(), 4) == 0


def test_mse_fp4():
    module = torch.nn.Linear(6, 4)
    module.weight.data = torch.arange(24, dtype=torch.bfloat16).reshape((4, 6)) / 24

    weights = QuantizationArgs(
        num_bits=4,
        type="float",  # must be fp4
        symmetric=True,
        strategy="tensor_group",
        group_size=3,
    )

    observer = Observer.load_from_registry("mse", base_name="weight", args=weights)

    qparams = observer(module.weight).get_qparams()
    scale, zero_point, global_scale = (
        qparams["scale"],
        qparams["zero_point"],
        qparams["global_scale"],
    )

    # check mse loss
    qdq_tensor = fake_quantize(
        module.weight, scale, zero_point, weights, global_scale=global_scale
    )
    assert torch.nn.functional.mse_loss(qdq_tensor, module.weight) <= 0.0015  # 0.0013


@pytest.mark.parametrize(
    "preset,observed_shape",
    [
        pytest.param("W4A16", (16, 128), id="w4a16"),
        pytest.param("NVFP4A16", (8, 1024), id="nvfp4a16"),
    ],
)
@pytest.mark.parametrize("device", ["cuda", "xpu"])
@pytest.mark.parametrize("norm", [2.0, 2.4, 2.8, 3.0])
def test_mse_triton_matches_eager_for_realistic_schemes(
    preset, observed_shape, norm, device
):
    """Real W4A16 and NVFP4A16 group sizes preserve eager grid choices."""
    device_module = getattr(torch, device, None)
    if device_module is None or not device_module.is_available():
        pytest.skip(f"{device} is not available")

    args = preset_name_to_scheme(preset, ["Linear"]).weights
    torch.manual_seed(0)
    observed = flatten_for_calibration(
        torch.randn(*observed_shape, device=device, dtype=torch.bfloat16),
        "weight",
        args,
    )
    search_args = (observed, args, 0.5, 1000, 100.0, norm)
    search_kwargs = {"expand": 1.0}
    eager = ImplBackend.call("_grid_search_observer", *search_args, **search_kwargs)
    triton = ImplBackend.call(
        "_grid_search_observer_triton", *search_args, **search_kwargs
    )
    assert torch.equal(eager[0], triton[0])
    assert torch.equal(eager[1], triton[1])


@pytest.mark.parametrize("device", ["cuda", "xpu"])
@requires_gpu_mem(6)
def test_mse_triton_no_int32_offset_overflow(device):
    """The Triton grid search must address observed tensors past 2**31 elements.

    Before the int64 offset fix, the packed kernel computed
    ``qparam * group_size`` and the split kernel computed
    ``obs_idx * num_qparams * group_size`` in int32, so both the per-token
    search (``observed.unsqueeze(0)``) and the whole-batch search crashed
    with a CUDA illegal memory access once ``observed.numel()`` exceeded
    2**31. 524,289 tokens x hidden 4096 is the smallest hidden-4096 shape
    that crosses the old INT32_MAX offset bound.
    """
    device_module = getattr(torch, device, None)
    if device_module is None or not device_module.is_available():
        pytest.skip(f"{device} is not available")

    torch.manual_seed(0)
    tokens = 524_289  # tokens * 4096 == 2**31 + 4096 observed elements
    observed = torch.randn(tokens, 4096, device=device, dtype=torch.bfloat16)
    observed = observed.reshape(tokens, 4096 // 128, 128)

    args = QuantizationArgs(
        num_bits=8,
        strategy="group",
        symmetric=False,
        group_size=128,
        observer="mse",
    )
    # a few grid candidates are enough to exercise the addressing: the crash
    # happened in the first load of either kernel
    search_args = (0.05, 0, 100.0, 2.4)
    search_kwargs = {"expand": 1.0}

    # whole-batch search -> split kernel
    _, batch_max = ImplBackend.call(
        "_grid_search_observer_triton", observed, args, *search_args, **search_kwargs
    )
    # per-token search -> packed kernel
    _, token_max = ImplBackend.call(
        "_grid_search_observer_triton",
        observed.unsqueeze(0),
        args,
        *search_args,
        **search_kwargs,
    )
    assert batch_max.shape == (4096 // 128,)
    assert token_max.shape == (tokens, 4096 // 128)
    assert torch.isfinite(batch_max).all()
    assert torch.isfinite(token_max).all()


@triton.jit
def _qdq_kernel(
    values_ptr,
    scale_ptr,
    zero_point_ptr,
    out_ptr,
    num_values,
    group_size,
    q_min,
    q_max,
    QUANT_TYPE: tl.constexpr,
    NUM_BITS: tl.constexpr,
    HAS_ZP: tl.constexpr,
    COMPUTE_DTYPE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < num_values
    group = offsets // group_size
    values = tl.load(values_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    scale = tl.load(scale_ptr + group, mask=mask, other=1.0).to(tl.float32)
    zero_point = tl.load(zero_point_ptr + group, mask=mask, other=0.0).to(tl.float32)
    result = quantize_dequantize(
        values,
        scale,
        zero_point,
        q_min,
        q_max,
        QUANT_TYPE=QUANT_TYPE,
        NUM_BITS=NUM_BITS,
        HAS_ZP=HAS_ZP,
        COMPUTE_DTYPE=COMPUTE_DTYPE,
    )
    tl.store(out_ptr + offsets, result, mask=mask)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("symmetric", [True, False])
@pytest.mark.parametrize("num_bits", [4, 8])
@pytest.mark.parametrize("device", ["cuda", "xpu"])
def test_triton_qdq_matches_fake_quantize(num_bits, symmetric, dtype, device):
    """The shared QDQ helper reproduces fake_quantize bit for bit."""
    device_module = getattr(torch, device, None)
    if device_module is None or not device_module.is_available():
        pytest.skip(f"{device} is not available")

    args = QuantizationArgs(
        num_bits=num_bits,
        symmetric=symmetric,
        strategy=QuantizationStrategy.GROUP,
        group_size=128,
    )
    torch.manual_seed(0)
    observed = flatten_for_calibration(
        torch.randn(64, 1024, device=device, dtype=dtype), "weight", args
    )
    scale, zero_point = calculate_qparams(
        min_vals=torch.amin(observed, dim=(0, -1)),
        max_vals=torch.amax(observed, dim=(0, -1)),
        quantization_args=args,
        global_scale=None,
    )
    with patch_attr(args, "strategy", QuantizationStrategy.TOKEN):
        expected = fake_quantize(
            observed, scale.unsqueeze(-1), zero_point.unsqueeze(-1), args
        )

    values = observed.reshape(-1).contiguous()
    result = torch.empty_like(values, dtype=torch.float32)
    q_min, q_max = calculate_range(args, values.device)
    block = 1024
    _qdq_kernel[(triton.cdiv(values.numel(), block),)](
        values,
        scale.reshape(-1).to(torch.float32).contiguous(),
        zero_point.reshape(-1).to(torch.float32).contiguous(),
        result,
        values.numel(),
        args.group_size,
        float(q_min),
        float(q_max),
        QUANT_TYPE=0,
        NUM_BITS=num_bits,
        HAS_ZP=not symmetric,
        COMPUTE_DTYPE={torch.float32: 0, torch.float16: 1, torch.bfloat16: 2}[dtype],
        BLOCK=block,
    )
    assert torch.equal(result.to(dtype).reshape(observed.shape), expected)


@pytest.mark.parametrize("device", ["cuda", "xpu"])
def test_triton_bf16_qdq_matches_fake_quantize_for_signed_values(device):
    """BF16 QDQ must materialize rounding for negative normalized values."""
    device_module = getattr(torch, device, None)
    if device_module is None or not device_module.is_available():
        pytest.skip(f"{device} is not available")

    args = QuantizationArgs(
        num_bits=4,
        symmetric=True,
        strategy=QuantizationStrategy.GROUP,
        group_size=16,
    )
    observed = flatten_for_calibration(
        torch.linspace(-4.0, 4.0, 64, device=device, dtype=torch.bfloat16).repeat(4, 1),
        "weight",
        args,
    )
    scale, zero_point = calculate_qparams(
        min_vals=torch.amin(observed, dim=(0, -1)),
        max_vals=torch.amax(observed, dim=(0, -1)),
        quantization_args=args,
        global_scale=None,
    )
    with patch_attr(args, "strategy", QuantizationStrategy.TOKEN):
        expected = fake_quantize(
            observed, scale.unsqueeze(-1), zero_point.unsqueeze(-1), args
        )

    values = observed.reshape(-1).contiguous()
    result = torch.empty_like(values, dtype=torch.float32)
    q_min, q_max = calculate_range(args, values.device)
    block = 1024
    _qdq_kernel[(triton.cdiv(values.numel(), block),)](
        values,
        scale.reshape(-1).to(torch.float32).contiguous(),
        zero_point.reshape(-1).to(torch.float32).contiguous(),
        result,
        values.numel(),
        args.group_size,
        float(q_min),
        float(q_max),
        QUANT_TYPE=0,
        NUM_BITS=4,
        HAS_ZP=False,
        COMPUTE_DTYPE=2,
        BLOCK=block,
    )
    assert torch.equal(result.to(torch.bfloat16).reshape(observed.shape), expected)


@pytest.mark.parametrize(
    "observer_cls", [MemorylessMSEObserver, MovingAverageMSEObserver]
)
def test_mse_observer_rejects_expand_below_one(observer_cls):
    # `expand` scales the initial search range (min/max * expand) and the grid
    # search can only shrink it further, so an expand < 1.0 starts below the
    # observed range and can never cover the data. Every MSE observer must
    # reject it rather than silently produce a degenerate range.
    args = QuantizationArgs(num_bits=8, symmetric=True, observer="mse")
    with pytest.raises(ValueError, match="expand value must be at least 1.0"):
        observer_cls(base_name="weight", args=args, expand=0.5)

    # expand >= 1.0 is accepted.
    observer_cls(base_name="weight", args=args, expand=1.0)
