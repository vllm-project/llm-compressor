import pytest
import torch
from compressed_tensors.quantization.quant_args import QuantizationArgs

from llmcompressor.observers import Observer
from llmcompressor.observers.helpers import ema_reduce, lerp


def _load(name, base_name, strategy, **observer_kwargs):
    args = QuantizationArgs(
        num_bits=8,
        strategy=strategy,
        symmetric=False,
        observer=name,
        observer_kwargs=observer_kwargs,
    )
    return Observer.load_from_registry(name, base_name=base_name, args=args)


def _samples(base_name, lengths, hidden=32, num_heads=4, head_dim=8, dtype=None):
    torch.manual_seed(0)
    samples = []
    for index, length in enumerate(lengths):
        scale = 0.5 + index  # scale each sample differently
        if base_name in ("q", "k", "v"):
            shape = (1, num_heads, length, head_dim)
        else:
            shape = (1, length, hidden)
        samples.append((torch.randn(shape, dtype=dtype or torch.float64) * scale))
    return samples


def _seq_dim(base_name):
    return 2 if base_name in ("q", "k", "v") else 1


@pytest.mark.unit
@pytest.mark.parametrize("name", ["minmax", "mse"])
@pytest.mark.parametrize("dtype", [torch.float64, torch.bfloat16])
@pytest.mark.parametrize(
    "base_name,strategy",
    [
        ("input", "tensor"),
        ("output", "tensor"),
        ("k", "tensor"),
        ("v", "attn_head"),
    ],
)
@pytest.mark.parametrize("batch_size", [2, 4])
def test_moving_average_independent_of_batch_size(
    name, base_name, strategy, batch_size, dtype
):
    # the same samples, of the same length, give the same statistics whether observed
    # one at a time or concatenated along the batch dimension. The running average
    # is accumulated at fp32 even for low-precision observations, so equality holds
    # at bf16 too, where rounding the statistic after every batch would not.
    samples = _samples(base_name, [7] * 8, dtype=dtype)

    one_at_a_time = _load(name, base_name, strategy, averaging_constant=0.1)
    for sample in samples:
        one_at_a_time(sample)

    batched = _load(name, base_name, strategy, averaging_constant=0.1)
    for start in range(0, len(samples), batch_size):
        batched(torch.cat(samples[start : start + batch_size], dim=0))

    assert torch.allclose(batched.min_vals, one_at_a_time.min_vals)
    assert torch.allclose(batched.max_vals, one_at_a_time.max_vals)


@pytest.mark.unit
@pytest.mark.parametrize("name", ["minmax", "mse"])
@pytest.mark.parametrize("dtype", [torch.float64, torch.bfloat16])
@pytest.mark.parametrize(
    "base_name,strategy", [("input", "tensor"), ("k", "tensor"), ("v", "attn_head")]
)
@pytest.mark.parametrize("lengths", [[7, 7, 7, 7], [3, 11, 1, 6]])
def test_moving_average_independent_of_packing(
    name, base_name, strategy, lengths, dtype
):
    # samples of different lengths packed into one row (concatenated along the sequence
    # dimension) give the same statistics as observing them one at a time, with no
    # need to tell the observer where the samples begin
    samples = _samples(base_name, lengths, dtype=dtype)
    seq_dim = _seq_dim(base_name)

    one_at_a_time = _load(name, base_name, strategy, averaging_constant=0.1)
    for sample in samples:
        one_at_a_time(sample)

    packed = _load(name, base_name, strategy, averaging_constant=0.1)
    packed(torch.cat(samples, dim=seq_dim))

    assert torch.allclose(packed.min_vals, one_at_a_time.min_vals)
    assert torch.allclose(packed.max_vals, one_at_a_time.max_vals)


@pytest.mark.unit
def test_minmax_averages_each_token():
    # a single forward of three tokens applies the moving average three times
    observed = torch.tensor([[[-1.0, 1.0], [-3.0, 5.0], [-2.0, 4.0]]])
    observer = _load("minmax", "input", "tensor", averaging_constant=0.25)
    observer(observed)

    # per-token maxima are 1, 5, 4; the first initializes, the rest lerp at 0.25
    expected_max = lerp(lerp(torch.tensor(1.0), 5.0, 0.25), 4.0, 0.25)
    expected_min = lerp(lerp(torch.tensor(-1.0), -3.0, 0.25), -2.0, 0.25)
    assert torch.allclose(observer.max_vals, expected_max)
    assert torch.allclose(observer.min_vals, expected_min)


@pytest.mark.unit
@pytest.mark.parametrize("name", ["static_minmax", "memoryless_minmax"])
def test_other_minmax_observers_observe_whole_batch(name):
    # non-averaging observers still take the min/max over every token at once
    batch = torch.tensor([[[-1.0, 1.0], [-3.0, 5.0]]])
    observer = _load(name, "input", "tensor")
    observer(batch)

    assert observer.min_vals.item() == -3.0
    assert observer.max_vals.item() == 5.0


@pytest.mark.unit
@pytest.mark.parametrize("name", ["minmax", "mse"])
def test_moving_average_advances_below_observed_dtype_resolution(name):
    # The default per-token constant moves a statistic of magnitude 1 by
    # ~0.0013 per 256-token batch, below bf16's half-ULP of 0.0039: rounding the
    # running average back to bf16 after every batch would discard each update
    # and stall the statistic at its initialization, and larger batches would
    # advance while batch_size=1 stalls. The average is instead accumulated at
    # fp32 and only cast back to the observed dtype when qparams are computed.
    length = 256
    observed = torch.ones((1, length, 2), dtype=torch.bfloat16)
    observed[..., 0] = -1.0

    observer = _load(name, "input", "tensor")  # default averaging_constant 5e-6
    observer(observed)
    for _ in range(3):
        observer(2 * observed)

    assert observer.min_vals.dtype == torch.float32
    assert observer.max_vals.dtype == torch.float32
    # the first call initializes from the first batch; the next 768 tokens pull
    # toward the shifted range, leaving the initial value with decay ** 768
    expected = 2.0 - (1.0 - 5e-6) ** 768
    assert torch.allclose(observer.max_vals, torch.tensor(expected), rtol=1e-4)
    assert torch.allclose(observer.min_vals, torch.tensor(-expected), rtol=1e-4)


@pytest.mark.unit
def test_ema_reduce_matches_sequential_lerp():
    torch.manual_seed(0)
    tokens = torch.randn(10, 3, dtype=torch.float64)

    value = None
    for token in tokens:
        value = token if value is None else lerp(value, token, 0.3)

    assert torch.allclose(ema_reduce(None, tokens, 0.3), value)


@pytest.mark.unit
def test_ema_reduce_continues_from_prior():
    torch.manual_seed(0)
    tokens = torch.randn(6, 3, dtype=torch.float64)
    prior = torch.randn(3, dtype=torch.float64)

    value = prior
    for token in tokens:
        value = lerp(value, token, 0.2)

    assert torch.allclose(ema_reduce(prior, tokens, 0.2), value)


@pytest.mark.unit
def test_ema_reduce_averaging_constant_one_keeps_last():
    tokens = torch.tensor([[1.0], [2.0], [3.0]])
    assert torch.equal(
        ema_reduce(torch.tensor([9.0]), tokens, 1.0), torch.tensor([3.0])
    )
