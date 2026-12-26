import pytest
import torch
from compressed_tensors.quantization import ActivationOrdering, QuantizationArgs
from compressed_tensors.utils.impl_backend import ENFORCE_EAGER

from llmcompressor.modifiers.gptq import gptq_quantize as kernels
from llmcompressor.modifiers.gptq.factor import FactorHessian


@pytest.fixture(params=["cpu-eager", "cuda-eager", "cuda-triton"])
def backend(request, monkeypatch):
    device, kind = request.param.split("-")
    if device == "cuda" and (
        not torch.accelerator.is_available()
        or torch.accelerator.current_accelerator().type != "cuda"
    ):
        pytest.skip("CUDA is unavailable")
    if kind == "triton" and (not kernels.HAS_TRITON or ENFORCE_EAGER):
        pytest.skip("Triton is unavailable or disabled by compressed-tensors")
    monkeypatch.setenv("LLMCOMPRESSOR_DISABLE_GPTQ_TRITON", str(int(kind == "eager")))
    previous_precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    yield device, kind
    torch.set_float32_matmul_precision(previous_precision)


def test_dispatched_kernel_block_residual(backend, mocker):
    """The GPTQ error identity uses the block input before in-place updates."""
    device, kind = backend
    gen = torch.Generator().manual_seed(821)
    batch, rows, width = 2, 19, 8
    target = torch.randn(batch, rows, width, generator=gen).to(device)
    upper = 0.4 * torch.randn(batch, width, width, generator=gen).triu(1)
    upper.diagonal(dim1=-2, dim2=-1).fill_(1.25)
    upper = upper.to(device)
    work = target.clone()
    q, errors, losses = (torch.empty_like(work) for _ in range(3))
    args = QuantizationArgs(num_bits=4, strategy="channel", symmetric=True)
    eager = mocker.spy(kernels, "fake_quantize")
    fused = mocker.spy(kernels, "fused_gptq_block_update")
    kernels.gptq_block_update(
        work,
        upper,
        q,
        errors,
        losses,
        scale=torch.full((batch, rows, 1), 0.25, device=device),
        zero_point=None,
        global_scale=None,
        g_idx=None,
        quant_args=args,
        i1=0,
    )
    assert (eager.call_count, fused.call_count) == (
        (0, 1) if kind == "triton" else (width, 0)
    )
    propagated = errors @ upper
    torch.testing.assert_close(target - q, propagated, atol=4e-7, rtol=3e-6)
    assert torch.equal(losses, errors.square())
    wrong = (work - q - propagated).abs().max().item()
    assert wrong > 0.01


@pytest.mark.parametrize(
    ("order", "damping"),
    [
        (None, 0.06),
        (ActivationOrdering.WEIGHT, 0.06),
        (ActivationOrdering.STATIC, 0.06),
        (ActivationOrdering.WEIGHT, 0),
    ],
)
def test_grouped_factors_match_single_dense_solves(backend, order, damping, mocker):
    """Independent layer factors, scales, permutations and dead columns."""
    device, kind = backend
    gen = torch.Generator().manual_seed(1729)
    # Ten blocks cross a chunk boundary and end in a short eager block.
    batch, rows, width, rank = 2, 19, 75, 3
    w = torch.randn(batch, rows, width, generator=gen).to(device)
    d = (0.5 + torch.rand(batch, width, generator=gen)).to(device)
    u = (0.8 * torch.randn(batch, width, rank, generator=gen)).to(device)
    dead_col = [4, 73]
    for layer, col in enumerate(dead_col):
        u[layer, col] = 0
        d[layer, col] = 0
    if damping == 0:
        # Each undamped H is still positive definite: U on the two additional
        # zero-D rows has independent directions. The dead row is repaired to one.
        for layer, zero_cols in enumerate(([0, 32], [8, 63])):
            d[layer, zero_cols] = 0
            u[layer, zero_cols] = 2 * torch.eye(rank, device=device)[:2]
    h = torch.diag_embed(d) + u @ u.mT
    group_size = 4
    groups = (width + group_size - 1) // group_size
    scale = (0.2 + 0.12 * torch.rand(batch, rows, groups, generator=gen)).to(device)
    zp = torch.randint(-2, 3, (batch, rows, groups), generator=gen).to(
        device, dtype=torch.int8
    )
    args = QuantizationArgs(
        num_bits=4,
        strategy="group",
        group_size=group_size,
        symmetric=False,
        actorder=order,
    )
    common = dict(global_scale=None, quant_args=args, blocksize=8, percdamp=damping)
    eager = mocker.spy(kernels, "fake_quantize")
    fused = mocker.spy(kernels, "fused_gptq_block_update")
    q, loss, fallback = kernels.quantize_weight(
        w.clone(), FactorHessian(d.clone(), u.clone()), scale, zp, **common
    )
    expected_widths = [8] * (width // 8) if kind == "triton" else []
    assert [call.args[0].shape[-1] for call in fused.call_args_list] == expected_widths
    assert eager.call_count == (3 if kind == "triton" else width)
    assert fallback.tolist() == [False, False]
    for layer, col in enumerate(dead_col):
        item = slice(layer, layer + 1)
        q_dense, loss_dense, _ = kernels.quantize_weight(
            w[item].clone(), h[item].clone(), scale[item], zp[item], **common
        )
        assert torch.equal(q[item], q_dense)
        assert torch.count_nonzero(q[layer, :, col]) == 0
        torch.testing.assert_close(loss[item], loss_dense, rtol=2e-5, atol=1e-6)

        # Upstream repairs the dead diagonal before computing the damping mean.
        metric = h[layer].double().clone()
        metric[col, col] = 1
        metric.diagonal().add_(damping * metric.diagonal().mean())
        residual = w[layer].double() - q[layer].double()
        residual[:, col] = 0
        objective = 0.5 * ((residual @ metric) * residual).sum()
        torch.testing.assert_close(
            loss[layer].double(), objective, rtol=2e-5, atol=1e-6
        )


@pytest.mark.parametrize("zero_residual", [False, True])
def test_only_bad_layers_fall_back_between_two_coupled_layers(backend, zero_residual):
    """Two middle layers use RTN. The neighbors each require cross-block updates."""
    device, _ = backend
    w = torch.full((4, 1, 2), 0.49, device=device)
    w[3, 0, 1] *= -1
    d = torch.ones(4, 2, device=device)
    d[1] = -3
    u = torch.ones(4, 2, 1, device=device)
    u[2, 0] = float("nan")
    u[3, 1] = -1
    if zero_residual:
        # First H = [[1,1],[1,2]] is SPD; second H = [[1,1],[1,1]] is singular.
        d[0, 0] = 0
        d[1] = 0
    args = QuantizationArgs(num_bits=4, strategy="channel", symmetric=True)
    scale = torch.ones(4, 1, 1, device=device)
    q, loss, fallback = kernels.quantize_weight(
        w.clone(),
        FactorHessian(d, u),
        scale,
        torch.zeros_like(scale),
        None,
        args,
        blocksize=1,
        percdamp=0,
    )
    assert fallback.tolist() == [False, True, True, False]
    assert q.flatten(1).tolist() == [[0, 1], [0, 0], [0, 0], [0, -1]]
    effective_h = torch.diag_embed(d) + u @ u.mT
    effective_h[1:3] = torch.eye(2, device=device)
    residual = (w - q).double()
    objective = 0.5 * ((residual @ effective_h.double()) * residual).sum((1, 2))
    torch.testing.assert_close(loss.double(), objective, rtol=2e-5, atol=1e-6)


@pytest.mark.parametrize("blocksize", [1, 3])
def test_undamped_positive_pivot_at_small_feature_scale(blocksize):
    """An independent high-variance feature must not erase a small SPD block."""
    s = 2.0**-60
    d = torch.tensor([[0.0, s, s]])
    u = torch.tensor([[[1.0, 0.0], [0.0, s**0.5], [0.0, s**0.5]]])
    w = torch.tensor([[[0.0, 0.49, 0.49]]])
    scale = torch.ones(1, 1, 1)
    args = QuantizationArgs(num_bits=4, strategy="channel", symmetric=True)
    q, loss, fallback = kernels.quantize_weight(
        w.clone(),
        FactorHessian(d, u),
        scale,
        torch.zeros_like(scale),
        None,
        args,
        blocksize=blocksize,
        percdamp=0,
    )
    assert fallback.tolist() == [False]
    assert q.flatten().tolist() == [0, 0, 1]
    residual = (w - q).double()
    metric = torch.diag_embed(d.double()) + u.double() @ u.double().mT
    objective = 0.5 * ((residual @ metric) * residual).sum((1, 2))
    torch.testing.assert_close(loss.double(), objective, rtol=2e-5, atol=0)
