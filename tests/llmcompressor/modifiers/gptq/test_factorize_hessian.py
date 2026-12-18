import pytest
import torch

from llmcompressor.modifiers.gptq.helpers import factorize_hessian


@pytest.mark.unit
@pytest.mark.parametrize("batch_size", [2, 16])
def test_factorize_hessian_falls_back_when_inverse_is_not_definite(
    batch_size, monkeypatch
):
    """An ill-conditioned Hessian can factorize while its inverse cannot. Such
    modules fall back to RTN instead of raising"""
    num_columns = 8
    weights = torch.randn(batch_size, 4, num_columns)
    inp = torch.randn(batch_size, num_columns, 32)
    hessians = inp @ inp.transpose(1, 2)
    used_rtn_fallback = torch.zeros(batch_size, dtype=torch.bool)

    def not_definite_inverse(input, upper=False, *, out):
        out.copy_(-torch.eye(num_columns).expand_as(out))
        return out

    monkeypatch.setattr(torch, "cholesky_inverse", not_definite_inverse)
    factors = factorize_hessian(weights, hessians, 0.01, used_rtn_fallback)

    assert used_rtn_fallback.all()
    torch.testing.assert_close(factors, torch.eye(num_columns).expand_as(factors))


@pytest.mark.unit
@pytest.mark.parametrize("batch_size", [2, 16])
def test_factorize_hessian_definite(batch_size):
    num_columns = 8
    weights = torch.randn(batch_size, 4, num_columns)
    inp = torch.randn(batch_size, num_columns, 32)
    hessians = inp @ inp.transpose(1, 2)
    expected = hessians.clone()
    used_rtn_fallback = torch.zeros(batch_size, dtype=torch.bool)

    factors = factorize_hessian(weights, hessians, 0.01, used_rtn_fallback)

    assert not used_rtn_fallback.any()
    diag = torch.diagonal(expected, dim1=-2, dim2=-1)
    diag.add_(0.01 * diag.mean(dim=-1, keepdim=True))
    reference = torch.linalg.cholesky(torch.linalg.inv(expected), upper=True)
    torch.testing.assert_close(factors, reference, rtol=1e-3, atol=1e-4)
