import pytest
import torch

from llmcompressor.modifiers.gptq import GPTQModifier, helpers


def _inputs():
    n = 2 * helpers.MIN_BATCHED_CHOLESKY_SIZE
    w = torch.arange(n * 12, dtype=torch.float32).view(n, 3, 4)
    h = torch.tensor(
        [
            [5.0, 1.0, 0.0, 0.0],
            [1.0, 4.0, 0.0, 0.0],
            [0.0, 0.0, 2.0, 0.0],
            [0.0, 0.0, 0.0, 3.0],
        ]
    ).repeat(n, 1, 1)
    flags = torch.zeros(n, dtype=torch.bool)
    return w, h, flags


def test_explicit_opt_in():
    assert not GPTQModifier().reuse_identical_hessians
    assert GPTQModifier(reuse_identical_hessians=True).reuse_identical_hessians


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float64])
def test_reject_non_fp32_before_factorization(dtype, monkeypatch):
    w, h, f = _inputs()
    h = h.to(dtype)
    before = h.clone()
    monkeypatch.setattr(helpers, "factorize_hessian", pytest.fail)
    assert not helpers._try_reuse_identical_hessians(w, h, 0.01, f)
    assert torch.equal(h, before)
    assert not f.any()


def test_reuse_identical():
    w, h, f = _inputs()
    original = w.clone()
    expected = helpers.factorize_hessian(w.clone(), h.clone(), 0.01, f.clone())
    assert helpers._try_reuse_identical_hessians(w, h, 0.01, f)
    assert torch.equal(h.view(torch.int32), expected.view(torch.int32))
    assert torch.equal(w, original) and not f.any()


@pytest.mark.parametrize(
    "case", ["bit", "zero", "nan", "dead", "empty", "indef", "flag", "small", "strided"]
)
def test_reject_before_reuse(case):
    w, h, f = _inputs()
    if case == "bit":
        h.view(torch.int32)[-1, -1, -1] ^= 1
    elif case == "zero":
        h[-1, 0, 2] = -0.0
    elif case == "nan":
        h[:, 0, 0] = float("nan")
    elif case == "dead":
        h[:, 2, 2] = 0
    elif case == "empty":
        h.zero_()
    elif case == "indef":
        h[:, 2, 2] = -10
    elif case == "flag":
        f[-1] = True
    elif case == "small":
        w, h, f = w[:-1], h[:-1], f[:-1]
    elif case == "strided":
        h = h.transpose(1, 2)
    expected = (w.clone(), h.view(torch.int32).clone(), f.clone())
    assert not helpers._try_reuse_identical_hessians(w, h, 0.01, f)
    assert torch.equal(w, expected[0])
    assert torch.equal(h.view(torch.int32), expected[1])
    assert torch.equal(f, expected[2])


@pytest.mark.parametrize("error", ["differing", "nonfinite", "exception"])
def test_restore_partial_failure(monkeypatch, error):
    w, h, f = _inputs()
    pristine = h.clone()

    def fail(weights, hessians, damp, flags):
        assert len(hessians) == helpers.MIN_BATCHED_CHOLESKY_SIZE
        hessians.zero_()
        if error == "exception":
            raise RuntimeError("test failure")
        if error == "nonfinite":
            hessians.fill_(float("inf"))
        else:
            hessians[-1, 0, 0] = 1

    monkeypatch.setattr(helpers, "factorize_hessian", fail)
    if error == "exception":
        with pytest.raises(RuntimeError, match="test failure"):
            helpers._try_reuse_identical_hessians(w, h, 0.01, f)
    else:
        assert not helpers._try_reuse_identical_hessians(w, h, 0.01, f)
    assert torch.equal(pristine, h)
    assert not f.any()
