"""Tests for the scaled MXFP4 min/max observer."""

import pytest
import torch
from compressed_tensors.quantization import preset_name_to_scheme
from compressed_tensors.quantization.quant_args import QuantizationArgs
from compressed_tensors.registry import standardize_lookup_name

from llmcompressor.observers import Observer
from llmcompressor.observers.min_max import MXFP4CeilXObserver


def _mxfp4_args(observer: str, **overrides) -> QuantizationArgs:
    kwargs = dict(
        num_bits=4,
        type="float",
        symmetric=True,
        strategy="group",
        group_size=32,
        scale_dtype=torch.uint8,
        observer=observer,
    )
    kwargs.update(overrides)
    return QuantizationArgs(**kwargs)


def test_registered_as_mxfp4_ceil_x():
    args = _mxfp4_args(observer="mxfp4_ceil_x")
    obs = Observer.load_from_registry("mxfp4_ceil_x", base_name="weight", args=args)

    assert isinstance(obs, MXFP4CeilXObserver)
    assert standardize_lookup_name("mxfp4_ceil_x") in Observer.registered_names()


def test_default_scale_matches_minmax_on_scaled_weights():
    weight = torch.randn(16, 64)
    factor = 7 / 7.25
    args = _mxfp4_args(observer="mxfp4_ceil_x")
    obs = Observer.load_from_registry("mxfp4_ceil_x", base_name="weight", args=args)
    actual = obs(weight).get_qparams()

    minmax_args = args.model_copy(update={"observer": "memoryless_minmax"})
    minmax = Observer.load_from_registry(
        "memoryless_minmax", base_name="weight", args=minmax_args
    )
    expected = minmax(weight * factor).get_qparams()

    assert torch.equal(actual["scale"], expected["scale"])
    assert torch.equal(actual["zero_point"], expected["zero_point"])


def test_scale_factor_can_be_overridden():
    weight = torch.arange(-64, 64, dtype=torch.float32).reshape(4, 32)
    args = _mxfp4_args(observer="mxfp4_ceil_x", observer_kwargs={"scale_factor": 0.5})
    obs = Observer.load_from_registry("mxfp4_ceil_x", base_name="weight", args=args)
    obs(weight)

    assert torch.equal(obs.min_vals, weight.amin(dim=-1, keepdim=True) * 0.5)
    assert torch.equal(obs.max_vals, weight.amax(dim=-1, keepdim=True) * 0.5)


@pytest.mark.parametrize("scale_factor", [0.0, -0.5, float("inf"), float("nan")])
def test_scale_factor_must_be_positive(scale_factor):
    args = _mxfp4_args(
        observer="mxfp4_ceil_x",
        observer_kwargs={"scale_factor": scale_factor},
    )
    with pytest.raises(ValueError, match="scale_factor must be finite and positive"):
        Observer.load_from_registry("mxfp4_ceil_x", base_name="weight", args=args)


def test_mxfp4a16_preset_produces_valid_qparams():
    args = preset_name_to_scheme("MXFP4A16", ["Linear"]).weights
    args = args.model_copy(update={"observer": "mxfp4_ceil_x"})
    module = torch.nn.Linear(64, 32)
    obs = Observer.load_from_registry("mxfp4_ceil_x", base_name="weight", args=args)
    qparams = obs(module.weight).get_qparams()

    assert torch.isfinite(qparams["scale"]).all()
    assert (qparams["scale"] > 0).all()
    assert torch.equal(qparams["zero_point"], torch.zeros_like(qparams["zero_point"]))
    assert qparams["global_scale"] is None
