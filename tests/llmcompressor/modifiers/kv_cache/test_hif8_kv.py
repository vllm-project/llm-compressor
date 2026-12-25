"""Unit tests for Hif8KVScaleModifier.

The toy module mirrors the names of a sparse MLA decoder layer, which is what
the modifier relies on.
"""

from unittest.mock import patch

import pytest
import torch
from torch import nn

from llmcompressor.core import Event, EventType, State
from llmcompressor.modifiers import ModifierFactory
from llmcompressor.modifiers.kv_cache import Hif8KVScaleModifier
from llmcompressor.modifiers.kv_cache.hif8.base import HIF8_MAX
from llmcompressor.modifiers.quantization import QuantizationModifier
from llmcompressor.pipelines import CalibrationPipeline, SequentialPipeline

HIDDEN = 8
KV_RANK = 4
Q_RANK = 6
ROPE = 2
PREFIX = "model.layers.0.self_attn"


class _ToyAttention(nn.Module):
    """The sparse MLA projections and their RMSNorms.

    The norm class is a parameter so that both a plain ``Identity`` (dims are
    then inferred from ``kv_lora_rank`` and ``q_a_proj``) and a real norm with
    ``normalized_shape`` are covered.
    """

    def __init__(self, norm_cls=nn.Identity):
        super().__init__()
        self.kv_lora_rank = KV_RANK
        self.q_a_proj = nn.Linear(HIDDEN, Q_RANK)
        self.q_a_layernorm = norm_cls(Q_RANK)
        self.kv_a_proj_with_mqa = nn.Linear(HIDDEN, KV_RANK + ROPE)
        self.kv_a_layernorm = norm_cls(KV_RANK)

    def latents(self, hidden):
        """The two tensors that are HiF8 quantized: the normed Q and NoPE KV latents."""
        q = self.q_a_layernorm(self.q_a_proj(hidden))
        kv = self.kv_a_layernorm(self.kv_a_proj_with_mqa(hidden)[..., :KV_RANK])
        return q, kv


def _model(norm_cls=nn.Identity):
    model = nn.Module()
    model.model = nn.Module()
    model.model.layers = nn.ModuleList([nn.Module()])
    model.model.layers[0].self_attn = _ToyAttention(norm_cls)
    return model


def _calibrate(model, modifier):
    state = State(model=model)
    assert modifier.on_initialize(state) is True
    modifier.on_calibration_start(state, None)
    with torch.no_grad():
        attention = model.model.layers[0].self_attn
        # A later batch with a larger magnitude must raise the running absmax.
        first = attention.latents(torch.randn(2, 5, HIDDEN))
        second = attention.latents(torch.randn(2, 5, HIDDEN) * 5)
    modifier.on_calibration_end(state, None)
    return first, second


@pytest.mark.unit
@pytest.mark.parametrize("norm_cls", [nn.Identity, nn.RMSNorm])
def test_modifier_collects_scales_and_writes_buffers(norm_cls):
    torch.manual_seed(0)
    model = _model(norm_cls)
    attention = model.model.layers[0].self_attn
    modifier = Hif8KVScaleModifier()

    first, second = _calibrate(model, modifier)

    for name, (a, b) in (
        ("fa_q", (first[0], second[0])),
        ("fa_k", (first[1], second[1])),
    ):
        expected = torch.maximum(a.abs().amax(), b.abs().amax()) / HIF8_MAX
        scale = getattr(attention, name).scale
        assert scale.dtype == torch.float32 and scale.shape == (1,)
        torch.testing.assert_close(scale, expected.reshape(1))
    # The hooks are gone once calibration ends, so later forwards change nothing.
    assert not modifier._hooks
    attention.latents(torch.randn(2, 5, HIDDEN) * 100)
    torch.testing.assert_close(attention.fa_k.scale, getattr(attention, "fa_k").scale)


@pytest.mark.unit
def test_latent_dims_can_be_overridden():
    torch.manual_seed(0)
    model = _model()
    attention = model.model.layers[0].self_attn
    modifier = Hif8KVScaleModifier(kv_latent_dim=3, q_latent_dim=5)

    first, second = _calibrate(model, modifier)

    # Only the leading channels of each latent contribute to the scale.
    for name, (a, b), dim in (
        ("fa_q", (first[0], second[0]), 5),
        ("fa_k", (first[1], second[1]), 3),
    ):
        expected = torch.maximum(a[..., :dim].abs().amax(), b[..., :dim].abs().amax())
        torch.testing.assert_close(
            getattr(attention, name).scale, (expected / HIF8_MAX).reshape(1)
        )


@pytest.mark.unit
def test_modifier_without_sparse_mla_layers_is_a_no_op():
    modifier = Hif8KVScaleModifier()
    state = State(model=nn.Linear(4, 4))

    # Initialized through the lifecycle, as `oneshot` does. The modifier must
    # report itself initialized: the lifecycle forwards every event to every
    # modifier of the recipe and raises for an uninitialized one.
    modifier.initialize(state)
    assert modifier.initialized_
    modifier.update_event(state, Event(EventType.CALIBRATION_START))
    modifier.update_event(state, Event(EventType.CALIBRATION_END))

    assert not modifier._hooks
    assert not dict(state.model.named_buffers())


@pytest.mark.unit
def test_attention_module_can_be_the_model_itself():
    modifier = Hif8KVScaleModifier()
    state = State(model=_ToyAttention())

    assert modifier.on_initialize(state) is True
    assert sorted(latent.kind for latent in modifier._latents) == ["k", "q"]


@pytest.mark.unit
def test_scales_are_recomputed_on_an_already_scaled_model():
    torch.manual_seed(0)
    model = _model()
    attention = model.model.layers[0].self_attn
    for name in ("fa_q", "fa_k"):
        holder = nn.Module()
        holder.register_buffer("scale", torch.full((1,), -1.0))
        attention.add_module(name, holder)
    modifier = Hif8KVScaleModifier()

    _calibrate(model, modifier)

    for name in ("fa_q", "fa_k"):
        assert getattr(attention, name).scale.item() > 0


@pytest.mark.unit
@patch("llmcompressor.modifiers.kv_cache.hif8.base.dist")
@patch("llmcompressor.modifiers.kv_cache.hif8.base.is_distributed", return_value=True)
def test_absmax_is_reduced_across_ranks_when_calibration_ends(
    is_distributed, mock_dist
):
    """Each rank sees a shard of the data, so the saved scale needs every absmax."""
    torch.manual_seed(0)
    modifier = Hif8KVScaleModifier()

    _calibrate(_model(), modifier)

    # One all-reduce with MAX per latent: the q and k latents of the one layer.
    calls = mock_dist.all_reduce.call_args_list
    assert len(calls) == 2
    assert all(call.kwargs["op"] == mock_dist.ReduceOp.MAX for call in calls)


@pytest.mark.unit
@patch("llmcompressor.modifiers.kv_cache.hif8.base.dist")
@patch("llmcompressor.modifiers.kv_cache.hif8.base.is_distributed", return_value=False)
def test_absmax_is_not_reduced_in_a_single_process_run(is_distributed, mock_dist):
    torch.manual_seed(0)
    modifier = Hif8KVScaleModifier()

    _calibrate(_model(), modifier)

    assert not mock_dist.all_reduce.called


@pytest.mark.unit
def test_modifier_is_resolved_by_the_factory():
    ModifierFactory.refresh()
    modifier = ModifierFactory.create(
        "Hif8KVScaleModifier", allow_registered=True, allow_experimental=True
    )
    assert isinstance(modifier, Hif8KVScaleModifier)


@pytest.mark.unit
def test_recipe_with_the_modifier_infers_a_calibrating_pipeline():
    # The scales need calibration forwards, so a recipe containing the modifier
    # must not fall back to the data-free pipeline when no pipeline is requested.
    recipe = [Hif8KVScaleModifier(), QuantizationModifier(scheme="FP8_DYNAMIC")]
    assert isinstance(CalibrationPipeline.from_modifiers(recipe), SequentialPipeline)
