"""
GPTQ under DDP when token masking leaves a module without calibration tokens. All
ranks must decide before the Hessian reduce: a rank that skips the check waits in
the qparam broadcast for the rank that raised. The ranks are CPU processes over
gloo with a short process group timeout, so a waiting rank fails the test instead
of hanging it.
"""

import datetime
from functools import partial

import pytest
import torch
import torch.distributed as dist

from llmcompressor.core import State, active_session, reset_session
from llmcompressor.modifiers.gptq import GPTQModifier
from llmcompressor.modifiers.gptq import base as gptq_base
from llmcompressor.utils.dist import broadcast_qparams_and_cleanup
from tests.testing_utils import torchrun

HIDDEN = 128
TIMEOUT = datetime.timedelta(seconds=20)


def _rank_batch(rank: int) -> torch.Tensor:
    return torch.randn(2, 8, HIDDEN, generator=torch.Generator().manual_seed(rank))


@torch.no_grad()
def _quantize(num_layers, batches, masks):
    """
    Calibrate W4A16 GPTQ on `num_layers` Linear layers with one forward per batch,
    then compress them as at the end of a sequential subgraph
    """
    reset_session()
    torch.manual_seed(0)
    model = torch.nn.Sequential(
        *(torch.nn.Linear(HIDDEN, HIDDEN) for _ in range(num_layers))
    )
    modifier = GPTQModifier(targets="Linear", scheme="W4A16")
    state = State(model=model)
    modifier.on_initialize(state)
    modifier.on_calibration_start(state, None)

    active_session().state.loss_masks = masks
    for batch_idx, batch in enumerate(batches):
        active_session().state.current_batch_idx = batch_idx
        model(batch)

    modifier.on_sequential_epoch_end(state, None, dict(model.named_modules()))
    return model


def _broadcast_cpu_modules(monkeypatch):
    # CPU modules skip the qparam broadcast by default; broadcast them as GPU
    # modules are, so that every rank waits for the owner of each module
    monkeypatch.setattr(
        gptq_base,
        "broadcast_qparams_and_cleanup",
        partial(broadcast_qparams_and_cleanup, skip_cpu=False),
    )


@pytest.mark.unit
@torchrun(world_size=2, init_dist=False)
def test_fully_masked_module_raises_on_every_rank():
    """
    One Linear on two ranks with every token masked: rank 0 owns the module and
    rank 1 owns none. Both ranks raise, instead of rank 1 waiting in the broadcast
    """
    dist.init_process_group(backend="gloo", init_method="env://", timeout=TIMEOUT)
    try:
        batch = _rank_batch(dist.get_rank())
        mask = torch.zeros(2, 8, dtype=torch.long)
        with pytest.MonkeyPatch.context() as monkeypatch:
            _broadcast_cpu_modules(monkeypatch)
            with pytest.raises(
                ValueError, match=r"left 1 module\(s\) without calibration tokens: 0\."
            ):
                _quantize(1, [batch], [mask])
    finally:
        reset_session()
        dist.destroy_process_group()


@pytest.mark.unit
@torchrun(world_size=2, init_dist=False)
def test_fully_masked_rank_matches_single_process():
    """
    Rank 0 masks all of its tokens and rank 1 none. No rank raises, and both ranks
    end with the weights and qparams of one process calibrating on both batches
    """
    batches = [_rank_batch(0), _rank_batch(1)]
    masks = [torch.zeros(2, 8, dtype=torch.long), torch.ones(2, 8, dtype=torch.long)]
    try:
        # no process group yet, so this takes the single-process path
        expected = _quantize(2, batches, masks)
    finally:
        reset_session()

    dist.init_process_group(backend="gloo", init_method="env://", timeout=TIMEOUT)
    try:
        rank = dist.get_rank()
        with pytest.MonkeyPatch.context() as monkeypatch:
            _broadcast_cpu_modules(monkeypatch)
            model = _quantize(2, [batches[rank]], [masks[rank]])

        for layer, expected_layer in zip(model, expected):
            for name in ("weight", "weight_scale", "weight_zero_point"):
                assert torch.equal(
                    getattr(layer, name), getattr(expected_layer, name)
                ), name
        dist.barrier()
    finally:
        reset_session()
        dist.destroy_process_group()
