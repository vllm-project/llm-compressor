"""Exercise the GPTQ weight observer with real Gloo collectives on CPU."""

from datetime import timedelta
from functools import partial
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from compressed_tensors.quantization import QuantizationArgs, QuantizationScheme

from llmcompressor.modifiers.gptq import GPTQModifier, base
from llmcompressor.modifiers.quantization.calibration import initialize_observer
from llmcompressor.observers.fusion import FusionHandler
from llmcompressor.observers.imatrix import IMatrixMSEObserver


def _projection(width=16, observer="imatrix_mse", strategy="group"):
    layer = torch.nn.Linear(width, 8, bias=False)
    args = QuantizationArgs(
        num_bits=4,
        symmetric=True,
        strategy=strategy,
        group_size=8 if strategy == "group" else None,
        observer=observer,
        observer_kwargs={"grid": 4} if observer == "imatrix_mse" else {},
    )
    layer.quantization_scheme = QuantizationScheme(targets=["Linear"], weights=args)
    initialize_observer(layer, "weight")
    shape = (8, width // 8 if strategy == "group" else 1)
    layer.register_buffer("weight_scale", torch.empty(shape))
    layer.register_buffer("weight_zero_point", torch.empty(shape, dtype=args.zp_dtype))
    return layer


@torch.no_grad()
def _run(rank, widths, reference):
    torch.manual_seed(13)
    modifier = GPTQModifier(block_size=8)
    layers = [_projection(w) for w in widths]
    modules = {f"experts.{i}": m for i, m in enumerate(layers)}
    modifier._module_names = {m: name for name, m in modules.items()}
    calls = []

    def record(i, obs, _inputs):
        calls.append((i, obs._imatrix_count.item(), obs._imatrix_sum.clone()))

    for i, m in enumerate(layers):
        m.weight_observer.register_forward_pre_hook(partial(record, i))
        # All samples for the first projection come from the non-solver.
        remote = 1 if len(widths) == 1 else 0
        n = (32 if rank == remote else 0, 20 + rank, 0)[i]
        x = torch.randn(n, m.in_features) + rank
        m(x)
        modifier.calibrate_module(m, (x,), None)

    # CPU replicas in this test have separate storage. Exercise the actual
    # broadcasts instead of the optimization for shared CPU offload.
    broadcast = partial(base.broadcast_qparams_and_cleanup, skip_cpu=False)
    with (
        patch.object(base, "broadcast_qparams_and_cleanup", broadcast),
        patch.object(torch.accelerator, "is_available", return_value=False),
        patch.object(dist, "all_reduce", wraps=dist.all_reduce) as sync,
        patch.object(dist, "reduce", wraps=dist.reduce) as reduce,
        patch.object(dist, "broadcast", wraps=dist.broadcast) as send,
    ):
        if reference:
            modifier.sync_obs_act_stats(layers)
            base.observe(layers, base_name="weight")
            modifier.compress_modules()
        else:
            modifier.on_sequential_epoch_end(None, None, modules)

    # Two activation statistics and a Hessian/token pair per projection.
    assert sync.call_count == reduce.call_count == 2 * len(layers)
    owners = [0] if len(widths) == 1 else [0, 1, 1]  # widest first
    assert [c.kwargs["dst"] for c in reduce.call_args_list] == [
        owner for owner in owners for _ in range(2)
    ]
    assert [c.kwargs["src"] for c in send.call_args_list] == [
        owner for owner in owners for _ in range(3)
    ]
    assert modifier._num_compressed_modules == owners.count(rank)
    for m in layers:
        assert not hasattr(m.weight_observer, "_imatrix_sum")
        assert not hasattr(m.weight_observer, "_imatrix_count")
    assert not modifier._num_tokens and not modifier._hessians
    fallback = ["experts.2"] if rank == 1 and len(widths) == 3 else []
    assert modifier._rtn_fallback_module_names == fallback
    values = [
        getattr(m, key).clone()
        for m in layers
        for key in ("weight", "weight_scale", "weight_zero_point")
    ]
    return calls, values


def _worker(rank, rendezvous, widths):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        world_size=2,
        rank=rank,
        timeout=timedelta(seconds=45),
    )
    try:
        baseline, expected = _run(rank, widths, reference=True)
        observed, actual = _run(rank, widths, reference=False)
        counts = [(0, 32), (1, 41), (2, 0)][: len(widths)]
        assert [(i, count) for i, count, _ in baseline] == counts
        # The wide projection goes to rank 0. Both small ones, including
        # the globally empty projection, go to rank 1. With only one
        # projection, rank 1 must still participate in all collectives.
        owners = (0,) if len(widths) == 1 else (1, 0, 1)
        assert [i for i, _, _ in observed] == [
            i for i, owner in enumerate(owners) if rank == owner
        ]
        for i, count, sums in observed:
            assert count == baseline[i][1]
            assert torch.equal(sums, baseline[i][2])
        for lhs, rhs in zip(expected, actual, strict=True):
            assert torch.equal(lhs, rhs)
            replicas = [torch.empty_like(rhs) for _ in range(2)]
            dist.all_gather(replicas, rhs)
            assert torch.equal(*replicas)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
@pytest.mark.parametrize("widths", [(16, 32, 16), (16,)])
def test_distributed_weight_observation(tmp_path, widths):
    torch.multiprocessing.spawn(
        _worker, args=((tmp_path / "init").as_uri(), widths), nprocs=2
    )


def test_observe_fallbacks():
    class CustomObserver(IMatrixMSEObserver):
        pass

    eligible, strict, custom, unassigned = [_projection() for _ in range(4)]
    fused = [_projection(), _projection()]
    FusionHandler.fuse((m.weight_observer, m) for m in fused)
    strict.weight_observer.strict = True
    custom.weight_observer = CustomObserver(
        "weight", custom.quantization_scheme.weights
    )
    modules = [
        eligible,
        *fused,
        strict,
        custom,
        _projection(strategy="channel"),
        _projection(observer="memoryless_mse"),
        _projection(observer="memoryless_minmax"),
        unassigned,
    ]
    modifier = GPTQModifier()
    # Exclude the last layer from the assignment to simulate a missing hook.
    owners = dict.fromkeys(modules[:-1], 1)
    with (
        patch.object(base, "is_distributed", return_value=True),
        patch.object(base.dist, "get_rank", return_value=0),
        patch.object(base.dist, "get_world_size", return_value=2),
        patch.object(base, "greedy_bin_packing", return_value=([], [[], []], owners)),
        patch.object(base, "broadcast_qparams_and_cleanup"),
        patch.object(base, "observe") as observe,
    ):
        modifier.compress_modules(modules)
        observe.assert_called_once_with(modules[1:], base_name="weight")


def test_single_rank_observes_all():
    layer = _projection()
    with (
        patch.object(base, "is_distributed", return_value=False),
        patch.object(base, "observe") as observe,
    ):
        GPTQModifier().compress_modules([layer])
        observe.assert_called_once_with([layer], base_name="weight")
