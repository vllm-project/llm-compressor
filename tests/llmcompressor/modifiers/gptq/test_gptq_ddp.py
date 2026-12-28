"""
Multi-GPU regression test for distributed GPTQ.

Drives ``GPTQModifier`` directly (without ``oneshot``) so the distributed
compression path is exercised in isolation. Without the source fix, the owning
rank writes back a mis-shaped ``weight_global_scale``, leaving ranks disagreeing
on its shape/dtype and hanging the collectives that broadcast/save it. The
process group uses a low timeout so any residual deadlock fails fast.
"""

import datetime
import os

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
from compressed_tensors.offload import set_onload_device
from compressed_tensors.quantization import QuantizationArgs, QuantizationScheme

from llmcompressor.core import State
from llmcompressor.modifiers.gptq import GPTQModifier
from llmcompressor.modifiers.gptq.base import _GPTQ_Q_PARAMS
from tests.testing_utils import requires_gpu, torchrun

HIDDEN = 64


class _ToyModel(nn.Module):
    def __init__(self, hidden=HIDDEN, num_layers=4):
        super().__init__()
        self.layers = nn.ModuleList(
            nn.Linear(hidden, hidden, bias=False) for _ in range(num_layers)
        )

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


@pytest.mark.multi_gpu
@requires_gpu(2)
@torchrun(world_size=2)
def test_gptq_distributed_global_scale_writeback():
    # blocking wait so a stuck collective raises on timeout instead of hanging
    os.environ["TORCH_NCCL_BLOCKING_WAIT"] = "1"
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.accelerator.set_device_index(local_rank)
    dist.init_process_group("nccl", timeout=datetime.timedelta(seconds=60))
    device = torch.device(f"cuda:{local_rank}")

    torch.manual_seed(0)
    model = _ToyModel()
    set_onload_device(model, device)  # CPU offload, GPU onload

    # tensor_group float weights are the case that produces weight_global_scale
    scheme = QuantizationScheme(
        targets=["Linear"],
        weights=QuantizationArgs(
            num_bits=4,
            type="float",
            symmetric=True,
            strategy="tensor_group",
            group_size=16,
        ),
    )
    modifier = GPTQModifier(config_groups={"group_0": scheme}, block_size=16)

    state = State(model=model)
    modifier.on_initialize(state)
    modifier.on_calibration_start(state, None)

    torch.manual_seed(100 + dist.get_rank())  # different calibration data per rank
    modules = {name: m for name, m in model.named_modules() if isinstance(m, nn.Linear)}
    for _ in range(4):
        model(torch.randn(2, 8, HIDDEN, device=device))

    modifier.on_sequential_epoch_end(state, None, modules)

    # weight_global_scale must be consistently shaped across ranks, asserted
    # before any collective so a regression fails fast rather than deadlocking
    for module in modules.values():
        assert torch.all(module.weight_scale > 0), "weight_scale must be positive"
        assert module.weight_global_scale.shape == torch.Size([1])
        assert module.weight_global_scale.dtype == torch.float32
        assert torch.all(
            module.weight_global_scale > 0
        ), "weight_global_scale must be positive"

    # Every GPTQ parameter broadcast from the owning rank must match on all ranks.
    world_size = dist.get_world_size()
    qparam_names = [*_GPTQ_Q_PARAMS]
    if "weight_global_scale" not in qparam_names:
        # Keep this regression check independent of the production broadcast list.
        qparam_names.append("weight_global_scale")
    for module in modules.values():
        for qparam_name in qparam_names:
            qparam = getattr(module, qparam_name).detach().to(device=device)
            gathered_qparams = [torch.empty_like(qparam) for _ in range(world_size)]
            dist.all_gather(gathered_qparams, qparam)
            assert all(
                torch.equal(gathered_qparams[0], other)
                for other in gathered_qparams[1:]
            ), f"{qparam_name} differs across ranks"

    dist.destroy_process_group()


@pytest.mark.parametrize("rank", [0, 1])
def test_reduce_packs_gptq_token_counts_by_owner_and_dtype(rank, monkeypatch):
    from llmcompressor.modifiers.gptq import base

    modifier = GPTQModifier()
    modules = [nn.Linear(4, 4, bias=False) for _ in range(5)]
    owners = dict(zip(modules, (1, 0, 1, 0, 0), strict=True))
    modifier._hessians = {
        module: torch.full((4, 4), float(index + 1))
        for index, module in enumerate(modules)
    }
    # Masking can leave a module with no tokens on one or both ranks.
    local_counts = (0, 2, 3, 0, 5)
    modifier._num_tokens = {
        module: torch.tensor(
            local_counts[index], dtype=torch.float64 if index == 4 else torch.float32
        )
        for index, module in enumerate(modules)
    }
    calls = []

    def reduce(tensor, *, op, dst, async_op):
        assert op == dist.ReduceOp.SUM
        assert async_op
        calls.append((dst, tensor, tensor.clone()))
        return tensor

    def wait_for_comms(pending):
        assert len(pending) == 8
        for owner, tensor, _ in calls[:5]:
            if owner == rank:
                tensor.mul_(2)
        peer_counts = ([4, 2], [0, 0], [3])
        for (owner, tensor, _), peer in zip(calls[5:], peer_counts, strict=True):
            if owner == rank:
                tensor.add_(tensor.new_tensor(peer))

    monkeypatch.setattr(base.dist, "get_rank", lambda: rank)
    monkeypatch.setattr(base.dist, "reduce", reduce)
    monkeypatch.setattr(base, "wait_for_comms", wait_for_comms)

    modifier._reduce_hessian_to_target_rank(modules, owners)

    assert [(owner, tensor.shape) for owner, tensor, _ in calls[:5]] == [
        (owners[module], torch.Size([4, 4])) for module in modules
    ]
    assert [(owner, value.tolist(), value.dtype) for owner, _, value in calls[5:]] == [
        (1, [0.0, 3.0], torch.float32),
        (0, [2.0, 0.0], torch.float32),
        (0, [5.0], torch.float64),
    ]
    local = {module for module in modules if owners[module] == rank}
    assert set(modifier._hessians) == set(modifier._num_tokens) == local
    expected_counts = (4, 2, 5, 0, 8)
    for index, module in enumerate(modules):
        if module in local:
            expected = float(2 * (index + 1))
            count = modifier._num_tokens[module]
            assert count.ndim == 0
            assert count.dtype == (torch.float64 if index == 4 else torch.float32)
            assert count.item() == expected_counts[index]
            assert torch.equal(modifier._hessians[module], torch.full((4, 4), expected))
