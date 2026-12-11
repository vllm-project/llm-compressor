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


class _ToyExperts(nn.Module):
    def __init__(self, hidden=HIDDEN, num_experts=3):
        super().__init__()
        self.experts = nn.ModuleList(
            nn.Linear(hidden, hidden, bias=False) for _ in range(num_experts)
        )

    def forward(self, x, routed):
        return sum(self.experts[index](x) for index in routed)


def _check_unobserved_modules(device):
    """Each rank routes tokens to a different expert, and no rank routes any token
    to the last expert. Every expert must be quantized, and only the last expert
    may be reported as having received no calibration tokens."""
    rank = dist.get_rank()
    torch.manual_seed(0)
    model = _ToyExperts().to(device)
    scheme = QuantizationScheme(
        targets=["Linear"],
        weights=QuantizationArgs(
            num_bits=4, type="int", symmetric=True, strategy="group", group_size=16
        ),
    )
    modifier = GPTQModifier(config_groups={"group_0": scheme}, block_size=16)

    state = State(model=model)
    modifier.on_initialize(state)
    modifier.on_calibration_start(state, None)

    torch.manual_seed(100 + rank)
    for _ in range(4):
        model(torch.randn(2, 8, HIDDEN, device=device), routed=[rank])

    modules = {name: m for name, m in model.named_modules() if isinstance(m, nn.Linear)}
    modifier.on_sequential_epoch_end(state, None, modules)

    unobserved = [None] * dist.get_world_size()
    dist.all_gather_object(unobserved, list(modifier._unobserved_module_names))
    assert sorted(sum(unobserved, [])) == ["experts.2"]

    # the owning rank always holds the quantized parameters
    for name, module in modules.items():
        quantized = torch.all(module.weight_scale > 0).to(
            device=device, dtype=torch.int
        )
        dist.all_reduce(quantized, op=dist.ReduceOp.MAX)
        assert quantized.item() == 1, f"{name} was not quantized on any rank"


@pytest.mark.multi_gpu
@requires_gpu(2)
@torchrun(world_size=2)
def test_gptq_distributed_unobserved_modules():
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.accelerator.set_device_index(local_rank)
    dist.init_process_group("nccl", timeout=datetime.timedelta(seconds=60))
    _check_unobserved_modules(torch.device(f"cuda:{local_rank}"))
    dist.destroy_process_group()
