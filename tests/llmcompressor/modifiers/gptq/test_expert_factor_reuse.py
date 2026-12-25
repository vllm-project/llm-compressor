# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
from compressed_tensors.offload import offload_module
from compressed_tensors.offload.cache.cpu import CPUCache
from compressed_tensors.quantization import QuantizationArgs, QuantizationScheme

from llmcompressor.modifiers.gptq import GPTQModifier, helpers


def make_expert_projections():
    modules = [torch.nn.Linear(8, 4, bias=False) for _ in range(6)]
    names = [
        f"model.layers.0.mlp.experts.{expert}.{projection}_proj"
        for expert in range(3)
        for projection in ("gate", "up")
    ]
    for index, module in enumerate(modules):
        module.quantization_scheme = QuantizationScheme(
            targets=["Linear"],
            weights=QuantizationArgs(
                num_bits=8 if index == 5 else 4,
                strategy="group",
                group_size=4,
            ),
        )
    return modules, dict(zip(modules, names, strict=True))


def test_solver_rank_assignment_keeps_compatible_expert_pairs():
    modules, names = make_expert_projections()
    modifier = GPTQModifier()
    modifier._module_names = names
    modifier._hessians = {module: torch.empty(8, 8) for module in modules}

    _, _, baseline = modifier._assign_solver_ranks(world_size=2)
    assert baseline[modules[0]] != baseline[modules[1]]

    modifier.reuse_expert_hessian_factor = True
    ordered, bins, owners = modifier._assign_solver_ranks(world_size=2)

    assert owners[modules[0]] == owners[modules[1]]
    assert owners[modules[2]] == owners[modules[3]]
    assert owners[modules[4]] != owners[modules[5]]
    assert sorted(map(len, bins)) == [3, 3]
    assert set(ordered) == set(modules) == set(owners)

    modifier.batched_quantization = 1
    assert modifier._assign_solver_ranks(world_size=2)[2] == baseline


def test_expert_pairs_do_not_cross_odd_batch_boundary():
    modules, names = make_expert_projections()
    batches = helpers.assign_batches(modules, 3, 128, module_names=names)
    batch_by_module = {
        module: idx for idx, batch in enumerate(batches) for module in batch
    }

    assert all(len(batch) <= 3 for batch in batches)
    assert batch_by_module[modules[0]] == batch_by_module[modules[1]]
    assert batch_by_module[modules[2]] == batch_by_module[modules[3]]
    assert batch_by_module[modules[4]] != batch_by_module[modules[5]]
    assert set(batch_by_module) == set(modules)


def test_batch_assignment_does_not_onload_offloaded_expert_weights(monkeypatch):
    modules, names = make_expert_projections()
    expected = helpers.assign_batches(modules, 3, 128, module_names=names)
    for module in modules:
        offload_module(module, onload_device=torch.device("meta"), offload_device="cpu")

    onload = CPUCache.onload
    calls = []

    def record(cache, tensor):
        calls.append(tensor)
        return onload(cache, tensor)

    monkeypatch.setattr(CPUCache, "onload", record)
    assert helpers.assign_batches(modules, 3, 128, module_names=names) == expected
    assert len(calls) == 0
    assert modules[0].weight.is_meta
    assert len(calls) == 1


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("include_equal", [True, False], ids=["mixed", "all-unequal"])
def test_factor_reuse_keeps_unequal_hessians_separate(
    device, include_equal, monkeypatch
):
    device_module = getattr(torch, device)
    if device != "cpu" and not device_module.is_available():
        pytest.skip(f"{device} is unavailable")

    size = helpers.MIN_BATCHED_CHOLESKY_SIZE + 4
    hessians = torch.diag(torch.arange(1, 9, dtype=torch.float, device=device))
    hessians = hessians.expand(size, -1, -1).clone()
    hessians[:2, 0, 0] = 0  # identical, including one dead column
    hessians[3, 0, 0] = 4  # unequal gate/up Hessians
    hessians[4:6, 0, 0] = -1  # identical, but both must use RTN
    weights = torch.arange(size * 4 * 8, dtype=torch.float, device=device)
    weights = weights.reshape(size, 4, 8)
    reference_weights = weights.clone()
    fallback = torch.zeros(size, dtype=torch.bool, device=device)
    reference_fallback = fallback.clone()
    reference = helpers.factorize_hessian(
        reference_weights, hessians.clone(), 0.0, reference_fallback
    )

    factorize_batch = helpers._factorize_hessian_batch
    factored_sizes = []

    def record_batch(batch, damping, used_rtn):
        factored_sizes.append(len(batch))
        return factorize_batch(batch, damping, used_rtn)

    monkeypatch.setattr(helpers, "_factorize_hessian_batch", record_batch)
    pairs = [(0, 1), (2, 3), (4, 5)] if include_equal else [(2, 3)]
    result = helpers.factorize_hessian(weights, hessians, 0.0, fallback, pairs)

    assert factored_sizes == [size - 2 if include_equal else size]
    assert not torch.equal(result[2], result[3])
    assert fallback.nonzero(as_tuple=True)[0].tolist() == [4, 5]
    torch.testing.assert_close(result, reference, atol=0, rtol=0)
    torch.testing.assert_close(weights, reference_weights, atol=0, rtol=0)
    assert torch.equal(fallback, reference_fallback)
