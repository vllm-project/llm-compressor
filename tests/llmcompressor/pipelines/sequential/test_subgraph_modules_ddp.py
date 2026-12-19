"""
Distributed modifiers such as GPTQ split the modules of a subgraph across ranks
by iterating `Subgraph.submodule_dict`, so every rank must see the same names in
the same order. Each torchrun rank is its own process with its own string hash
seed, so an order that depended on set or hash iteration would differ here.
"""

from contextlib import contextmanager
from datetime import timedelta
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from transformers import LlamaConfig, LlamaForCausalLM

from llmcompressor.args.dataset_arguments import DatasetArguments
from llmcompressor.modeling.restructures.offload import subgraph_offload_modules
from llmcompressor.pipelines.sequential.helpers import trace_subgraphs
from tests.testing_utils import torchrun


@pytest.mark.unit
@torchrun(world_size=2, init_dist=False)
def test_subgraph_module_order_matches_across_ranks():
    dist.init_process_group(backend="gloo", init_method="env://")
    try:
        config = LlamaConfig(
            vocab_size=128,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=3,
            num_attention_heads=4,
            num_key_value_heads=2,
            tie_word_embeddings=True,
        )
        model = LlamaForCausalLM(config)
        sample_input = {
            "input_ids": torch.zeros(1, 8, dtype=torch.long),
            "attention_mask": torch.ones(1, 8, dtype=torch.long),
        }
        subgraphs = trace_subgraphs(
            model,
            sample_input,
            sequential_targets=["LlamaDecoderLayer"],
            ignore=DatasetArguments().tracing_ignore,
        )

        local = [list(subgraph.submodule_dict(model)) for subgraph in subgraphs]
        assert any(local), "expected subgraphs to own modules"

        gathered = [None] * dist.get_world_size()
        dist.all_gather_object(gathered, local)
        assert all(names == gathered[0] for names in gathered)
    finally:
        dist.destroy_process_group()


@contextmanager
def _expect_metadata_syncs(count):
    with (
        patch.object(
            dist, "broadcast_object_list", wraps=dist.broadcast_object_list
        ) as broadcast,
        patch.object(dist, "barrier", wraps=dist.barrier) as barrier,
    ):
        yield
    assert broadcast.call_count == count
    assert barrier.call_count == count


@pytest.mark.unit
@torchrun(world_size=2, init_dist=False)
def test_subgraph_offload_batches_metadata(tmp_path):
    dist.init_process_group("gloo", timeout=timedelta(seconds=30))
    try:
        rank = dist.get_rank()
        device = "cpu" if rank == 0 else "meta"
        root = torch.nn.Module()
        root.child = torch.nn.Module()
        root.child.leaf = torch.nn.Module()
        root.other = torch.nn.Linear(2, 2)
        other_params = root.other._parameters
        root.weight = torch.nn.Parameter(torch.arange(6, device=device).float())
        root.child.weight = root.weight
        root.child.leaf.weight = torch.nn.Parameter(
            torch.full((2,), 7.0, device=device), requires_grad=False
        )
        root.register_buffer("empty", torch.empty(0, 3, device=device))
        root.child.register_buffer(
            "empty", torch.empty(0, dtype=torch.long, device=device)
        )
        modules = {"": root, "child": root.child, "child.leaf": root.child.leaf}
        settings = {"": {"onload_device": "cpu", "offload_device": "cpu"}}

        with _expect_metadata_syncs(0):
            subgraph_offload_modules({"empty": torch.nn.Module()}, settings)
        with _expect_metadata_syncs(1):
            subgraph_offload_modules(modules, settings)

        assert root.other._parameters is other_params
        torch.testing.assert_close(root.weight, torch.arange(6).float())
        torch.testing.assert_close(root.child.leaf.weight, torch.full((2,), 7.0))
        assert root.weight.requires_grad and not root.child.leaf.weight.requires_grad
        assert root.empty.shape == (0, 3) and root.empty.dtype == torch.float32
        assert root.child.empty.shape == (0,) and root.child.empty.dtype == torch.long

        # Rank 1 must see writes through both aliases after rebuilding from meta.
        dist.barrier()
        if rank == 0:
            with torch.no_grad():
                root.weight[0] = 99
        dist.barrier()
        assert root.weight[0].item() == root.child.weight[0].item() == 99

        disk = torch.nn.Linear(3, 2, device=device)
        with torch.no_grad():
            disk.weight.fill_(2)
            disk.bias.fill_(3)
        disk_settings = {
            "onload_device": "cpu",
            "offload_device": "disk",
            "offload_dir": str(tmp_path),
        }
        with _expect_metadata_syncs(1):
            subgraph_offload_modules({"disk": disk}, {}, default=disk_settings)
        torch.testing.assert_close(disk(torch.ones(1, 3)), torch.full((1, 2), 9.0))
        dist.barrier()
    finally:
        dist.destroy_process_group()
