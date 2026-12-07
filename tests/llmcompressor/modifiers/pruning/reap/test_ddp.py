"""
Multi-GPU tests for REAP expert pruning with DDP.

Compares REAP saliency between DDP and single-GPU runs for layers where each
token selects the same experts in both runs.

Run with:
    pytest tests/llmcompressor/modifiers/pruning/reap/test_ddp.py \
        -m multi_gpu -v
"""

from __future__ import annotations

import json
import tempfile

import pytest
import torch
import torch.distributed as dist
from compressed_tensors.offload import init_dist
from pydantic import PrivateAttr
from transformers import AutoModelForCausalLM

from llmcompressor import oneshot
from llmcompressor.datasets.utils import get_rank_partition
from llmcompressor.modifiers.pruning.reap import REAPPruningModifier
from llmcompressor.utils import load_context
from llmcompressor.utils.helpers import numeric_sorted_names
from tests.testing_utils import requires_gpu, torchrun

QWEN_MODEL = "inference-optimization/Qwen3.8-1.0B-A0.6B"
NUM_SAMPLES = 16
# PerfectBlend only has a train split; compare the next 16 training samples.
SAMPLE_OFFSET = 16
MAX_SEQ_LENGTH = 512
SALIENCY_RTOL = 1e-5
SALIENCY_ATOL = 1e-3


class _RouteTrackingREAPPruningModifier(REAPPruningModifier):
    """Record selected experts per sample for route-aware comparisons."""

    _routes_by_layer: dict = PrivateAttr(default_factory=dict)
    _sample_order: list = PrivateAttr(default_factory=list)

    def experts_block_hook(self, layer_name, moe, module, args, output):
        indices = args[1].detach().to(device="cpu", dtype=torch.int64)
        if indices.ndim == 1:
            indices = indices.unsqueeze(-1)
        else:
            indices = indices.reshape(-1, indices.shape[-1])
        # Top-k order does not change the set of experts receiving each token.
        indices = indices.sort(dim=-1).values
        self._routes_by_layer.setdefault(layer_name, []).append(indices)
        return super().experts_block_hook(layer_name, moe, module, args, output)

    def on_calibration_start(self, state, event, **kwargs):
        dataloader = state.data.calib
        sampler = getattr(dataloader, "sampler", None)
        dataset = getattr(dataloader, "dataset", None)
        self._sample_order = (
            [int(index) for index in sampler]
            if sampler is not None
            else list(range(len(dataset)))
        )
        return super().on_calibration_start(state, event, **kwargs)


def _load_report(path):
    with open(path) as f:
        return json.load(f)


def _sample_routes(modifier, sample_start):
    routes = {}
    complete = True
    for layer_name, events in modifier._routes_by_layer.items():
        complete &= len(events) == len(modifier._sample_order)
        routes[layer_name] = {
            sample_start + dataset_index: event.tolist()
            for dataset_index, event in zip(modifier._sample_order, events)
        }
    return routes, complete


@pytest.mark.integration
@pytest.mark.multi_gpu
@requires_gpu(2)
@torchrun(world_size=2)
def test_reap_ddp_qwen3():
    """Compare same-route REAP layers on Qwen3.8-1.0B-A0.6B."""
    torch.use_deterministic_algorithms(True)
    with tempfile.TemporaryDirectory() as tmpdir:
        ref_report = f"{tmpdir}/ref_report.json"

        torch.manual_seed(42)
        torch.get_device_module().manual_seed_all(42)

        # Single-GPU reference (before init_dist)
        with load_context():
            model_ref = AutoModelForCausalLM.from_pretrained(
                QWEN_MODEL, dtype=torch.bfloat16, device_map="auto_offload"
            )

        ref_modifier = _RouteTrackingREAPPruningModifier(
            sparsity=0.25, report_path=ref_report
        )
        oneshot(
            model=model_ref,
            dataset="perfectblend",
            splits=f"train[{SAMPLE_OFFSET}:{SAMPLE_OFFSET + NUM_SAMPLES}]",
            recipe=ref_modifier,
            num_calibration_samples=NUM_SAMPLES,
            max_seq_length=MAX_SEQ_LENGTH,
            shuffle_calibration_samples=False,
            pipeline="sequential",
        )

        ref_saliency = _load_report(ref_report)["saliency"]
        reference_routes, reference_routes_complete = _sample_routes(
            ref_modifier, SAMPLE_OFFSET
        )
        del model_ref
        torch.accelerator.empty_cache()

        # DDP run
        init_dist()
        rank = dist.get_rank()

        ddp_report = f"{tmpdir}/ddp_report.json"

        ddp_split = get_rank_partition("train", NUM_SAMPLES)
        split_start, split_end = map(
            int, ddp_split.split("[", 1)[1].removesuffix("]").split(":")
        )
        ddp_sample_start = SAMPLE_OFFSET + split_start
        ddp_split = f"train[{SAMPLE_OFFSET + split_start}:{SAMPLE_OFFSET + split_end}]"

        torch.manual_seed(42)
        torch.get_device_module().manual_seed_all(42)

        with load_context():
            model_ddp = AutoModelForCausalLM.from_pretrained(
                QWEN_MODEL, dtype=torch.bfloat16, device_map="auto_offload"
            )

        ddp_modifier = _RouteTrackingREAPPruningModifier(
            sparsity=0.25, report_path=ddp_report
        )
        oneshot(
            model=model_ddp,
            dataset="perfectblend",
            splits=ddp_split,
            recipe=ddp_modifier,
            num_calibration_samples=NUM_SAMPLES,
            max_seq_length=MAX_SEQ_LENGTH,
            shuffle_calibration_samples=False,
            pipeline="sequential",
        )

        local_routes, local_routes_complete = _sample_routes(
            ddp_modifier, ddp_sample_start
        )
        ddp_routes_by_rank = [None] * dist.get_world_size()
        dist.all_gather_object(
            ddp_routes_by_rank,
            {"routes": local_routes, "complete": local_routes_complete},
        )

        comparison_result = [None]
        if rank == 0:
            try:
                ddp_saliency = _load_report(ddp_report)["saliency"]
                if len(ref_saliency) != len(ddp_saliency):
                    raise AssertionError(
                        "Number of MoE layers differ between single-GPU and DDP."
                    )

                layer_names = numeric_sorted_names(reference_routes)
                if len(layer_names) != len(ref_saliency):
                    raise AssertionError(
                        "Could not capture routes for every reported MoE layer."
                    )
                if not reference_routes_complete or not all(
                    rank_routes["complete"] for rank_routes in ddp_routes_by_rank
                ):
                    raise AssertionError(
                        "Could not capture one routing result per calibration sample."
                    )

                expected_samples = set(
                    range(SAMPLE_OFFSET, SAMPLE_OFFSET + NUM_SAMPLES)
                )
                routes_match = {}
                for layer_name in layer_names:
                    ref_layer_routes = reference_routes[layer_name]
                    ddp_layer_routes = {}
                    for rank_routes in ddp_routes_by_rank:
                        rank_layer_routes = rank_routes["routes"].get(layer_name, {})
                        if ddp_layer_routes.keys() & rank_layer_routes.keys():
                            raise AssertionError(
                                f"Duplicate DDP sample routes for {layer_name}."
                            )
                        ddp_layer_routes.update(rank_layer_routes)

                    if (
                        ref_layer_routes.keys() != expected_samples
                        or ddp_layer_routes.keys() != expected_samples
                    ):
                        raise AssertionError(
                            f"Routing samples do not cover the expected slice for "
                            f"{layer_name}."
                        )

                    routes_match[layer_name] = all(
                        ref_layer_routes[sample_idx] == ddp_layer_routes[sample_idx]
                        for sample_idx in expected_samples
                    )

                comparable_layers = []
                mismatched_layers = []
                for layer_idx, (layer_name, ref_layer, ddp_layer) in enumerate(
                    zip(layer_names, ref_saliency, ddp_saliency)
                ):
                    if not routes_match[layer_name]:
                        continue

                    comparable_layers.append(layer_idx)
                    ref = torch.tensor(ref_layer, dtype=torch.float64)
                    ddp = torch.tensor(ddp_layer, dtype=torch.float64)
                    if ref.shape != ddp.shape or not bool(
                        torch.isclose(
                            ref,
                            ddp,
                            rtol=SALIENCY_RTOL,
                            atol=SALIENCY_ATOL,
                        ).all()
                    ):
                        mismatched_layers.append(layer_idx)

                if not comparable_layers:
                    raise AssertionError("No MoE layers had identical token routes.")
                elif mismatched_layers:
                    raise AssertionError(
                        "Saliency scores differ between single-GPU and DDP at "
                        f"same-route layers {mismatched_layers}."
                    )
            except AssertionError as error:
                comparison_result[0] = str(error)

        dist.broadcast_object_list(comparison_result, src=0)
        if comparison_result[0] is not None:
            raise AssertionError(comparison_result[0])

        del model_ddp
        torch.accelerator.empty_cache()
        dist.barrier()
