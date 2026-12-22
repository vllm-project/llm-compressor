"""
Accuracy tests for the sequential pipeline's memory estimates.

`trace_subgraphs` plans subgraph grouping and the automatic batch size using
analytic memory estimates (`_estimate_node_held_memory`,
`_estimate_node_scratch_memory`, and `_estimate_residual_stream_memory`). These
tests run the planner on a real (small) Qwen model, then measure the memory a
subgraph forward pass actually allocates with a
`compressed_tensors.entrypoints.convert.memory.TensorProfiler` and compare the
two.

The forward passes are run with `modifiers=[]`, so the estimates exercised here
are the weight ("held") and activation ("scratch") estimates plus the residual
stream estimate; modifier-specific estimates are unit tested elsewhere.
"""

import pytest
import torch
from compressed_tensors.entrypoints.convert.memory import TensorProfiler
from compressed_tensors.offload.utils import module_size
from loguru import logger
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM

import llmcompressor.pipelines.sequential.memory as memory
from llmcompressor.args.dataset_arguments import DatasetArguments
from llmcompressor.pipelines.sequential.helpers import trace_subgraphs
from llmcompressor.pipelines.sequential.memory import (
    _estimate_node_held_memory,
    _estimate_node_scratch_memory,
    _estimate_residual_stream_memory,
)
from llmcompressor.utils.dev import skip_weights_download
from llmcompressor.utils.helpers import calibration_forward_context
from tests.testing_utils import requires_gpu

MODEL_STUBS = [
    "Qwen/Qwen3-0.6B",
    "Qwen/Qwen2.5-0.5B",
]

# cap on the number of tokens actually run through a forward pass, so that a
# GPU with lots of free memory doesn't produce a token budget whose forward
# pass takes minutes to execute. estimates are recomputed at this token count,
# so the comparison is still exact
MAX_MEASURED_TOKENS = 4096

# extra bytes granted to the planner on top of the model weights, so that
# `batch_size="auto"` resolves to a small token budget
ACTIVATION_BUDGET = 256 * 1024**2

# tolerance on the ratio of estimated to measured subgraph memory. estimates
# come from meta-tensor profiling of each module (see
# `pipelines/sequential/memory.py`), which matches real allocation peaks
# closely; the slack allows for kernel workspace real devices allocate
MAX_ERROR_FACTOR = 1.5


def _estimate_subgraph_memory(model, subgraph, num_tokens: int) -> tuple[int, int]:
    """(held, scratch) bytes a subgraph is estimated to need, as the planner
    computes them during `_get_token_budget`"""
    held = 0
    scratch = 0
    for node in subgraph.graph.nodes:
        held += _estimate_node_held_memory(model, node, [], num_tokens)
        scratch = max(
            scratch, _estimate_node_scratch_memory(model, node, [], num_tokens)
        )
    return held, scratch


def _subgraph_weights_bytes(model, subgraph) -> int:
    """actual bytes of parameters and buffers owned by a subgraph's modules"""
    return sum(
        module_size(module, recurse=False)
        for module in subgraph.submodules(model, recurse=True)
    )


@pytest.mark.parametrize("model_stub", MODEL_STUBS)
@requires_gpu
def test_trace_subgraphs_auto_batch_memory_estimates(model_stub, monkeypatch):
    """
    Run `trace_subgraphs` with `batch_size="auto"` on a real Qwen model, then
    check that the memory estimates it planned with match the memory a real
    subgraph forward pass allocates, as measured by a TensorProfiler
    """
    device = torch.device("cuda:0")
    dtype = torch.float16

    with skip_weights_download():
        model = AutoModelForCausalLM.from_pretrained(model_stub, dtype=dtype)
    model.to(device).eval()
    model.config.use_cache = False

    # tracing and memory profiling run on the meta device; snapshot the weights
    # so they can be restored on the same object afterwards (subgraph execution
    # must run against the model the tracer bound)
    state_dict = {name: value.clone() for name, value in model.state_dict().items()}

    target = type(model.model.layers[0]).__name__
    trace_batch = {
        "input_ids": torch.ones((1, 8), dtype=torch.int64, device=device),
        "attention_mask": torch.ones((1, 8), dtype=torch.int64, device=device),
    }

    # cap the planner's memory budget so the auto batch size resolves to a
    # token count which is cheap to actually run a forward pass with
    weights_bytes = sum(p.numel() * p.element_size() for p in model.parameters()) + sum(
        b.numel() * b.element_size() for b in model.buffers()
    )
    max_memory = weights_bytes + ACTIVATION_BUDGET
    monkeypatch.setattr(memory, "_get_max_memory", lambda _: max_memory)

    model.to_empty(device="meta")
    subgraphs, token_budget = trace_subgraphs(
        model,
        DataLoader([trace_batch], batch_size=None),
        [target],
        DatasetArguments().tracing_ignore,
        targets_per_subgraph=1,
        batch_size="auto",
        modifiers=[],
        gpu_memory_utilization=1.0,
    )
    assert token_budget >= 1
    logger.info(f"auto token budget: {token_budget} tokens")

    # measure at the auto budget when it is small enough to run, else cap
    num_tokens = min(token_budget, MAX_MEASURED_TOKENS)
    residual_stream_bytes = _estimate_residual_stream_memory(model, num_tokens)

    # estimates profile module forwards on meta tensors, so compute them all
    # before the weights are restored
    subgraph_estimates = [
        _estimate_subgraph_memory(model, subgraph, num_tokens) for subgraph in subgraphs
    ]

    model.to_empty(device=device)
    model.load_state_dict(state_dict)

    batch = {
        "input_ids": torch.randint(
            0, model.config.vocab_size, (1, num_tokens), device=device
        ),
        "attention_mask": torch.ones((1, num_tokens), dtype=torch.int64, device=device),
    }

    # run each subgraph in order under a TensorProfiler, mirroring the
    # pipeline: subgraph outputs are cached and consumed intermediates deleted,
    # and the same calibration context applies (in particular `disable_lm_head`,
    # whose meta outputs the estimates also assume are never materialized)
    namespace = dict(batch)
    estimates = []
    measured = []
    with calibration_forward_context(model):
        for index, subgraph in enumerate(subgraphs):
            # `**kwargs` placeholders (ex. `_kwargs`) have defaults in the compiled
            # forward and are not part of the batch, so omit names we do not have
            inputs = {
                name: namespace[name]
                for name in subgraph.input_names
                if name in namespace
            }

            held_est, scratch_est = subgraph_estimates[index]

            profiler = TensorProfiler()
            # pre-register weight storages so the peak counts activations only;
            # subgraph weights are accounted for separately below
            for parameter in model.parameters():
                profiler._tracked.add(parameter.untyped_storage()._cdata)
            for buffer in model.buffers():
                profiler._tracked.add(buffer.untyped_storage()._cdata)
            with profiler:
                outputs = subgraph.forward(model, **inputs)
            assert profiler.exception is None

            namespace.update(
                outputs if isinstance(outputs, dict) else {"output": outputs}
            )
            for name in subgraph.consumed_names:
                namespace.pop(name, None)

            # the profiler only tracks tensors allocated while it is active, so
            # subgraph weights (allocated at load time) are counted separately
            weights_bytes_actual = _subgraph_weights_bytes(model, subgraph)
            peak_bytes = profiler.memory_peak.get(torch.device("cuda:0"), 0)

            estimated_bytes = held_est + scratch_est + residual_stream_bytes
            measured_bytes = weights_bytes_actual + peak_bytes
            estimates.append(estimated_bytes)
            measured.append(measured_bytes)

            logger.info(
                f"subgraph {index + 1}/{len(subgraphs)} at {num_tokens} tokens: "
                f"estimated {estimated_bytes / 1e6:.1f} MB "
                f"(held {held_est / 1e6:.1f} + scratch {scratch_est / 1e6:.1f} "
                f"+ residual {residual_stream_bytes / 1e6:.1f}) vs "
                f"measured {measured_bytes / 1e6:.1f} MB "
                f"(weights {weights_bytes_actual / 1e6:.1f} "
                f"+ peak {peak_bytes / 1e6:.1f})"
            )

    assert len(estimates) > 0

    # summary: what the planner budgeted for vs what the model actually used
    # when run at the auto batch size
    logger.info(
        f"planner budget: {max_memory / 1e9:.2f} GB; "
        f"estimated peak at {num_tokens} tokens: {max(estimates) / 1e9:.2f} GB; "
        f"measured peak: {max(measured) / 1e9:.2f} GB"
    )

    for index, (estimated_bytes, measured_bytes) in enumerate(zip(estimates, measured)):
        ratio = estimated_bytes / max(measured_bytes, 1)
        assert 1 / MAX_ERROR_FACTOR <= ratio <= MAX_ERROR_FACTOR, (
            f"subgraph {index + 1}: estimated {estimated_bytes} bytes but measured "
            f"{measured_bytes} bytes (ratio {ratio:.2f}). See logged per-subgraph "
            f"breakdown of held/scratch/residual vs weights/peak"
        )
