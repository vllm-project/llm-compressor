import pytest
import torch
from compressed_tensors.quantization.lifecycle.initialize import _is_attention_module
from torch.fx import Node
from torch.utils.data import DataLoader
from transformers import (
    LlamaConfig,
    LlamaForCausalLM,
    T5Config,
    T5ForConditionalGeneration,
)

from llmcompressor.args.dataset_arguments import DatasetArguments
from llmcompressor.pipelines.sequential.helpers import (
    _resolve_sequential_targets,
    _trace_graph,
    trace_subgraphs,
)


@pytest.fixture
def tiny_llama():
    config = LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=32,
        _attn_implementation="sdpa",
    )
    return LlamaForCausalLM(config).eval()


def test_t5_attention_modules_use_shared_attention_detector():
    config = T5Config(
        vocab_size=64,
        d_model=32,
        d_kv=8,
        d_ff=64,
        num_layers=1,
        num_decoder_layers=1,
        num_heads=4,
    )
    model = T5ForConditionalGeneration(config)
    graph = _trace_graph(
        model,
        model.dummy_inputs,
        _resolve_sequential_targets(model, ["Linear"]),
        ignore=[],
    )

    # attention modules are found by the shared attention detector, even though
    # their class names do not announce them as attention
    attentions = {
        name for name, module in model.named_modules() if _is_attention_module(module)
    }
    assert attentions == {
        "encoder.block.0.layer.0.SelfAttention",
        "decoder.block.0.layer.0.SelfAttention",
        "decoder.block.0.layer.1.EncDecAttention",
    }

    # the tracer treats attention as a leaf rather than tracing into it, even
    # though it contains Linear sequential targets
    call_targets = {
        node.target for node in graph.graph.nodes if node.op == "call_module"
    }
    assert "decoder.block.0.layer.0.SelfAttention" in call_targets
    assert not any(
        node.op == "call_module"
        and any(node.target.startswith(f"{name}.") for name in attentions)
        for node in graph.graph.nodes
    )


def _trace_and_run_attention(model, sample_input):
    # trace on the meta device, then restore the weights on the same object:
    # autowrapped functions bind the trace-time model, so subgraph execution
    # must run against it
    state_dict = {name: value.clone() for name, value in model.state_dict().items()}
    device = next(iter(state_dict.values())).device
    model.to_empty(device="meta")
    subgraphs, _ = trace_subgraphs(
        model,
        DataLoader([sample_input], batch_size=None),
        ["Linear"],
        ignore=DatasetArguments().tracing_ignore,
        targets_per_subgraph=1,
        batch_size=1,
        modifiers=[],
        gpu_memory_utilization=1,
    )

    model.to_empty(device=device)
    model.load_state_dict(state_dict)

    attention_name = next(
        name
        for name, module in model.named_modules()
        if module is model.model.layers[0].self_attn
    )
    attention_subgraph = next(
        subgraph
        for subgraph in subgraphs
        if any(
            node.op == "call_module" and node.target == attention_name
            for node in subgraph.graph.nodes
        )
    )
    attention_call = next(
        node
        for node in attention_subgraph.graph.nodes
        if node.op == "call_module" and node.target == attention_name
    )
    mask_node = attention_call.kwargs["attention_mask"]
    assert isinstance(mask_node, Node)

    # attention is a leaf but not a target, so it shares its subgraph with the
    # wrapped code which computes the mask; capture the mask as it enters the
    # attention module while the subgraph executes
    captured = {}

    def _capture_attention_mask(module, args, kwargs):
        captured.setdefault("attention_mask", kwargs.get("attention_mask"))

    handle = model.get_submodule(attention_name).register_forward_pre_hook(
        _capture_attention_mask,
        with_kwargs=True,
    )
    try:
        attention_outputs = attention_subgraph.forward(
            model,
            **{
                name: value
                for name, value in sample_input.items()
                if name in attention_subgraph.input_names
            },
        )
    finally:
        handle.remove()
    return captured["attention_mask"], attention_outputs


@pytest.mark.parametrize(
    ("input_ids", "attention_mask"),
    [
        ([[1, 2, 3, 4]], [[1, 1, 1, 1]]),
        ([[1, 2, 3, 4], [5, 6, 7, 8]], [[1, 1, 1, 1], [1, 1, 1, 1]]),
    ],
    ids=["batch1", "batch2-truncate"],
)
def test_unpadded_batches_do_not_materialize_quadratic_attention_mask(
    tiny_llama, input_ids, attention_mask
):
    input_ids = torch.tensor(input_ids)
    attention_mask = torch.tensor(attention_mask)

    mask, attention_outputs = _trace_and_run_attention(
        tiny_llama,
        {"input_ids": input_ids, "attention_mask": attention_mask},
    )

    assert mask is None
    assert any(
        isinstance(output, torch.Tensor) and output.shape[:2] == input_ids.shape
        for output in attention_outputs.values()
    )


def test_padded_batch_materializes_attention_mask(tiny_llama):
    input_ids = torch.tensor([[1, 2, 3, 0], [4, 5, 6, 7]])
    attention_mask = torch.tensor([[1, 1, 1, 0], [1, 1, 1, 1]])

    mask, attention_outputs = _trace_and_run_attention(
        tiny_llama,
        {"input_ids": input_ids, "attention_mask": attention_mask},
    )

    assert isinstance(mask, torch.Tensor)
    assert mask.shape == (2, 1, 4, 4)
    assert any(
        isinstance(output, torch.Tensor) and output.shape[:2] == input_ids.shape
        for output in attention_outputs.values()
    )
