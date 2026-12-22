import copy
import gc
from unittest.mock import patch
from weakref import ref

import pytest
import torch
from compressed_tensors.offload import offload_module, set_onload_device
from compressed_tensors.offload.cache import OffloadCache
from compressed_tensors.quantization import (
    QuantizationArgs,
    QuantizationScheme,
    initialize_module_for_quantization,
)
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, LlamaConfig, Qwen3MoeConfig
from transformers.models.gemma2.modeling_gemma2 import Gemma2RMSNorm
from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeExperts

from llmcompressor.args.dataset_arguments import DatasetArguments
from llmcompressor.core import create_session
from llmcompressor.entrypoints.oneshot import Oneshot, oneshot
from llmcompressor.modeling.restructures import RestructureHandler
from llmcompressor.modeling.restructures.moe.linearize import linearize_moe
from llmcompressor.modeling.restructures.offload import (
    onload_and_restructure_modules,
    subgraph_offload_modules,
    subgraph_stage_modules,
)
from llmcompressor.modifiers import Modifier
from llmcompressor.observers.base import Observer
from llmcompressor.pipelines.data_free import DataFreePipeline
from llmcompressor.pipelines.sequential.helpers import (
    _partition_subgraphs,
    validate_subgraphs,
)
from llmcompressor.pipelines.sequential.memory import _get_max_memory
from llmcompressor.utils.dev import get_main_device


class _NoOpModifier(Modifier):
    def on_initialize(self, state, **kwargs):
        return True

    def estimate_sequential_memory(self, module, num_tokens):
        return 0, 0


@pytest.mark.parametrize("pipeline", ["datafree", "basic"])
@pytest.mark.parametrize(
    "targets,lazy_linearization",
    [
        (None, None),
        (["ExpertMLP"], True),
        (["Linear"], True),
        (["model.layers.0.mlp.experts.0"], True),
        ([r"re:model\.layers\.0\.mlp\.experts\.0\..*_proj$"], True),
        (["Qwen3MoeDecoderLayer"], True),
        (["LinearExperts2D"], True),
        (["Qwen3MoeDecoderLayer", "ExpertMLP"], True),
        ([""], True),
        (["Qwen3MoeDecoderLayer"], False),
        (["ExpertMLP"], False),
    ],
)
def test_lazy_linearization_option(tmp_path, targets, lazy_linearization, pipeline):
    config = Qwen3MoeConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        moe_intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
        num_experts=2,
        num_experts_per_tok=1,
        dtype="float32",
    )
    model = AutoModelForCausalLM.from_config(config, attn_implementation="eager")
    reference = copy.deepcopy(model)
    linearize_moe(reference)
    config.save_pretrained(tmp_path)
    model.config.name_or_path = str(tmp_path)
    oneshot = Oneshot(
        model=model,
        processor=object(),
        recipe=[] if pipeline == "datafree" else [_NoOpModifier()],
        pipeline=pipeline,
        sequential_targets=targets,
        **(
            {"lazy_linearization": lazy_linearization}
            if lazy_linearization is not None
            else {}
        ),
    )
    expected_lazy = True if lazy_linearization is None else lazy_linearization
    assert oneshot.dataset_args.lazy_linearization is expected_lazy
    assert all(not tensor.is_meta for tensor in model.parameters())
    with (
        patch(
            "llmcompressor.entrypoints.oneshot.get_main_device",
            return_value=torch.device("cpu"),
        ),
        patch(
            "llmcompressor.entrypoints.oneshot.linearize_moe", wraps=linearize_moe
        ) as upfront_linearize,
        patch(
            "llmcompressor.pipelines.sequential.pipeline.get_main_device",
            return_value=torch.device("cpu"),
        ),
    ):
        data = (
            DataLoader([{"input_ids": torch.tensor([[1, 2, 3, 4]])}], batch_size=None)
            if pipeline == "basic"
            else None
        )
        oneshot.apply_recipe_modifiers(data)
        assert upfront_linearize.call_count == (0 if expected_lazy else 1)
    for index, layer in enumerate(model.model.layers):
        torch.testing.assert_close(
            layer.mlp.experts.state_dict(),
            reference.model.layers[index].mlp.experts.state_dict(),
        )


@pytest.mark.parametrize(
    "targets,targets_per_subgraph,lazy,split_block",
    [
        (["experts"], 1, True, False),
        (["experts.0"], 1, True, True),
        (["experts.0", "experts.1"], 2, True, True),
        (["experts.0.gate_proj"], 1, True, True),
        (["other"], 1, True, False),
        (["experts.0", "experts.1"], 1, False, False),
    ],
)
def test_validate_subgraphs_keeps_lazy_moe_tree_together(
    targets, targets_per_subgraph, lazy, split_block
):
    model = torch.nn.Module()
    model.config = Qwen3MoeConfig(
        hidden_size=4, moe_intermediate_size=8, num_experts=2, num_experts_per_tok=1
    )
    model.experts = Qwen3MoeExperts(model.config)
    model.other = torch.nn.Linear(4, 4)
    if not lazy:
        linearize_moe(model)
    handler = RestructureHandler(model)
    handler.convert_model_to_meta()
    handler.apply_restructuring()

    # Exercise the real partitioner without relying on expert-routing FX support.
    graph = torch.fx.Graph()
    hidden = graph.placeholder("hidden_states")
    indices = graph.placeholder("top_k_index")
    weights = graph.placeholder("top_k_weights")
    for target in targets:
        args = (hidden, indices, weights) if target == "experts" else (hidden,)
        hidden = graph.call_module(target, args=args)
    graph.output(hidden)
    traced = torch.fx.GraphModule(model, graph)
    subgraphs, _ = _partition_subgraphs(
        model,
        traced,
        {model.get_submodule(target) for target in targets},
        targets_per_subgraph,
        token_budget=0,
        modifiers=[],
        max_memory=_get_max_memory(1.0),
    )
    if split_block:
        with pytest.raises(ValueError, match="lazy_linearization=False"):
            validate_subgraphs(model, subgraphs, handler)
    else:
        validate_subgraphs(model, subgraphs, handler)


@pytest.mark.parametrize("onload_device", ["cpu", "cuda:0"])
def test_delay_preserves_shared_sources_and_live_attributes(onload_device):
    if onload_device == "cuda:0" and not torch.accelerator.is_available():
        pytest.skip("GPU required")
    model = torch.nn.Module()
    model.block = torch.nn.Sequential(torch.nn.Linear(4, 4, bias=False))
    model.alias = model.block
    model.other = torch.nn.Linear(4, 4, bias=False)
    model.other.weight = model.block[0].weight
    model.register_buffer("position", torch.arange(4.0), persistent=False)
    model.register_buffer("position_alias", model.position, persistent=False)
    model.constant = torch.arange(8.0)
    constant = model.constant
    initial = model.block[0].weight.detach().clone()
    device = torch.device(onload_device)
    set_onload_device(model, device)
    handler = RestructureHandler(model)
    handler.convert_model_to_meta()
    handler.apply_restructuring()
    assert model.block is model.alias
    # Meta placeholders can be independent; materialization restores source sharing.
    assert model.block[0].weight is not model.other.weight
    assert model.position_alias is not model.position
    assert model.position.is_meta
    assert model.constant is constant
    assert not model.constant.is_meta
    onload_and_restructure_modules(
        {"block.0": model.block[0], "other": model.other}, handler, device
    )
    assert model.block[0].weight is model.other.weight
    torch.testing.assert_close(model.block[0].weight.cpu(), initial)
    with torch.no_grad():
        model.block[0].weight.add_(1)
    torch.testing.assert_close(model.other.weight.cpu(), initial + 1)
    assert model.block[0].weight is model.other.weight
    onload_and_restructure_modules({"": model, "block": model.block}, handler, device)
    assert model.position_alias is model.position
    assert model.constant is constant
    torch.testing.assert_close(model.position_alias.cpu(), torch.arange(4.0))
    torch.testing.assert_close(model.position.cpu(), torch.arange(4.0))
    assert not handler.mapping


def test_plain_tensor_attributes_remain_real_through_tracing(tmp_path):
    class OffsetLinear(torch.nn.Linear):
        def __init__(self, in_features, out_features):
            super().__init__(in_features, out_features, bias=False)
            self.offset = torch.randn(out_features)

        def forward(self, inputs):
            return super().forward(inputs) + self.offset.to(inputs.device)

    config = LlamaConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
    )
    config.save_pretrained(tmp_path)
    model = AutoModelForCausalLM.from_config(config, attn_implementation="eager").eval()
    model.config.name_or_path = str(tmp_path)
    projection = OffsetLinear(32, 16)
    model.model.layers[0].mlp.down_proj = projection
    offset = projection.offset
    inputs = {"input_ids": torch.tensor([[1, 2, 3, 4]])}
    with torch.no_grad():
        expected = model(**inputs).logits

    oneshot(
        model=model,
        processor=object(),
        recipe=[_NoOpModifier()],
        pipeline="sequential",
        sequential_targets=["LlamaDecoderLayer"],
        dataset=DataLoader([inputs], batch_size=None),
    )

    assert projection.offset is offset
    assert not projection.offset.is_meta
    set_onload_device(model, torch.device("cpu"))
    with torch.no_grad():
        torch.testing.assert_close(model(**inputs).logits, expected, rtol=0, atol=0)


@pytest.mark.parametrize("pipeline", ["sequential", "basic", "datafree", "independent"])
def test_pipeline_preserves_root_registered_state(tmp_path, pipeline):
    config = LlamaConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
    )
    config.save_pretrained(tmp_path)
    model = AutoModelForCausalLM.from_config(config, attn_implementation="eager")
    model.config.name_or_path = str(tmp_path)
    model.register_parameter("root_weight", torch.nn.Parameter(torch.arange(4.0)))
    model.register_buffer("root_buffer", torch.arange(4, dtype=torch.int64))
    inputs = {"input_ids": torch.tensor([[1, 2, 3, 4]])}

    oneshot(
        model=model,
        processor=object(),
        recipe=[_NoOpModifier()],
        pipeline=pipeline,
        sequential_targets=["LlamaDecoderLayer"],
        dataset=None
        if pipeline == "datafree"
        else DataLoader([inputs], batch_size=None),
    )

    if pipeline == "sequential":
        # The root is an ancestor of the decoder layer targets, so no subgraph owns
        # it and its direct state is never materialized; only state owned by the
        # subgraphs is calibrated and offloaded
        assert model.root_weight.is_meta
        assert model.root_buffer.is_meta
    else:
        assert all(not tensor.is_meta for tensor in model.state_dict().values())
        torch.testing.assert_close(model.root_weight.cpu(), torch.arange(4.0))
        torch.testing.assert_close(
            model.root_buffer.cpu(), torch.arange(4, dtype=torch.int64)
        )

    assert all(
        not tensor.is_meta
        for name, tensor in model.state_dict().items()
        if not name.startswith(("root_weight", "root_buffer"))
    )


@pytest.mark.parametrize("staged", [False, True])
@pytest.mark.parametrize("offload_device", ["cpu", "disk"])
@pytest.mark.parametrize(
    "onload_device",
    [
        "cpu",
        pytest.param(
            "cuda:0",
            marks=pytest.mark.skipif(
                not torch.accelerator.is_available(), reason="GPU required"
            ),
        ),
    ],
)
def test_source_caches_materialize_without_executing_source_forward(
    staged, offload_device, onload_device, tmp_path, monkeypatch
):
    model = torch.nn.Sequential(torch.nn.Linear(4, 4))
    model[0].register_buffer("position", torch.arange(4.0), persistent=False)
    inputs = torch.ones(2, 4)
    expected = model(inputs).detach()
    offload_module(
        model[0],
        onload_device="cpu",
        offload_device=offload_device,
        **({"offload_dir": tmp_path} if offload_device == "disk" else {}),
    )
    device = torch.device(onload_device)
    set_onload_device(model, device)
    cache = model[0]._parameters
    handler = RestructureHandler(model)
    handler.convert_model_to_meta()
    handler.apply_restructuring()
    source = handler.mapping[model[0]]["source"]
    assert source._parameters is cache
    assert cache.onload_device == device
    assert str(cache.offload_device) == offload_device
    assert not isinstance(model[0]._parameters, OffloadCache)
    monkeypatch.setattr(
        source,
        "_call_impl",
        lambda *args, **kwargs: pytest.fail(
            "Retained sources should only supply tensor state"
        ),
    )
    calls = []
    model[0].register_forward_hook(lambda *args: calls.append("target"))
    modules = {"0": model[0], "alias": model[0]}
    if staged:
        for _ in range(2):
            subgraph_stage_modules(modules, handler)
            assert model[0].weight.is_meta and model[0].position.is_meta
            assert source._parameters.is_staged and source._buffers.is_staged
            assert cache.offloaded_values["weight"].device.type == "cpu"
    kwargs = onload_and_restructure_modules(modules, handler, device)
    assert isinstance(model[0].weight, torch.nn.Parameter)
    assert model[0].position.device == device
    torch.testing.assert_close(model[0].position.cpu(), torch.arange(4.0))
    torch.testing.assert_close(model[0](inputs.to(device)).cpu(), expected)
    assert calls == ["target"]
    assert not isinstance(model[0]._parameters, OffloadCache)
    assert not source._parameters  # Retained parents no longer keep the real tensors.
    assert not source._buffers
    subgraph_offload_modules({"0": model[0]}, kwargs)
    assert isinstance(model[0]._parameters, OffloadCache)
    torch.testing.assert_close(model[0](inputs.to(device)).cpu(), expected)
    assert calls == ["target", "target"]


@pytest.mark.parametrize("offload_device", ["cpu", "disk"])
def test_onload_reuses_shared_source_cache_entries(
    tmp_path, monkeypatch, offload_device
):
    model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 4))
    scheme = QuantizationScheme(
        targets=["Linear"], weights=QuantizationArgs(num_bits=8, strategy="channel")
    )
    for module in model:
        initialize_module_for_quantization(module, scheme)
        with torch.no_grad():
            module.weight_scale.fill_(0.125)
        module.register_buffer("position", torch.arange(4.0))
        offload_module(
            module,
            onload_device="cpu",
            offload_device=offload_device,
            **({"offload_dir": tmp_path} if offload_device == "disk" else {}),
        )
    shared = []
    # Model a checkpoint with shared backing entries, including disk placeholders.
    for state_name, names in (
        ("_parameters", ("weight", "weight_scale")),
        ("_buffers", ("position",)),
    ):
        first, second = (getattr(module, state_name) for module in model)
        for name in names:
            second.offloaded_values[name] = first.offloaded_values[name]
            shared.append(first.offloaded_values[name])
    handler = RestructureHandler(model)
    handler.convert_model_to_meta()
    handler.apply_restructuring()
    for module in model:
        initialize_module_for_quantization(module, scheme)
    assert model[0].weight_scale is not model[1].weight_scale
    cache_cls = type(handler.mapping[model[0]]["source"]._parameters)
    onload = cache_cls.onload
    reads = []

    def count_onload(cache, value):
        reads.append(value)
        return onload(cache, value)

    monkeypatch.setattr(cache_cls, "onload", count_onload)
    onload_and_restructure_modules(
        {"0": model[0], "1": model[1]}, handler, torch.device("cpu")
    )
    assert all(sum(value is tensor for value in reads) == 1 for tensor in shared)
    assert not OffloadCache.keep_onloaded_values
    assert model[0].weight is model[1].weight
    assert model[0].weight_scale is model[1].weight_scale
    assert model[0].position is model[1].position
    for module in model:
        torch.testing.assert_close(module.weight_scale, torch.full((4, 1), 0.125))
        torch.testing.assert_close(module.position, torch.arange(4.0))


@pytest.mark.parametrize("kind", ["linear", "moe", "offset_norm"])
def test_onload_releases_sources_except_norms_owned_by_restore(kind):
    config = Qwen3MoeConfig(
        hidden_size=4, moe_intermediate_size=8, num_experts=2, num_experts_per_tok=1
    )
    layer = {
        "linear": lambda: torch.nn.Linear(4, 4),
        "moe": lambda: Qwen3MoeExperts(config),
        "offset_norm": lambda: Gemma2RMSNorm(4, eps=1e-6),
    }[kind]()
    model = torch.nn.Sequential(layer)
    model.config = config
    set_onload_device(model, torch.device("cpu"))
    handler = RestructureHandler(model)
    handler.convert_model_to_meta()
    handler.apply_restructuring()
    target = model[0]
    entry = handler.mapping[target]
    source_ref = ref(entry["source"])
    onload_and_restructure_modules({"0": target}, handler, torch.device("cpu"))
    del layer
    # Bound forwards can form cycles; verify collection after the onload call
    # releases its local references, even while this test retains the entry.
    gc.collect()
    assert "source" not in entry
    assert target not in handler.mapping
    if kind == "offset_norm":
        restructure = entry["restructures"][-1]
        assert restructure.original_modules[target] is source_ref()
        assert not source_ref().weight.is_meta
        handler.restore_modules({"0": target})
        assert model[0] is source_ref()
        assert not restructure.original_modules
        torch.testing.assert_close(model[0].weight, torch.zeros(4))
    else:
        assert source_ref() is None


def test_restore_only_updates_supplied_modules_and_their_aliases():
    model = torch.nn.Sequential(Gemma2RMSNorm(4), Gemma2RMSNorm(4))
    set_onload_device(model, torch.device("cpu"))
    handler = RestructureHandler(model)
    handler.convert_model_to_meta()
    handler.apply_restructuring()
    first, second = model
    first_source = handler.mapping[first]["source"]
    second_source = handler.mapping[second]["source"]
    onload_and_restructure_modules(
        dict(model.named_modules()), handler, torch.device("cpu")
    )
    assert not handler.mapping

    modules = {"0": first, "alias": first}
    handler.restore_modules(modules)
    assert model[0] is first_source
    assert model[1] is second
    assert modules == {"0": first_source, "alias": first_source}

    handler.restore_modules({"1": second})
    assert model[1] is second_source


@pytest.mark.parametrize("offload_device", ["cpu", "disk"])
def test_onload_preserves_checkpoint_qparams_and_materializes_new_qparams(
    tmp_path, offload_device
):
    model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 4))
    scheme = QuantizationScheme(
        targets=["Linear"],
        weights=QuantizationArgs(num_bits=4, strategy="channel"),
        input_activations=QuantizationArgs(num_bits=8, strategy="tensor"),
    )
    initialize_module_for_quantization(model[0], scheme)
    with torch.no_grad():
        model[0].weight_scale.fill_(0.125)
        model[0].weight_zero_point.fill_(3)
    # Activation qparams are new recipe state, absent from the checkpoint.
    del model[0].input_scale
    del model[0].input_zero_point
    for module in model:
        offload_module(
            module,
            onload_device="cpu",
            offload_device=offload_device,
            **({"offload_dir": tmp_path} if offload_device == "disk" else {}),
        )
    handler = RestructureHandler(model)
    handler.convert_model_to_meta()
    handler.apply_restructuring()
    for module in model:
        initialize_module_for_quantization(module, scheme)
    # A persistent container must not materialize its future subgraphs' qparams.
    onload_and_restructure_modules({"": model}, handler, torch.device("cpu"))
    assert all(param.is_meta for param in model.parameters())
    onload_and_restructure_modules({"0": model[0]}, handler, torch.device("cpu"))

    assert all(param.device.type == "cpu" for param in model[0].parameters())
    torch.testing.assert_close(model[0].weight_scale, torch.full((4, 1), 0.125))
    torch.testing.assert_close(
        model[0].weight_zero_point, torch.full_like(model[0].weight_zero_point, 3)
    )
    torch.testing.assert_close(model[0].input_scale, torch.ones(1))
    torch.testing.assert_close(
        model[0].input_zero_point, torch.zeros_like(model[0].input_zero_point)
    )
    assert all(param.is_meta for param in model[1].parameters())


@pytest.mark.parametrize("offload_device", ["cpu", "disk"])
def test_persistent_container_leaves_future_subgraph_sources_offloaded(
    tmp_path, offload_device
):
    model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.SiLU())
    device = torch.device("cuda:0" if torch.accelerator.is_available() else "cpu")
    expected = model(torch.ones(2, 4)).detach()
    offload_module(
        model[0],
        onload_device=device,
        offload_device=offload_device,
        **({"offload_dir": tmp_path} if offload_device == "disk" else {}),
    )
    set_onload_device(model, device)
    handler = RestructureHandler(model)
    handler.convert_model_to_meta()
    handler.apply_restructuring()
    source = handler.mapping[model[0]]["source"]
    cache = source._parameters

    # Tracing can inline a container, leaving it outside its children's graphs.
    subgraph_stage_modules({"": model}, handler)
    assert not cache.is_staged
    onload_and_restructure_modules({"": model}, handler, device)
    assert source._parameters is cache
    assert model[0].weight.is_meta

    modules = {"0": model[0], "1": model[1]}
    kwargs = onload_and_restructure_modules(modules, handler, device)
    assert str(kwargs["0"]["offload_device"]) == offload_device
    assert kwargs["1"]["onload_device"] == device
    subgraph_offload_modules(modules, kwargs)
    torch.testing.assert_close(model(torch.ones(2, 4)).cpu(), expected)


def test_imatrix_statistics_stay_real_during_materialization_and_offload():
    model = torch.nn.Linear(4, 4)
    device = get_main_device()
    set_onload_device(model, device)
    handler = RestructureHandler(model)
    handler.convert_model_to_meta()
    handler.apply_restructuring()
    observer = Observer.load_from_registry(
        "imatrix_mse",
        base_name="weight",
        args=QuantizationArgs(num_bits=4, strategy="channel"),
    )
    model.register_module("weight_observer", observer)
    observer.attach(model)
    importance_sum, count = observer._imatrix_sum, observer._imatrix_count
    assert importance_sum.device == count.device == device
    kwargs = onload_and_restructure_modules({"": model}, handler, device)
    assert model.weight_observer is observer
    assert observer._imatrix_sum is importance_sum
    assert observer._imatrix_count is count
    assert observer._imatrix_count.item() == 0
    model(torch.ones(3, 4, device=device))
    assert observer._imatrix_count.item() == 3
    torch.testing.assert_close(
        observer._imatrix_sum, torch.full((4,), 3.0, device=device)
    )
    subgraph_offload_modules(dict(model.named_modules()), kwargs)
    assert observer._imatrix_sum is importance_sum
    assert observer._imatrix_count is count
    assert not dict(observer.named_buffers())
    assert not dict(observer.named_parameters())
    assert observer._imatrix_sum.dtype == torch.float32
    assert observer._imatrix_count.dtype == torch.int64
    assert not observer.state_dict()


@pytest.mark.parametrize("staged", [False, True])
@pytest.mark.parametrize("offload_device", ["cpu", "disk"])
def test_norm_restore_updates_same_mapping_before_offload(
    staged, offload_device, tmp_path
):
    model = torch.nn.Module()
    model.norm = Gemma2RMSNorm(4, eps=1e-5).eval()
    model.norm.weight = torch.nn.Parameter(torch.arange(4.0))
    model.alias = model.norm
    expected = model.norm.weight.detach().clone() + 2
    offload_module(
        model.norm,
        onload_device="cpu",
        offload_device=offload_device,
        **({"offload_dir": tmp_path} if offload_device == "disk" else {}),
    )
    device = torch.device("cpu")
    set_onload_device(model, device)
    handler = RestructureHandler(model)
    if staged:
        subgraph_stage_modules(dict(model.named_modules()), handler)
    original_norm = model.norm
    handler.convert_model_to_meta()
    assert model.norm is original_norm
    assert original_norm.weight.is_meta
    handler.apply_restructuring()
    target = model.norm
    assert model.alias is target
    entry = handler.mapping[target]
    source = entry["source"]
    modules = {"norm": target}
    offload_kwargs = onload_and_restructure_modules(modules, handler, device)
    assert "source" not in entry
    assert original_norm.weight.is_meta
    with torch.no_grad():
        target.weight.add_(2)
    handler.restore_modules(modules)
    restored = model.norm
    assert isinstance(restored, Gemma2RMSNorm)
    assert restored is source
    assert model.alias is restored
    assert modules["norm"] is restored
    assert restored.eps == 1e-5
    assert not restored.training
    assert not isinstance(restored._parameters, OffloadCache)
    torch.testing.assert_close(restored.weight, expected)
    inputs = torch.ones(2, 4)
    outputs = restored(inputs)
    torch.testing.assert_close(outputs, inputs * (1 + expected) / (1 + 1e-5) ** 0.5)
    assert target not in handler.mapping
    subgraph_offload_modules(modules, offload_kwargs)
    assert isinstance(restored._parameters, OffloadCache)
    assert str(restored._parameters.offload_device) == offload_device
    assert restored._parameters.onload_device == device
    if offload_device == "disk":
        assert restored._parameters.offload_dir == tmp_path
    torch.testing.assert_close(restored.weight, expected)


@pytest.mark.parametrize("offload_device", ["cpu", "disk"])
def test_datafree_offloads_materialized_expert_children(tmp_path, offload_device):
    model = AutoModelForCausalLM.from_config(
        Qwen3MoeConfig(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            moe_intermediate_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=8,
            num_experts=2,
            num_experts_per_tok=1,
        ),
        attn_implementation="eager",
    )
    reference = copy.deepcopy(model)
    linearize_moe(reference)
    for module in model.modules():
        offload_module(
            module,
            onload_device="cpu",
            offload_device=offload_device,
            **({"offload_dir": tmp_path} if offload_device == "disk" else {}),
        )
    set_onload_device(model, torch.device("cpu"))
    handler = RestructureHandler(model)
    handler.convert_model_to_meta()
    handler.apply_restructuring()
    experts = model.model.layers[0].mlp.experts
    assert experts in handler.mapping
    assert experts[0].gate_proj not in handler.mapping

    assert all(
        not isinstance(module._parameters, OffloadCache) for module in model.modules()
    )
    with create_session() as session:
        session.initialize(model=model, start=-1)
        DataFreePipeline()(model, None, DatasetArguments(), handler)
        assert not handler.mapping
        session.finalize()

    for module in experts.modules():
        assert isinstance(module._parameters, OffloadCache)
        assert str(module._parameters.offload_device) == offload_device
    torch.testing.assert_close(
        {name: value.cpu() for name, value in model.state_dict().items()},
        {name: value.cpu() for name, value in reference.state_dict().items()},
        rtol=0,
        atol=0,
    )
