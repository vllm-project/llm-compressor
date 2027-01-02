from unittest.mock import patch

import pytest
import torch
from torch.utils.data import DataLoader
from transformers import AutoConfig, AutoModelForCausalLM

from llmcompressor import oneshot
from llmcompressor.modifiers.transform.smoothquant import SmoothQuantModifier


@pytest.fixture(autouse=True)
def _cpu_and_seed(monkeypatch):
    monkeypatch.setenv("TOKENIZERS_PARALLELISM", "false")
    with (
        torch.random.fork_rng(devices=[]),
        patch(
            "llmcompressor.entrypoints.oneshot.get_main_device",
            return_value=torch.device("cpu"),
        ),
        patch(
            "llmcompressor.pipelines.sequential.pipeline.get_main_device",
            return_value=torch.device("cpu"),
        ),
    ):
        torch.random.default_generator.manual_seed(42)
        yield


def _tiny_model(tmp_path, model_type, **kwargs):
    if model_type != "phi":
        kwargs["num_experts_per_tok"] = 2
    config = AutoConfig.for_model(
        model_type,
        vocab_size=64,
        bos_token_id=1,
        eos_token_id=2,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        use_cache=False,
        **kwargs,
    )
    # oneshot validates the on-disk config even for an in-memory model.
    config.save_pretrained(tmp_path)
    config.name_or_path = str(tmp_path)
    model = AutoModelForCausalLM.from_config(
        config, attn_implementation="eager", dtype=torch.float32
    ).eval()
    # Exercise nonzero norm biases and break ties in initially uniform routers.
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(0.02 * torch.randn_like(parameter))
    return model


def _smooth(model, modifier):
    samples = [{"input_ids": torch.randint(3, 64, (16,))} for _ in range(2)]
    oneshot(
        model=model,
        processor=object(),  # Already tokenized.
        dataset=DataLoader(samples),
        recipe=modifier,
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    "model_type,kwargs",
    [
        ("minimax_m2", dict(num_local_experts=4, head_dim=8, intermediate_size=32)),
        ("olmoe", dict(num_experts=4, intermediate_size=32)),
        ("solar_open", dict(n_routed_experts=4, head_dim=8, moe_intermediate_size=16)),
        (
            "exaone_moe",
            dict(
                num_experts=4,
                first_k_dense_replace=1,
                intermediate_size=32,
                moe_intermediate_size=16,
            ),
        ),
        (
            "afmoe",
            dict(
                num_experts=4,
                num_dense_layers=1,
                head_dim=8,
                intermediate_size=32,
                moe_intermediate_size=16,
            ),
        ),
        ("phi", dict(intermediate_size=32)),
        pytest.param(
            "phi", dict(intermediate_size=32, qk_layernorm=True), id="phi-qk-layernorm"
        ),
    ],
)
@torch.no_grad()
def test_smoothquant_preserves_logits(tmp_path, model_type, kwargs):
    model = _tiny_model(tmp_path, model_type, **kwargs)
    input_ids = torch.randint(3, 64, (2, 16))
    before = model(input_ids).logits

    projections = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"]
    if model_type == "phi":
        projections.append("mlp.fc1")
        unchanged = [f"{name}.bias" for name in projections]
    elif model_type == "afmoe":
        projections.append("self_attn.gate_proj")
        unchanged = ["pre_mlp_layernorm.weight"]
    else:
        unchanged = ["post_attention_layernorm.weight"]
    changed = ["input_layernorm.weight", *(f"{name}.weight" for name in projections)]
    if model_type == "phi":
        changed.append("input_layernorm.bias")

    original = {}
    for i, layer in enumerate(model.model.layers):
        names = changed + unchanged
        # EXAONE MoE and AFMoE start with dense layers that have no router.
        if hasattr(layer.mlp, "gate"):
            names.append("mlp.gate.weight")
        if hasattr(layer.mlp, "router"):
            names.append("mlp.router.gate.weight")
        for name in names:
            original[i, name] = layer.get_parameter(name).clone()

    _smooth(model, SmoothQuantModifier())

    after = model(input_ids).logits
    relative_error = (after - before).norm() / before.norm()
    assert relative_error < 1e-5
    assert torch.equal(after.argmax(-1), before.argmax(-1))
    for (i, name), weight in original.items():
        current = model.model.layers[i].get_parameter(name)
        if name in changed:
            assert not torch.equal(current, weight), f"layers.{i}.{name}"
        else:
            assert torch.equal(current, weight), f"layers.{i}.{name}"


@pytest.mark.unit
@pytest.mark.parametrize(
    "options,expected_changes",
    [
        pytest.param({"mappings": []}, [False, False], id="empty-mappings"),
        pytest.param(
            {
                "mappings": [
                    (
                        [
                            r"re:model\.layers\.0\.self_attn\.[qkv]_proj$",
                            "model.layers.0.mlp.fc1",
                        ],
                        "model.layers.0.input_layernorm",
                    )
                ]
            },
            [True, False],
            id="explicit-first-layer",
        ),
        pytest.param(
            {"ignore": [r"re:model\.layers\.0\..*", "model.layers.1.self_attn.q_proj"]},
            [False, True],
            id="only-fully-ignored-mappings-are-skipped",
        ),
    ],
)
def test_phi_respects_mappings_and_ignore(tmp_path, options, expected_changes):
    model = _tiny_model(tmp_path, "phi", intermediate_size=32)
    layers = model.model.layers
    original = [layer.self_attn.q_proj.weight.detach().clone() for layer in layers]

    _smooth(model, SmoothQuantModifier(**options))

    assert [
        not torch.equal(layer.self_attn.q_proj.weight, weight)
        for layer, weight in zip(layers, original)
    ] == expected_changes
