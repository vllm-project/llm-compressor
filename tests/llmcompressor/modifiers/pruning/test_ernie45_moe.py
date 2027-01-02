"""Regression tests for ERNIE-4.5-MoE's nested router correction bias."""

import json
import random

import pytest
import torch
from safetensors import safe_open
from torch.utils.data import DataLoader
from transformers import Ernie4_5_MoeConfig, Ernie4_5_MoeForCausalLM

from llmcompressor import oneshot
from llmcompressor.core import create_session
from llmcompressor.modeling.restructures.moe.linearize import repack_moe
from llmcompressor.modifiers.pruning.hope import HOPEPruningModifier
from llmcompressor.modifiers.pruning.mone import MoNePruningModifier
from llmcompressor.modifiers.pruning.razor import RazorPruningModifier
from llmcompressor.modifiers.pruning.reap import REAPPruningModifier


@pytest.fixture
def ernie_model(monkeypatch, tmp_path, request):
    # The sequential tracer also draws from Python's global RNG.
    random_state = random.getstate()
    request.addfinalizer(lambda: random.setstate(random_state))
    monkeypatch.setenv("TOKENIZERS_PARALLELISM", "false")
    monkeypatch.setattr(torch.accelerator, "is_available", lambda: False)
    monkeypatch.setattr(torch.mps, "is_available", lambda: False)
    with create_session(), torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.default_generator.manual_seed(42)
        config = Ernie4_5_MoeConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=3,
            num_attention_heads=4,
            num_key_value_heads=2,
            moe_layer_start_index=1,
            moe_layer_end_index=2,
            moe_intermediate_size=16,
            moe_num_experts=8,
            moe_num_shared_experts=2,
            moe_k=2,
            tie_word_embeddings=False,
            use_cache=False,
            attn_implementation="eager",
        )
        # oneshot validates the original on-disk configuration.
        config.save_pretrained(tmp_path / "source")
        config.name_or_path = str(tmp_path / "source")
        yield Ernie4_5_MoeForCausalLM(config).eval()


@pytest.mark.unit
@pytest.mark.parametrize(
    "modifier_cls",
    [
        REAPPruningModifier,
        RazorPruningModifier,
        HOPEPruningModifier,
        MoNePruningModifier,
    ],
    ids=["reap", "razor", "hope", "mone"],
)
def test_ernie45_pruning_preserves_router_bias(ernie_model, modifier_cls, tmp_path):
    model = ernie_model
    total = model.config.moe_num_experts
    retained = total // 2
    is_mone = modifier_cls is MoNePruningModifier
    width = total if is_mone else retained

    # The default all-zero bias would conceal a missing MoNe permutation.
    original = {}
    for index in (1, 2):
        gate = model.model.layers[index].mlp.gate
        bias = torch.arange(1, total + 1, dtype=torch.float32).unsqueeze(0)
        bias *= 0.001 * index
        with torch.no_grad():
            gate.moe_statics.e_score_correction_bias.copy_(bias)
        original[index] = (gate.weight.detach().clone(), bias)

    samples = [
        {"input_ids": torch.randint(3, model.config.vocab_size, (16,))}
        for _ in range(4)
    ]
    oneshot(
        model=model,
        processor=object(),  # already tokenized
        dataset=DataLoader(samples, batch_size=1),
        recipe=modifier_cls(sparsity=0.5),
        pipeline="sequential",
        moe_calibrate_all_experts=False,
        propagate_error=True,
    )

    with torch.no_grad():
        logits = model(input_ids=samples[0]["input_ids"].unsqueeze(0)).logits
    assert torch.isfinite(logits).all()

    expected_routers = {}
    permuted = False
    for index, (weight, bias) in original.items():
        mlp = model.model.layers[index].mlp
        assert mlp.shared_experts is not None
        assert mlp.experts.num_experts == retained
        # Recover the order independently from exact copies of the router rows.
        rows = mlp.gate.weight.detach()
        assert rows.shape == (width, model.config.hidden_size)
        matches = (rows[:, None] == weight[None, :]).all(dim=-1)
        assert (matches.sum(dim=1) == 1).all()
        order = matches.long().argmax(dim=1)
        assert order.unique().numel() == width
        if is_mone and not torch.equal(order, torch.arange(total)):
            permuted = True
        expected = bias[:, order]
        actual = mlp.gate.moe_statics.e_score_correction_bias
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        expected_routers[index] = (weight[order], expected)

    if is_mone:
        assert permuted, "Expected MoNe to reorder at least one layer"

    repack_moe(model)
    model.save_pretrained(tmp_path)
    config = json.loads((tmp_path / "config.json").read_text())
    assert config["moe_num_experts"] == total
    sparsity = config["quantization_config"]["moe_sparsity_config"]
    assert sparsity["method"] == ("novice" if is_mone else "prune")
    assert sparsity["num_experts"] == [None, retained, retained]
    with safe_open(tmp_path / "model.safetensors", framework="pt") as checkpoint:
        for index, (weight, bias) in expected_routers.items():
            prefix = f"model.layers.{index}.mlp"
            saved_weight = checkpoint.get_tensor(f"{prefix}.gate.weight")
            saved_bias = checkpoint.get_tensor(
                f"{prefix}.moe_statics.e_score_correction_bias"
            )
            torch.testing.assert_close(saved_weight, weight, rtol=0, atol=0)
            torch.testing.assert_close(saved_bias, bias, rtol=0, atol=0)
            if is_mone:
                novices = checkpoint.get_tensor(f"{prefix}.experts.novices")
                assert novices.shape == (total - retained, model.config.hidden_size)
