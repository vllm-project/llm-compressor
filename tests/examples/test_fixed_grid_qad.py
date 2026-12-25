"""Test fixed-grid distillation on a two-layer Qwen3 model on CPU."""

import importlib
import json
from pathlib import Path

import pytest
import torch
from datasets import Dataset
from safetensors.torch import load_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

from llmcompressor import oneshot
from llmcompressor.modifiers.gptq import GPTQModifier


@pytest.fixture
def grid(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[2] / "examples/qad")
    )
    return importlib.import_module("fixed_grid")


@pytest.fixture(params=[(4, "group"), (8, "channel")], ids=["w4-group", "w8-channel"])
def checkpoints(request, tmp_path, monkeypatch):
    # Keep GPTQ on CPU. MPS lacks cholesky_inverse on PyTorch 2.10.
    monkeypatch.setattr(torch.mps, "is_available", lambda: False)
    monkeypatch.setattr(torch.accelerator, "is_available", lambda: False)
    bits, strategy = request.param
    torch.manual_seed(42)
    baseline = tmp_path / "gptq"
    config_dir = tmp_path / "config"
    config_dir.mkdir(parents=True)
    backend = Tokenizer(
        WordLevel(
            {"[PAD]": 0, "a": 3, "b": 4, "c": 5, "[UNK]": 1, "d": 2}, unk_token="[UNK]"
        )
    )
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="[PAD]")
    ids = torch.randint(3, 64, (4, 16))
    data = Dataset.from_dict(
        {"input_ids": ids.tolist(), "attention_mask": [[1] * 16] * 4}
    )
    model = (
        Qwen3ForCausalLM(
            Qwen3Config(
                vocab_size=64,
                hidden_size=128,
                intermediate_size=256,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=32,
            )
        )
        .to(torch.bfloat16)
        .eval()
    )
    model.config._attn_implementation = "eager"
    model.config.dtype = torch.bfloat16
    model.config.name_or_path = str(config_dir)
    inputs = ids[:1]
    model.save_pretrained(config_dir)
    tokenizer.save_pretrained(config_dir)
    weight_settings = dict(num_bits=bits, type="int", symmetric=True, strategy=strategy)
    if strategy == "group":
        weight_settings["group_size"] = 128
    oneshot(
        model=model,
        processor=tokenizer,
        dataset=data,
        recipe=GPTQModifier(
            config_groups={
                "group_0": dict(targets=["Linear"], weights=weight_settings)
            },
            actorder="static",
            ignore=["lm_head"],
        ),
        pipeline="sequential",
        sequential_targets=["Qwen3DecoderLayer"],
        sequential_offload_device="cpu",
        num_calibration_samples=4,
        batch_size=1,
    )
    model.save_pretrained(baseline, save_compressed=True, save_original_format=False)
    tokenizer.save_pretrained(baseline)
    return config_dir, baseline, inputs


def test_fixed_grid_round_trip(grid, checkpoints, tmp_path):
    config_dir, baseline, inputs = checkpoints
    device = torch.device("cpu")
    teacher = grid.load_model(config_dir, device)
    packed = load_file(baseline / "model.safetensors")
    student, layers = grid.prepare_student(baseline, device)
    assert len(layers) == 14
    with torch.no_grad():
        original = grid.log_probs(
            grid.load_model(baseline, device, packed=True), inputs
        )
        assert torch.equal(grid.log_probs(student, inputs), original)

    zero = tmp_path / "zero"
    grid.export(baseline, zero, layers)
    zero_tensors = load_file(zero / "model.safetensors")
    assert zero_tensors.keys() == packed.keys()
    assert all(torch.equal(zero_tensors[k], v) for k, v in packed.items())

    with torch.no_grad():
        restored = grid.load_model(zero, device, packed=True)
        assert torch.equal(grid.log_probs(restored, inputs), original)
    params = [layer.shadow for layer in layers.values()]
    assert {p for p in student.parameters() if p.requires_grad} == set(params)
    optimizer = torch.optim.AdamW(params, lr=0.01, weight_decay=0)
    assert grid.train_step(teacher, student, inputs, optimizer) > 0
    for param in params:
        assert param.grad is not None
        assert torch.isfinite(param.grad).all() and param.grad.count_nonzero() > 0

    with pytest.raises(FileExistsError):
        grid.export(baseline, zero, layers)
    trained = tmp_path / "trained"
    grid.export(baseline, trained, layers)
    result = load_file(trained / "model.safetensors")
    assert result.keys() == packed.keys()
    assert any(not torch.equal(result[k], packed[k]) for k in layers)
    assert all(torch.equal(result[k], packed[k]) for k in packed.keys() - layers.keys())
    reloaded = grid.load_model(trained, device, packed=True)
    with torch.no_grad():
        assert torch.equal(
            grid.log_probs(student, inputs), grid.log_probs(reloaded, inputs)
        )


def test_fixed_grid_cli(grid, checkpoints, tmp_path):
    config_dir, baseline, _ = checkpoints
    text = tmp_path / "train.txt"
    text.write_text("a b c d\n")
    output = tmp_path / "cli"
    grid.main(
        [
            "--teacher",
            str(config_dir),
            "--student",
            str(baseline),
            "--text",
            str(text),
            "--output",
            str(output),
            "--device",
            "cpu",
            "--lr",
            "0.01",
        ]
    )
    saved = load_file(output / "model.safetensors")
    packed = load_file(baseline / "model.safetensors")
    assert any(
        not torch.equal(saved[k], v)
        for k, v in packed.items()
        if k.endswith(".weight_packed")
    )
    assert (output / "tokenizer.json").is_file()


def test_reject_asymmetric_weights(grid, tmp_path):
    weights = dict(
        num_bits=4, type="int", symmetric=False, strategy="group", group_size=128
    )
    config = {
        "format": "pack-quantized",
        "config_groups": {"linear": dict(targets=["Linear"], weights=weights)},
    }
    (tmp_path / "config.json").write_text(json.dumps({"quantization_config": config}))
    with pytest.raises(ValueError, match="Expected symmetric"):
        grid.weight_args(tmp_path)
