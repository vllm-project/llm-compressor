# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from copy import deepcopy
from unittest.mock import Mock

import pytest
import torch
from compressed_tensors import ModelCompressor
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, Qwen3Config, Qwen3ForCausalLM

from examples.quantization_w4a16 import qwen3_normsub as ns
from llmcompressor import create_session


@pytest.fixture
def tiny_qwen(tmp_path):
    config = Qwen3Config(
        vocab_size=64,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=64,
        attn_implementation="eager",
    )
    config.save_pretrained(tmp_path / "source")
    config.name_or_path = str(tmp_path / "source")
    with torch.random.fork_rng(devices=[]), create_session():
        torch.manual_seed(7)
        model = Qwen3ForCausalLM(config).eval()
        tokens = [torch.randint(0, 64, (1, 32)) for _ in range(3)]
        yield model, tokens


def test_post_preserves_packed_checkpoint(tiny_qwen, tmp_path):
    teacher, tokens = tiny_qwen
    original = {k: v.clone() for k, v in teacher.state_dict().items()}
    student = ns.quantize(teacher, Mock(), tokens, mode="baseline")
    # Compare against the same GPTQ pass, not a second calibration run.
    baseline = deepcopy(student)
    ModelCompressor.from_pretrained_model(baseline).compress_model(baseline)
    base = {k: v.cpu() for k, v in baseline.state_dict().items()}
    scales = ns._scales(student)
    assert len(scales) == 3
    before = {k: v.clone() for k, v in student.state_dict().items()}
    teacher.to(student.device)
    values = ns._fit(student, teacher, iter(tokens), steps=2, lr=0.01)
    ns._transfer(student, values)
    changed = {
        k for k, v in student.state_dict().items() if not torch.equal(before[k], v)
    }
    assert changed == scales.keys()
    for key, value in teacher.state_dict().items():
        assert torch.equal(value.cpu(), original[key])

    with torch.no_grad():
        expected = student(tokens[0].to(student.device), use_cache=False).logits.cpu()
    student.save_pretrained(tmp_path / "post", save_compressed=True)
    saved = load_file(tmp_path / "post" / "model.safetensors")
    config = json.loads((tmp_path / "post" / "config.json").read_text())
    quant = config["quantization_config"]
    assert quant["quant_method"] == "compressed-tensors"
    assert quant["format"] == "pack-quantized"
    assert quant["config_groups"]
    for group in quant["config_groups"].values():
        assert group["weights"]["num_bits"] == 4
        assert group["weights"]["group_size"] == 128
        assert group.get("input_activations") is None
    packed = [v for k, v in saved.items() if k.endswith(".weight_packed")]
    assert len(packed) == 7 and all(v.dtype == torch.int32 for v in packed)
    for key in scales:
        assert torch.equal(saved[key], values[key].cpu())

    assert base.keys() == saved.keys()
    assert all(base[k].dtype == saved[k].dtype for k in base)
    assert {k for k in saved if not torch.equal(saved[k], base[k])} == changed

    restored = AutoModelForCausalLM.from_pretrained(
        tmp_path / "post",
        dtype="auto",
        local_files_only=True,
        attn_implementation="eager",
        use_kernels=False,
    ).to(student.device)
    with torch.no_grad():
        actual = restored(tokens[0].to(restored.device), use_cache=False).logits.cpu()
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("mode", ["pre", "post", "full"])
def test_stages(tiny_qwen, monkeypatch, mode):
    teacher, tokens = tiny_qwen
    teacher.to(torch.bfloat16)
    original = {k: v.clone() for k, v in teacher.state_dict().items()}
    gptq, fit = ns._gptq, ns._fit
    inputs, updates = [], []

    def record_gptq(model, *args):
        inputs.append({k: v.cpu().clone() for k, v in model.state_dict().items()})
        return gptq(model, *args)

    def record_fit(*args):
        updates.append(fit(*args))
        return updates[-1]

    monkeypatch.setattr(ns, "_gptq", record_gptq)
    monkeypatch.setattr(ns, "_fit", record_fit)
    result = ns.quantize(teacher, Mock(), tokens, mode, steps=1, lr=0.01)
    assert len(inputs) == (1 if mode == "post" else 2)
    assert len(updates) == (2 if mode == "full" else 1)
    assert not any(p.requires_grad for p in result.parameters())
    for key, value in original.items():
        assert torch.equal(value, inputs[0][key])
        if mode != "post":
            assert torch.equal(inputs[1][key], updates[0].get(key, value).cpu())
        assert torch.equal(teacher.state_dict()[key].cpu(), value)
    for key, value in ns._scales(result).items():
        assert torch.equal(value, updates[-1][key])
        assert not torch.equal(value.cpu(), original[key])


def test_nonfinite_target_does_not_commit_partial_fit(tiny_qwen):
    teacher, tokens = tiny_qwen
    student = ns.quantize(teacher, Mock(), tokens, mode="baseline")
    teacher.to(student.device)
    before = {k: v.clone() for k, v in student.state_dict().items()}

    def batches():
        yield tokens[0]
        with torch.no_grad():
            teacher.model.norm.weight.fill_(float("nan"))
        yield tokens[1]

    with pytest.raises(FloatingPointError, match="step 2"):
        ns._fit(student, teacher, batches(), steps=2, lr=0.01)
    for key, value in student.state_dict().items():
        assert torch.equal(value, before[key])
    assert student.model.layers[0].self_attn.q_proj.quantization_enabled


def test_invalid_data(tiny_qwen):
    teacher, _ = tiny_qwen
    with pytest.raises(ValueError, match="unpadded"):
        ns.quantize(teacher, Mock(), [torch.ones(1, 1, dtype=torch.long)])
    with pytest.raises(ValueError, match="unquantized"):
        teacher.config.quantization_config = {"quant_method": "compressed-tensors"}
        ns.quantize(teacher, Mock(), [])


def test_local_cli(tiny_qwen, tmp_path, monkeypatch):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import AutoTokenizer, PreTrainedTokenizerFast

    teacher, _ = tiny_qwen
    source, output = tmp_path / "source", tmp_path / "result"
    teacher.to(torch.bfloat16).save_pretrained(source)
    raw = Tokenizer(WordLevel({str(i): i for i in range(64)}, unk_token="0"))
    raw.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=raw, unk_token="0")
    tokenizer.save_pretrained(source)
    data = tmp_path / "tokens.txt"
    data.write_text("1 2 3 4 5 6 7 8\n2 4 3 6 5 8 7 9\n", encoding="utf-8")
    monkeypatch.setattr(
        "sys.argv",
        [
            "qwen3_normsub.py",
            "--mode",
            "full",
            "--model",
            str(source),
            "--data",
            str(data),
            "--output",
            str(output),
            "--samples",
            "2",
            "--steps",
            "1",
            "--lr",
            "0.01",
        ],
    )
    ns.main()
    tokenizer = AutoTokenizer.from_pretrained(output, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        output,
        local_files_only=True,
        dtype="auto",
        use_kernels=False,
    )
    ids = tokenizer("1 2 3 4", return_tensors="pt").input_ids
    assert ids.tolist() == [[1, 2, 3, 4]]
    with torch.no_grad():
        assert model(ids, use_cache=False).logits.isfinite().all()
    with pytest.raises(SystemExit):
        ns.main()
