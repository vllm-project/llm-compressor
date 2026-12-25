import datetime
import os
import time

import pytest
import torch
import torch.distributed as dist
from accelerate import dispatch_model
from accelerate.accelerator import get_state_dict_offloaded_model
from compressed_tensors.compressors.format import infer_model_format
from compressed_tensors.distributed import is_source_process
from compressed_tensors.offload import disable_onloading, set_onload_device
from compressed_tensors.offload.cache import CPUCache
from compressed_tensors.quantization import (
    QuantizationConfig,
    QuantizationStatus,
    quantize,
)
from torch import nn
from transformers import AutoModelForCausalLM, LlamaConfig, LlamaForCausalLM

from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import QuantizationModifier
from llmcompressor.transformers.compression.compressed_tensors_utils import (
    _retie_embeddings,
    modify_save_pretrained,
    suspend_distributed_timeout,
)
from llmcompressor.utils import untie_word_embeddings
from tests.testing_utils import requires_gpu, torchrun


@requires_gpu
def test_quant_model_compressed(tmp_path):
    """Test that models are compressed after saving"""
    recipe_str = (
        "tests/llmcompressor/transformers/compression/recipes/new_quant_simple.yaml"
    )
    model_path = "nm-testing/tinysmokellama-3.2"
    dataset = "open_platypus"
    num_calibration_samples = 16
    splits = f"train[:{num_calibration_samples}]"

    # create a compressed
    model = oneshot(
        model=model_path,
        dataset=dataset,
        num_calibration_samples=num_calibration_samples,
        recipe=recipe_str,
        splits=splits,
        output_dir=(tmp_path / "compressed"),  # save to trigger compression
    )

    # assert compressed
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear) and name != "lm_head":
            assert module.weight.dtype == torch.int8, name


@pytest.mark.parametrize(
    "offload,dtype,tie_word_embeddings,device",
    [
        # dtype
        (False, torch.float16, False, "cpu"),
        (False, torch.float16, True, "cpu"),
        (False, torch.float32, False, "cpu"),
        (False, torch.float32, True, "cpu"),
        # offloading
        (True, torch.float16, False, "cpu"),
        (True, torch.float32, False, "cpu"),
        (True, torch.float16, True, "cpu"),
        (True, torch.float32, True, "cpu"),
    ],
)
def test_model_reload(offload, dtype, tie_word_embeddings, device, tmp_path):
    model_path = "nm-testing/tinysmokellama-3.2"
    save_path = tmp_path / "save_path"

    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=dtype)
    if offload:
        model = dispatch_model(model, {"": device}, force_hooks=True)
    else:
        model = model.to(device)

    if not tie_word_embeddings:
        untie_word_embeddings(model)

    modify_save_pretrained(model)
    model.save_pretrained(save_path, safe_serialization=True)

    reloaded = AutoModelForCausalLM.from_pretrained(save_path)

    model_dict = get_state_dict_offloaded_model(model)
    reloaded_dict = get_state_dict_offloaded_model(reloaded)
    assert model_dict.keys() == reloaded_dict.keys()
    for key in model_dict:
        assert torch.equal(model_dict[key].cpu(), reloaded_dict[key].cpu())


@requires_gpu
@pytest.mark.parametrize(
    "offload,dtype,tie_word_embeddings,device",
    [
        (False, torch.float32, False, "cuda:0"),
        (True, torch.float32, False, "cuda:0"),
        (True, torch.float16, True, "cuda:0"),
        (True, torch.float32, True, "cuda:0"),
    ],
)
def test_model_reload_gpu(offload, dtype, tie_word_embeddings, device, tmp_path):
    test_model_reload(offload, dtype, tie_word_embeddings, device, tmp_path)


def test_save_copies_generation_config(tmp_path):
    """The generation config is copied byte-for-byte from the base model.

    Transformers regenerates ``generation_config.json`` on save, which can
    reorder fields or drop those matching defaults. The wrapped save must
    instead preserve the original file exactly.
    """
    source_dir = tmp_path / "source"
    model = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=128,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
        )
    )
    model.save_pretrained(source_dir)

    # compact formatting plus a default-valued field, neither of which would
    # survive transformers re-serialization
    generation_config = '{"do_sample": false, "max_new_tokens": 64}'
    (source_dir / "generation_config.json").write_text(generation_config)

    model = AutoModelForCausalLM.from_pretrained(source_dir)
    modify_save_pretrained(model)
    model.save_pretrained(tmp_path / "destination")

    saved = (tmp_path / "destination" / "generation_config.json").read_text()
    assert saved == generation_config


def _saved_weight_keys(save_path):
    """Return the set of tensor names actually written to disk."""
    import json
    import os

    from safetensors import safe_open

    index_path = os.path.join(save_path, "model.safetensors.index.json")
    if os.path.exists(index_path):
        with open(index_path) as f:
            return set(json.load(f)["weight_map"].keys())

    with safe_open(os.path.join(save_path, "model.safetensors"), framework="pt") as f:
        return set(f.keys())


def test_dense_save_removes_packed_weight_metadata(tmp_path):
    """Dense saves should not retain tensors used only by packed weights."""
    source = tmp_path / "source"
    source.mkdir()
    model = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=128,
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=4,
            max_position_embeddings=64,
        )
    ).eval()
    model.config.save_pretrained(source)
    model.config.name_or_path = str(source)
    model.name_or_path = str(source)

    oneshot(
        model=model,
        recipe=QuantizationModifier(scheme="W4A16", ignore=["lm_head"]),
        layerwise_compression=True,
    )
    assert hasattr(model.model.layers[0].self_attn.q_proj, "weight_packed")

    save_path = tmp_path / "dense"
    model.save_pretrained(save_path, save_compressed=False)

    saved_keys = _saved_weight_keys(save_path)
    assert "model.layers.0.self_attn.q_proj.weight" in saved_keys
    assert not any(
        key.endswith(("weight_packed", "weight_shape")) for key in saved_keys
    )


@pytest.mark.unit
@pytest.mark.parametrize("equal", [True, False])
def test_retie_cpu_embeddings_without_onloading(monkeypatch, equal):
    config = LlamaConfig(
        vocab_size=32, hidden_size=128, num_hidden_layers=0, tie_word_embeddings=False
    )
    model = LlamaForCausalLM(config)
    embedding = model.get_input_embeddings()
    head = model.get_output_embeddings()
    head.weight = nn.Parameter(embedding.weight.detach().clone())
    if not equal:
        with torch.no_grad():
            head.weight[0, 0] += 1
    set_onload_device(model, "cpu")

    def unexpected_onload(*args):
        pytest.fail("Embedding comparison should use the CPU copies")

    monkeypatch.setattr(CPUCache, "onload", unexpected_onload)
    _retie_embeddings(model)
    with disable_onloading():
        assert (embedding.weight is head.weight) == equal
    assert model.config.tie_word_embeddings == equal


@pytest.mark.parametrize("offload", [False, True])
@pytest.mark.parametrize("tie_word_embeddings", [True, False])
def test_no_duplicate_tied_lm_head_on_save(offload, tie_word_embeddings, tmp_path):
    """A tied lm_head must not be written as a duplicate of the embeddings on save.

    Offloading splits the tied embedding and lm_head into separate parameters,
    so without re-tying before save a redundant, identical ``lm_head.weight`` is
    written. A model whose head has genuinely diverged from the embeddings keeps
    both (embeddings are re-tied only when their tensors are exactly equal).
    """
    model_path = "Qwen/Qwen3-0.6B"
    save_path = tmp_path / "save_path"

    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.float32)
    model = model.to("cpu")

    if not tie_word_embeddings:
        untie_word_embeddings(model)
        # Untying clones the weight, so the two are still identical and would be
        # re-tied by policy; diverge the head so the untie is meaningful.
        with torch.no_grad():
            model.get_output_embeddings().weight[0, 0] += 1.0

    if offload:
        model = dispatch_model(model, {"": "cpu"}, force_hooks=True)

    modify_save_pretrained(model)
    model.save_pretrained(save_path, safe_serialization=True)

    saved_keys = _saved_weight_keys(save_path)
    if tie_word_embeddings:
        assert "lm_head.weight" not in saved_keys
    else:
        assert "lm_head.weight" in saved_keys


def test_tied_quantized_embedding_no_duplicate_head(tmp_path):
    """Identically-quantizing both embeddings of a tied model stores one table.

    The input and output embeddings are untied during calibration and quantized
    independently (so the head gets its own qparams and the config declares
    both). At save, identical packed weights are re-tied into a single shared
    table; the tie is reconstructed at load from ``tie_word_embeddings=True``.
    """
    import json

    from llmcompressor import oneshot
    from llmcompressor.modifiers.quantization import QuantizationModifier

    model_path = "Qwen/Qwen3-0.6B"
    save_path = tmp_path / "save_path"

    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.float32)
    model = model.to("cpu")
    assert model.config.tie_word_embeddings

    # Data-free (RTN) weight-only quantization of BOTH embeddings, identically.
    weights = {
        "num_bits": 4,
        "type": "int",
        "symmetric": True,
        "strategy": "group",
        "group_size": 64,
    }
    recipe = QuantizationModifier(
        config_groups={
            "input": {"targets": ["Embedding"], "weights": dict(weights)},
            "output": {"targets": ["re:.*lm_head$"], "weights": dict(weights)},
        }
    )
    oneshot(model=model, recipe=recipe)

    modify_save_pretrained(model)
    model.save_pretrained(save_path, safe_serialization=True)

    # Re-tied: config stays tied and only one packed table is written.
    config = json.loads((save_path / "config.json").read_text())
    assert config["tie_word_embeddings"] is True

    saved_keys = _saved_weight_keys(save_path)
    assert "model.embed_tokens.weight_packed" in saved_keys
    assert not any(k.startswith("lm_head") for k in saved_keys)


class DummyLinearModel(nn.Module):
    """
    A dummy linear model for testing purposes, simulating a quantized linear layer.
    """

    def __init__(self, weights, weight_scale=None, zero_point=None):
        super().__init__()
        out_features, in_features = weights.shape

        # Linear layer without bias
        self.linear = nn.Linear(in_features, out_features, bias=False)
        self.linear.weight = nn.Parameter(weights, requires_grad=True)

        # Attach scale and zero-point if provided
        self.linear.weight_scale = nn.Parameter(weight_scale, requires_grad=False)
        self.linear.weight_zero_point = nn.Parameter(zero_point, requires_grad=False)

    def forward(self, x):
        return self.linear(x)


def _create_quantization_config(
    w_bits=8,
    w_type="int",
    w_strategy="tensor",
    quantize_activations=False,
    a_bits=8,
    a_type="int",
    a_strategy="tensor",
):
    """
    Create a quantization configuration for testing.
    """
    config_dict = {
        "global_compression_ratio": 1.0,
        "quant_method": "compressed-tensors",
        "config_groups": {
            "group_0": {
                "targets": ["Linear"],
                "weights": {
                    "num_bits": w_bits,
                    "strategy": w_strategy,
                    "symmetric": True,
                    "type": w_type,
                },
            }
        },
    }

    if quantize_activations:
        config_dict["config_groups"]["group_0"]["input_activations"] = {
            "num_bits": a_bits,
            "strategy": a_strategy,
            "symmetric": True,
            "type": a_type,
        }

    return QuantizationConfig.model_validate(config_dict)


def _quantization_config_from_string(config_str, q_type):
    """
    Parse quantization config from string and type.
    """
    w_bits = int(config_str[1])
    a_bits = int(config_str[3:])
    quantize_activations = a_bits < 16

    return _create_quantization_config(
        w_bits=w_bits,
        w_type=q_type,
        w_strategy="channel",
        quantize_activations=quantize_activations,
        a_bits=a_bits,
        a_type=q_type,
        a_strategy="tensor",
    )


@pytest.mark.parametrize(
    "quant_style,quant_type,expected_format",
    [
        ("W8A8", "int", "int-quantized"),
        ("W4A16", "int", "pack-quantized"),
        ("W8A16", "int", "pack-quantized"),
        ("W8A8", "float", "float-quantized"),
        ("W8A16", "float", "naive-quantized"),
    ],
)
def test_correct_compressor_inferred(
    quant_style,
    quant_type,
    expected_format,
):
    """Test if the correct compressor is inferred based on quantization"""
    weights = torch.rand(10, 4)

    quantization_config = _quantization_config_from_string(quant_style, quant_type)
    quantization_args = quantization_config.config_groups["group_0"].weights

    scale = (
        torch.ones((weights.shape[0], 1))
        if quantization_args.strategy == "channel"
        else torch.tensor([1.0])
    )
    zero_point = torch.zeros_like(scale)

    quantized_weights = quantize(
        weights, scale=scale, zero_point=zero_point, args=quantization_args
    )

    model = DummyLinearModel(quantized_weights, scale, zero_point)
    model.linear.quantization_scheme = quantization_config.config_groups["group_0"]
    model.linear.quantization_status = QuantizationStatus.FROZEN

    assert infer_model_format(model) == expected_format


@requires_gpu(2)
@torchrun(world_size=2, init_dist=False)
def test_suspend_distributed_timeout():
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    device = torch.device(f"cuda:{local_rank}")

    dist.init_process_group(
        backend="nccl",
        init_method="env://",
        rank=rank,
        world_size=world_size,
        device_id=device,
        timeout=datetime.timedelta(seconds=10),
    )
    dist.barrier()

    with suspend_distributed_timeout(datetime.timedelta(seconds=30)):
        if is_source_process():
            time.sleep(20)
