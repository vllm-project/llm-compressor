"""Tests for the GLM-5.3-Flash MTP adapter and the MTP weight observer handling.

The first tests are unit tests. The last one builds a tiny checkpoint in the
layout of the released GLM-5.3-Flash model (draft layer stored as
``layers.<num_hidden_layers>`` without the mHC hyper-connection weights) and
runs it through ``oneshot``.
"""

import copy
import json
import re

import pytest
import torch
import transformers
from compressed_tensors.quantization import QuantizationArgs, QuantizationScheme
from safetensors.torch import load_file, save_file
from torch import nn

from llmcompressor import oneshot, reset_session
from llmcompressor.core import Data, Event, EventType, State
from llmcompressor.modifiers.quantization import QuantizationModifier
from llmcompressor.modifiers.quantization.helpers import (
    is_not_calibrated,
    mark_not_calibrated,
)
from llmcompressor.observers.imatrix import IMatrixMSEObserver
from llmcompressor.observers.min_max import MemorylessMinMaxObserver
from llmcompressor.observers.mse import MemorylessMSEObserver
from llmcompressor.transformers.compression.mtp_compat import Glm5NextMtpModel
from llmcompressor.utils import load_context
from tests.testing_utils import match_target_names

HIDDEN = 64
# Transformers locates the draft layer in a checkpoint through the pattern
# ``layers\.45\.`` registered by ``Glm5NextForConditionalGeneration``, so the
# tiny model keeps the released depth and stores the draft at index 45.
NUM_LAYERS = 45
DRAFT_LAYER = NUM_LAYERS  # checkpoint index of the draft layer


class _ModelWithDraft(nn.Module):
    """A backbone plus an ``mtp`` subtree, laid out like an attached MTP draft."""

    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(8, 8), nn.Linear(8, 8)])
        self.mtp = nn.Module()
        self.mtp.layers = nn.ModuleList([nn.Linear(8, 8)])


class _StubModel:
    """The slice of ``PreTrainedModel`` the adapter's config helpers rely on."""

    def __init__(self, text_config):
        self.config = transformers.Glm5NextConfig(text_config=text_config.to_dict())
        self._weight_conversions = []


def _text_config(**overrides):
    values = dict(
        num_hidden_layers=3,
        num_nextn_predict_layers=1,
        layer_types=["linear_attention", "indexed_attention", "linear_attention"],
        mlp_layer_types=["dense", "sparse", "sparse"],
        indexer_types=["full", "full", "full"],
    )
    values.update(overrides)
    return transformers.Glm5NextTextConfig(**values)


@pytest.mark.unit
def test_not_calibrated_modules_are_the_marked_subtree_only():
    """Quantization tells modules apart by the mark, not by their names."""
    model = _ModelWithDraft()
    mark_not_calibrated(model.mtp)

    assert is_not_calibrated(model.mtp)
    assert is_not_calibrated(model.mtp.layers[0])
    assert not is_not_calibrated(model.layers[0])
    assert not is_not_calibrated(model.layers[1])
    # The mark is carried by the modules themselves.
    assert is_not_calibrated(copy.deepcopy(model).mtp.layers[0])


@pytest.mark.unit
def test_mtp_weights_reject_static_activation_quantization():
    """The draft is never forwarded, so its activation scales cannot be calibrated."""
    model = _ModelWithDraft()
    mark_not_calibrated(model.mtp)
    static = QuantizationArgs(
        num_bits=8, type="int", symmetric=True, strategy="tensor", dynamic=False
    )
    modifier = QuantizationModifier(
        config_groups={
            "w8a8_static": QuantizationScheme(
                targets=["Linear"],
                weights=QuantizationArgs(
                    num_bits=8, type="int", symmetric=True, strategy="channel"
                ),
                input_activations=static,
            )
        }
    )
    state = State(model=model, data=Data(calib=[torch.randn(2, 8)]))
    modifier.initialize(state)
    modifier.update_event(state, Event(EventType.CALIBRATION_START))

    with torch.no_grad():
        model.layers[0](torch.randn(2, 8))  # only the backbone is forwarded

    with pytest.raises(ValueError, match="never forwarded during calibration"):
        modifier.update_event(state, Event(EventType.CALIBRATION_END))


@pytest.mark.unit
def test_mtp_weights_use_a_data_free_observer_and_are_quantized():
    """The draft is never forwarded, so its weights must not depend on activations."""
    model = _ModelWithDraft()
    mark_not_calibrated(model.mtp)
    weights = QuantizationArgs(
        num_bits=8, type="int", symmetric=True, strategy="tensor"
    )
    modifier = QuantizationModifier(
        config_groups={"w8": QuantizationScheme(targets=["Linear"], weights=weights)}
    )
    # Calibration data makes `imatrix_mse` the default weight observer.
    state = State(model=model, data=Data(calib=[None]))
    assert modifier.on_initialize(state)
    modifier.on_calibration_start(state, None)

    draft, backbone = model.mtp.layers[0], model.layers[0]
    assert isinstance(draft.weight_observer, MemorylessMinMaxObserver)
    assert isinstance(backbone.weight_observer, IMatrixMSEObserver)

    # Only backbone modules reach the end of a sequential epoch.
    modifier.on_sequential_epoch_end(
        state,
        Event(type_=EventType.SEQUENTIAL_EPOCH_END),
        modules={"layers.0": backbone},
    )
    modifier.on_calibration_end(state, None)

    # Symmetric int8: the weight absmax maps onto the largest representable
    # magnitude, so the scale does not depend on the uninitialized default.
    absmax = draft.weight.detach().abs().max()
    assert draft.weight_scale.item() == pytest.approx(
        (absmax * 2 / 255).item(), rel=1e-5
    )
    assert not hasattr(draft, "weight_observer")


@pytest.mark.unit
def test_mtp_weights_keep_an_observer_that_needs_no_calibration_data():
    """A data-free observer chosen for the weights works on the draft as it is."""
    model = _ModelWithDraft()
    mark_not_calibrated(model.mtp)
    weights = QuantizationArgs(
        num_bits=8,
        type="int",
        symmetric=True,
        strategy="tensor",
        observer="memoryless_mse",
    )
    modifier = QuantizationModifier(
        config_groups={"w8": QuantizationScheme(targets=["Linear"], weights=weights)}
    )
    state = State(model=model, data=Data(calib=[None]))
    assert modifier.on_initialize(state)
    modifier.on_calibration_start(state, None)

    for module in (model.mtp.layers[0], model.layers[0]):
        assert isinstance(module.weight_observer, MemorylessMSEObserver)


@pytest.mark.unit
def test_glm5_next_mtp_config_describes_a_single_moe_draft_layer():
    pytest.importorskip("transformers.models.glm5_next.modeling_glm5_next")
    text_config = _text_config()

    mtp_config = Glm5NextMtpModel.get_mtp_config(_StubModel(text_config))

    assert mtp_config.num_hidden_layers == 1
    assert mtp_config.layer_types == ["indexed_attention"]
    assert mtp_config.mlp_layer_types == ["sparse"]
    assert mtp_config.indexer_types == ["full"]
    # The backbone config is left untouched.
    assert text_config.num_hidden_layers == 3
    assert text_config.mlp_layer_types == ["dense", "sparse", "sparse"]


@pytest.mark.unit
def test_glm5_next_mtp_config_requires_one_prediction_layer():
    pytest.importorskip("transformers.models.glm5_next.modeling_glm5_next")
    with pytest.raises(ValueError, match="one prediction layer"):
        Glm5NextMtpModel.get_mtp_config(
            _StubModel(_text_config(num_nextn_predict_layers=2))
        )


@pytest.mark.unit
def test_glm5_next_mtp_weight_conversions_rename_the_draft_checkpoint():
    conversions = Glm5NextMtpModel.get_mtp_weight_conversions()

    assert conversions[0].prefix_to_remove == "model.language_model"

    def _single(value):
        return value[0] if isinstance(value, list) else value

    renamed = {
        _single(c.source_patterns): _single(c.target_patterns) for c in conversions[1:]
    }
    assert renamed == {
        r"^layers\.0\.mtp_block\.enorm\.": "layers.0.enorm.",
        r"^layers\.0\.mtp_block\.hnorm\.": "layers.0.hnorm.",
        r"^layers\.0\.mtp_block\.eh_proj\.": "layers.0.eh_proj.",
        r"^layers\.0\.mtp_block\.shared_head\.norm\.": "layers.0.post_norm.",
    }


# --- end to end: the released checkpoint layout through oneshot --------------


def _unfuse_experts(weights):
    """Split fused ``experts.gate_up_proj`` / ``experts.down_proj`` per expert."""
    out = {}
    for name, tensor in weights.items():
        if name.endswith("mlp.experts.gate_up_proj"):
            base = name[: -len("gate_up_proj")]
            gate, up = tensor.chunk(2, dim=1)
            for index in range(tensor.shape[0]):
                out[f"{base}{index}.gate_proj.weight"] = gate[index].clone()
                out[f"{base}{index}.up_proj.weight"] = up[index].clone()
        elif name.endswith("mlp.experts.down_proj"):
            base = name[: -len("down_proj")]
            for index in range(tensor.shape[0]):
                out[f"{base}{index}.down_proj.weight"] = tensor[index].clone()
        else:
            out[name] = tensor
    return out


@pytest.fixture
def model_cls():
    """Skip at setup so per-file CI collects a test instead of exiting with code 5."""
    module = pytest.importorskip("transformers.models.glm5_next.modeling_glm5_next")
    return module.Glm5NextForConditionalGeneration


@pytest.fixture
def checkpoint(tmp_path, model_cls):
    """A tiny model whose checkpoint stores the draft layer like GLM-5.3-Flash."""
    text_config = {
        "model_type": "glm5_next_text",
        "vocab_size": 128,
        "hidden_size": HIDDEN,
        "intermediate_size": 2 * HIDDEN,
        "moe_intermediate_size": HIDDEN // 2,
        "n_shared_experts": 1,
        "n_routed_experts": 2,
        "num_experts_per_tok": 1,
        "num_hidden_layers": NUM_LAYERS,
        "first_k_dense_replace": 1,
        # linear-attention layers and a final sparse MLA (DSA) layer with experts
        "layer_types": ["linear_attention"] * (NUM_LAYERS - 1)
        + ["deepseek_sparse_attention"],
        "mlp_layer_types": ["sparse"] * NUM_LAYERS,
        "indexer_types": ["full"] * NUM_LAYERS,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "q_lora_rank": 32,
        "kv_lora_rank": 16,
        "qk_nope_head_dim": 8,
        "qk_head_dim": 8,
        "v_head_dim": 8,
        "linear_attn_config": {
            "num_heads": 4,
            "head_dim": 8,
            "gate_lower_bound": -5.0,
            "short_conv_kernel_size": 4,
        },
        "index_n_heads": 2,
        "index_head_dim": 8,
        "index_topk": 8,
        "index_kpool": 2,
        "num_nextn_predict_layers": 1,
        "max_position_embeddings": 512,
        "eos_token_id": 2,
        "pad_token_id": 0,
        "tie_word_embeddings": False,
    }
    vision_config = {
        "depth": 1,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_heads": 4,
        "out_hidden_size": HIDDEN,
        "num_position_embeddings": 64,
    }
    config = {
        "model_type": "glm5_next",
        "architectures": ["Glm5NextForConditionalGeneration"],
        "text_config": text_config,
        "vision_config": vision_config,
    }
    source = tmp_path / "source"
    source.mkdir()
    (source / "config.json").write_text(json.dumps(config))
    torch.manual_seed(0)
    model = model_cls(transformers.Glm5NextConfig.from_pretrained(source)).to(
        torch.bfloat16
    )
    # The released checkpoint stores one gate/up/down projection per expert,
    # while the Transformers module keeps them fused. Store the released layout.
    weights = _unfuse_experts(model.state_dict())
    # The draft layer is a sparse-MLA decoder layer without the mHC
    # hyper-connection weights, plus its own fusion projections and norms.
    decoder = model.model.language_model
    prefix = f"model.language_model.layers.{DRAFT_LAYER}."
    mtp = {}
    for name, tensor in _unfuse_experts(decoder.layers[-1].state_dict()).items():
        if not name.startswith(("attn_hc.", "ffn_hc.")):
            mtp[prefix + name] = tensor.clone()
    for name, shape in {
        "eh_proj.weight": (HIDDEN, 2 * HIDDEN),
        "enorm.weight": (HIDDEN,),
        "hnorm.weight": (HIDDEN,),
        "shared_head.norm.weight": (HIDDEN,),
    }.items():
        mtp[prefix + name] = torch.randn(shape).to(torch.bfloat16)
    save_file(weights | mtp, source / "model.safetensors", metadata={"format": "pt"})
    yield source, mtp
    reset_session()


def test_oneshot_quantizes_the_glm5_next_mtp_draft(checkpoint, tmp_path, model_cls):
    source, expected = checkpoint
    destination = tmp_path / "quantized"
    # Attention and expert projections of the backbone (under
    # ``model.language_model``) and of the attached draft (under ``mtp``) alike.
    prefix = r"re:(?:model\.language_model|mtp)\.layers\.\d+\.(?:mtp_block\.)?"
    targets = [
        prefix + r"self_attn\.(?:o_proj|q_a_proj)$",
        prefix + r"mlp\.(?:experts\.\d+|shared_experts)\.(?:gate|up|down)_proj$",
    ]
    with load_context(model_cls, load_mtp=True):
        model = model_cls.from_pretrained(
            source, dtype=torch.bfloat16, use_kernels=False
        )
    # Transformers alone does not build this draft; the adapter does.
    assert hasattr(model, "mtp")
    # Loading marks the draft as never forwarded during calibration. The
    # embedding and head that the draft shares with the backbone are not marked.
    assert is_not_calibrated(model.mtp.layers[0].mtp_block)
    assert not is_not_calibrated(model.model.language_model.layers[0])
    assert not is_not_calibrated(model.lm_head)
    # Quantization never runs the draft layer's forward, but it has to work with
    # the current Transformers API. The indexer takes a padding mask.
    block = copy.deepcopy(model.mtp.layers[0].mtp_block).float()
    hidden = torch.zeros(1, 4, HIDDEN)
    with torch.no_grad():
        output = block(hidden, attention_mask=torch.ones(1, 4, dtype=torch.bool))
    assert output.shape == hidden.shape and torch.isfinite(output).all()

    oneshot(
        model=model,
        recipe=QuantizationModifier(scheme="FP8_DYNAMIC", targets=targets),
        output_dir=str(destination),
    )

    saved = load_file(destination / "model.safetensors")
    # The draft is saved under its original checkpoint names, quantized like
    # the backbone, and its non-targeted tensors are copied unchanged.
    quantized = {
        name.removesuffix(".weight")
        for name in expected
        if any(re.fullmatch(t[3:], name.removesuffix(".weight")) for t in targets)
    }
    assert quantized  # the targets do reach the draft layer
    not_quantized = sorted(
        name
        for name in expected
        if name.removesuffix(".weight") in quantized
        and saved[name].dtype != torch.float8_e4m3fn
    )
    assert not not_quantized, f"left in high precision: {not_quantized}"
    for name in expected:
        if name.removesuffix(".weight") in quantized:
            scale = saved[name.removesuffix(".weight") + ".weight_scale"]
            assert torch.isfinite(scale).all() and (scale > 0).all()
        else:
            # Copied unchanged. Transformers may keep some modules in float32
            # whatever the checkpoint dtype (e.g. the MoE router), which is a
            # lossless change of dtype, so compare the values.
            torch.testing.assert_close(
                saved[name].float(),
                expected[name].float(),
                atol=0,
                rtol=0,
                msg=lambda message, name=name: f"{name}: {message}",
            )
    assert not any(name.startswith("mtp.") for name in saved)
    assert (
        saved[f"model.language_model.layers.{DRAFT_LAYER}.eh_proj.weight"].dtype
        == torch.bfloat16
    )
    assert (
        saved["model.language_model.layers.1.self_attn.o_proj.weight"].dtype
        == torch.float8_e4m3fn
    )
    assert saved["model.visual.patch_embed.proj.weight"].dtype == torch.bfloat16

    config = json.loads((destination / "config.json").read_text())
    (group,) = config["quantization_config"]["config_groups"].values()
    # Depending on the compressed-tensors version, config group targets are
    # saved either as the recipe wrote them or as the consolidated checkpoint
    # names. Either way, the group must describe exactly the modules that are
    # quantized in this checkpoint, which includes the draft layer.
    quantized_in_checkpoint = {
        name.removesuffix(".weight_scale")
        for name in saved
        if name.endswith(".weight_scale")
    }
    modules = {
        name.removesuffix(".weight") for name in saved if name.endswith(".weight")
    } | quantized_in_checkpoint
    assert match_target_names(group["targets"], modules) == quantized_in_checkpoint
    assert quantized <= quantized_in_checkpoint
