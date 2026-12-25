import pytest
import torch
from compressed_tensors.offload import dispatch_model, set_onload_device
from transformers import (
    AutoModelForCausalLM,
    LlamaConfig,
    MllamaForConditionalGeneration,
)

from llmcompressor.modeling.restructures import RestructureHandler
from llmcompressor.pipelines.sequential.async_writer import AsyncWriter
from llmcompressor.pipelines.sequential.offload import (
    onload_and_restructure_modules,
    subgraph_offload_modules,
    subgraph_stage_modules,
)
from llmcompressor.utils import (
    DisableQuantization,
    calibration_forward_context,
    disable_cache,
    disable_lm_head,
    values_by_decoder_layer,
)
from llmcompressor.utils.dev import skip_weights_download
from tests.testing_utils import requires_gpu, requires_hf_token


@pytest.mark.unit
def test_DisableQuantization():
    model = torch.nn.Linear(1, 1)
    with DisableQuantization(model):
        assert not model.quantization_enabled
    assert model.quantization_enabled


@pytest.mark.unit
def test_values_by_decoder_layer():
    """Values are positioned at their name's decoder layer index, with
    ``None`` at every other index, ordered by layer rather than by name."""
    values = {
        "model.layers.10.mlp.experts": 2,
        "model.layers.2.mlp.experts": 4,
    }
    assert values_by_decoder_layer(values, num_layers=11) == (
        [None, None, 4] + [None] * 7 + [2]
    )


@pytest.mark.unit
def test_values_by_decoder_layer_without_num_layers():
    """Without ``num_layers`` the list is sized to cover the largest decoder
    layer index parsed from the names, so trailing decoder layers are not
    represented."""
    values = {
        "model.layers.0.mlp.experts": 4,
        "model.layers.2.mlp.experts": 2,
    }
    assert values_by_decoder_layer(values) == [4, None, 2]
    assert values_by_decoder_layer({}) == []


@pytest.mark.unit
def test_values_by_decoder_layer_rejects_bad_names():
    with pytest.raises(ValueError, match="decoder layer index"):
        values_by_decoder_layer({"model.decoder.0.mlp.experts": 4}, num_layers=1)
    with pytest.raises(ValueError, match="out of"):
        values_by_decoder_layer({"model.layers.1.mlp.experts": 4}, num_layers=1)
    with pytest.raises(ValueError, match="cannot be positioned"):
        values_by_decoder_layer(
            {"vision.layers.0.experts": 4, "model.layers.0.mlp.experts": 2},
            num_layers=1,
        )


@pytest.mark.unit
def test_values_by_decoder_layer_skips_unmodified_layers():
    """Entries whose value is None are already the default, so unmodified
    modules outside the decoder, such as an uncalibrated MTP layer or a
    trailing MTP layer past num_layers, do not need a decoder layer slot."""
    values = {
        "model.layers.0.mlp": 4,
        "model.layers.1.mlp": None,
        "mtp.layers.0.mtp_block.mlp": None,
        "model.layers.2.mlp": None,
        "model.mtp.mlp": None,
    }
    assert values_by_decoder_layer(values, num_layers=2) == [4, None]
    assert values_by_decoder_layer(values) == [4]


@pytest.mark.unit
def test_calibration_forward_context():
    with skip_weights_download():
        model = AutoModelForCausalLM.from_pretrained("nm-testing/tinysmokellama-3.2")
    model.config.use_cache = True
    model.train()

    with calibration_forward_context(model):
        assert not torch.is_grad_enabled()
        assert not model.config.use_cache
        assert not model.training
        assert model.lm_head.forward.__name__ == "dummy_forward"

    assert torch.is_grad_enabled()
    assert model.config.use_cache
    assert model.training
    assert model.lm_head.forward.__name__ == "forward"


@requires_gpu
@requires_hf_token
@pytest.mark.unit
@pytest.mark.parametrize(
    "model_cls,model_stub",
    [
        (MllamaForConditionalGeneration, "meta-llama/Llama-3.2-11B-Vision-Instruct"),
        (AutoModelForCausalLM, "nm-testing/tinysmokellama-3.2"),
    ],
)
def test_disable_cache(model_cls, model_stub):
    if model_stub == "meta-llama/Llama-3.2-11B-Vision-Instruct":
        pytest.skip(
            "temporarily disabled: Meta (Llama-family) models cannot be fetched "
            "from the Hub in CI (huggingface_hub.errors.LocalEntryNotFoundError)"
        )

    with skip_weights_download(model_cls):
        model = model_cls.from_pretrained(model_stub, device_map="cuda")
    inputs = {key: value.to(model.device) for key, value in model.dummy_inputs.items()}

    with disable_cache(model):
        output = model(**inputs)
        assert output.past_key_values is None

    output = model(**inputs)
    assert output.past_key_values is not None


@pytest.mark.unit
def test_disable_lm_head_does_not_onload_weight(monkeypatch):
    with skip_weights_download():
        model = AutoModelForCausalLM.from_pretrained("nm-testing/tinysmokeqwen3")
    set_onload_device(model, "cpu")

    # only the weight's shape is needed, so entering the context moves no weights
    onloaded = []
    cache_type = type(model.lm_head._parameters)
    onload = cache_type.onload
    monkeypatch.setattr(
        cache_type,
        "onload",
        lambda self, offloaded: onloaded.append(offloaded) or onload(self, offloaded),
    )
    with disable_lm_head(model):
        pass

    assert onloaded == []


@pytest.mark.unit
@pytest.mark.parametrize("stage", [True, False])
def test_disable_lm_head_survives_subgraph_onload(stage):
    # the sequential pipeline onloads and offloads each subgraph's modules within
    # calibration_forward_context
    model = AutoModelForCausalLM.from_config(
        LlamaConfig(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
        )
    )
    set_onload_device(model, "cpu")
    modules = {"lm_head": model.lm_head}
    handler = RestructureHandler(model)
    hidden_states = torch.zeros(1, 4, model.config.hidden_size)

    with disable_lm_head(model), AsyncWriter() as async_writer:
        if stage:
            subgraph_stage_modules(modules, handler)
        offload_kwargs = onload_and_restructure_modules(
            modules, handler, torch.device("cpu")
        )
        assert model.lm_head(hidden_states).device == torch.device("meta")

        subgraph_offload_modules(modules, offload_kwargs, async_writer)
        assert model.lm_head(hidden_states).device == torch.device("meta")

    assert model.lm_head(hidden_states).device == torch.device("cpu")


@requires_gpu
@pytest.mark.parametrize("offload", ["sequential", "basic", "none"])
def test_disable_lm_head(offload):
    model = AutoModelForCausalLM.from_pretrained("nm-testing/tinysmokeqwen3")
    if offload == "sequential":
        set_onload_device(model, "cuda")
    if offload == "basic":
        dispatch_model(model)
    if offload == "none":
        model = model.to("cuda")

    lm_input_device = None

    def hook(module, args):
        nonlocal lm_input_device
        lm_input_device = args[0].device

    model.lm_head.register_forward_pre_hook(hook)

    with disable_lm_head(model):
        input = {key: value.to("cuda") for key, value in model.dummy_inputs.items()}
        output = model(**input)
        assert output.logits.device == torch.device("meta")
