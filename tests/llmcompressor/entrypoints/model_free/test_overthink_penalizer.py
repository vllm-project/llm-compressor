import json
import math
from pathlib import Path

import pytest
import torch
from compressed_tensors.entrypoints.convert import convert_checkpoint
from safetensors.torch import load_file
from tokenizers import Tokenizer, models
from transformers import (
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoTokenizer,
    Gemma3Config,
    LlamaConfig,
    PreTrainedTokenizerFast,
    Qwen3_5Config,
    Qwen3Config,
)

from llmcompressor.entrypoints.model_free import OverthinkPenalizer

LAM = 1.5
SCALE = math.exp(-LAM)
OVERTHINK_TOKENS = [" perhaps", " maybe", " wait", " However", " but"]

_COMMON = dict(
    vocab_size=64,
    hidden_size=64,
    intermediate_size=128,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
)


def _tiny_configs():
    return [
        pytest.param(
            LlamaConfig(**_COMMON, tie_word_embeddings=False), id="llama-untied"
        ),
        pytest.param(
            Qwen3Config(**_COMMON, head_dim=32, tie_word_embeddings=True),
            id="qwen3-tied",
        ),
    ]


def _save_tiny_tokenizer(path, tokens):
    vocab = {"[UNK]": 0}
    for token in tokens:
        vocab[token] = len(vocab)
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.WordLevel(vocab, unk_token="[UNK]")),
        unk_token="[UNK]",
    )
    tokenizer.save_pretrained(path)


def _save_tiny_model(config, path) -> torch.nn.Module:
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(config, dtype=torch.float32)
    model.eval()
    model.save_pretrained(path)
    _save_tiny_tokenizer(path, OVERTHINK_TOKENS)
    return model


def _write_tokens_file(path, tokens) -> str:
    tokens_path = path / "overthink_tokens.json"
    with open(tokens_path, "w") as file:
        json.dump(tokens, file)
    return tokens_path


@pytest.mark.parametrize("config", _tiny_configs())
def test_overthink_penalty(config, tmp_path):
    source, target = tmp_path / "source", tmp_path / "target"
    model = _save_tiny_model(config, source)

    # "_wait" repeats " wait" through the paper's leading-space convention and
    # " not_a_token" is not in the vocabulary: both are skipped
    tokens_path = _write_tokens_file(
        tmp_path, OVERTHINK_TOKENS + ["_wait", " not_a_token"]
    )

    converter = OverthinkPenalizer.from_pretrained(source, tokens_path, lam=LAM)
    tokenizer = AutoTokenizer.from_pretrained(source)
    expected_ids = [tokenizer.convert_tokens_to_ids(t) for t in OVERTHINK_TOKENS]
    assert sorted(converter.token_ids) == sorted(expected_ids)

    convert_checkpoint(source, target, converter, device="cpu")

    original = load_file(source / "model.safetensors")
    converted = load_file(target / "model.safetensors")

    # the penalty scales down the lm_head weights of the tokens, and input
    # embeddings are left untouched, so only output logits are penalized
    if config.tie_word_embeddings:
        embedding = original["model.embed_tokens.weight"]
        expected_lm_head = embedding.clone()
    else:
        embedding = original["model.embed_tokens.weight"]
        expected_lm_head = original["lm_head.weight"].clone()
    expected_lm_head[converter.token_ids] *= SCALE
    assert torch.equal(converted["lm_head.weight"], expected_lm_head)
    assert torch.equal(converted["model.embed_tokens.weight"], embedding)

    # every other tensor is untouched
    for name, tensor in original.items():
        if name != "lm_head.weight":
            assert torch.equal(converted[name], tensor), name

    # tied checkpoints are untied so the penalized lm_head is loaded
    with open(target / "config.json") as file:
        assert not json.load(file)["tie_word_embeddings"]

    # the converted checkpoint loads and its logits reflect the penalty
    reloaded = AutoModelForCausalLM.from_pretrained(target, dtype=torch.float32)
    reloaded.eval()
    input_ids = torch.randint(0, config.vocab_size, (2, 16))
    with torch.no_grad():
        expected = model(input_ids).logits
        actual = reloaded(input_ids).logits
    assert not torch.allclose(actual, expected)


def test_overthink_penalty_implicit_tied_embeddings(tmp_path):
    # configs such as gemma's omit tie_word_embeddings when it matches the
    # default of the config class, which ties the embeddings
    source, target = tmp_path / "source", tmp_path / "target"
    config = Qwen3Config(**_COMMON, head_dim=32, tie_word_embeddings=True)
    model = _save_tiny_model(config, source)
    with open(source / "config.json") as file:
        model_config = json.load(file)
    model_config.pop("tie_word_embeddings", None)
    with open(source / "config.json", "w") as file:
        json.dump(model_config, file)
    assert "lm_head.weight" not in load_file(source / "model.safetensors")

    tokens_path = _write_tokens_file(tmp_path, OVERTHINK_TOKENS)
    converter = OverthinkPenalizer.from_pretrained(source, tokens_path, lam=LAM)
    assert converter.tie_word_embeddings and converter.emit_lm_head
    convert_checkpoint(source, target, converter, device="cpu")

    original = load_file(source / "model.safetensors")
    converted = load_file(target / "model.safetensors")
    expected_lm_head = original["model.embed_tokens.weight"].clone()
    expected_lm_head[converter.token_ids] *= SCALE
    assert torch.equal(converted["lm_head.weight"], expected_lm_head)
    assert torch.equal(
        converted["model.embed_tokens.weight"], original["model.embed_tokens.weight"]
    )

    # the saved config is explicitly untied, otherwise transformers would tie
    # the penalized lm_head back to the embedding on load
    with open(target / "config.json") as file:
        assert json.load(file)["tie_word_embeddings"] is False
    reloaded = AutoModelForCausalLM.from_pretrained(target, dtype=torch.float32)
    assert torch.equal(reloaded.lm_head.weight, expected_lm_head)
    input_ids = torch.randint(0, config.vocab_size, (2, 16))
    with torch.no_grad():
        assert not torch.allclose(reloaded(input_ids).logits, model(input_ids).logits)


def _tiny_multimodal_configs():
    return [
        pytest.param(
            Gemma3Config(
                text_config=dict(
                    vocab_size=64,
                    hidden_size=64,
                    intermediate_size=128,
                    num_hidden_layers=1,
                    num_attention_heads=4,
                    num_key_value_heads=2,
                    head_dim=16,
                ),
                vision_config=dict(
                    hidden_size=64,
                    intermediate_size=128,
                    num_hidden_layers=1,
                    num_attention_heads=4,
                    image_size=28,
                    patch_size=14,
                ),
                tie_word_embeddings=True,
            ),
            "language_model.model.embed_tokens.weight",
            "language_model.lm_head.weight",
            id="gemma3",
        ),
        pytest.param(
            Qwen3_5Config(
                text_config=dict(
                    vocab_size=64,
                    hidden_size=64,
                    intermediate_size=128,
                    num_hidden_layers=1,
                    num_attention_heads=4,
                    num_key_value_heads=2,
                    head_dim=16,
                ),
                vision_config=dict(
                    depth=1,
                    hidden_size=64,
                    out_hidden_size=64,
                    deepstack_visual_indexes=[],
                ),
                tie_word_embeddings=True,
            ),
            "model.language_model.embed_tokens.weight",
            "lm_head.weight",
            id="qwen3_5",
        ),
    ]


@pytest.mark.parametrize("config, embed_key, head_key", _tiny_multimodal_configs())
def test_overthink_penalty_multimodal_tied_embeddings(
    tmp_path, config, embed_key, head_key
):
    source, target = tmp_path / "source", tmp_path / "target"
    torch.manual_seed(0)
    model = AutoModelForImageTextToText.from_config(config, dtype=torch.float32)
    model.eval()
    model.save_pretrained(source)
    _save_tiny_tokenizer(source, OVERTHINK_TOKENS)

    original = load_file(source / "model.safetensors")
    assert head_key not in original and embed_key in original

    tokens_path = _write_tokens_file(tmp_path, OVERTHINK_TOKENS)
    converter = OverthinkPenalizer.from_pretrained(source, tokens_path, lam=LAM)
    convert_checkpoint(source, target, converter, device="cpu")

    converted = load_file(target / "model.safetensors")
    expected_lm_head = original[embed_key].clone()
    expected_lm_head[converter.token_ids] *= SCALE
    assert torch.equal(converted[head_key], expected_lm_head)
    assert torch.equal(converted[embed_key], original[embed_key])

    with open(target / "config.json") as file:
        saved_cfg = json.load(file)
    assert saved_cfg["tie_word_embeddings"] is False
    assert saved_cfg["text_config"]["tie_word_embeddings"] is False

    reloaded = AutoModelForImageTextToText.from_pretrained(target, dtype=torch.float32)
    reloaded.eval()
    input_ids = torch.randint(0, 64, (2, 16))
    with torch.no_grad():
        expected_logits = model(input_ids=input_ids, use_cache=False).logits
        actual_logits = reloaded(input_ids=input_ids, use_cache=False).logits
    assert not torch.allclose(actual_logits, expected_logits)


def test_overthink_penalty_process_and_config():
    weight = torch.randn(16, 8)
    tensors = {"lm_head.weight": weight.clone(), "model.norm.weight": torch.ones(8)}

    converter = OverthinkPenalizer(token_ids=[2, 7], lam=2.0)
    output = converter.process(tensors)
    expected = weight.clone()
    expected[[2, 7]] *= math.exp(-2.0)
    assert torch.equal(output["lm_head.weight"], expected)
    assert torch.equal(output["model.norm.weight"], tensors["model.norm.weight"])
    assert converter.update_config(None) is None
    assert converter.get_dependencies("lm_head.weight") == set()

    with pytest.raises(ValueError, match="quantized"):
        OverthinkPenalizer(token_ids=[2], lam=2.0).process(
            {"lm_head.weight": torch.zeros(16, 8, dtype=torch.uint8)}
        )


def test_overthink_penalty_no_known_tokens(tmp_path):
    source = tmp_path / "source"
    _save_tiny_model(LlamaConfig(**_COMMON, tie_word_embeddings=False), source)
    tokens_path = _write_tokens_file(tmp_path, [" not_a_token"])

    with pytest.raises(ValueError, match="No tokens"):
        OverthinkPenalizer.from_pretrained(source, tokens_path, lam=LAM)


# the paper's overthinking markers (arXiv:2606.00206, Table 8): 50 tokens, each
# with a leading space
PAPER_TOKENS = (
    "perhaps maybe wait Wait actually hold Hmm hmm Alternatively alternatively "
    "However however instead Instead But but though although yet rather unless "
    "otherwise nonetheless nevertheless regardless still anyway Or or either "
    "whether uncertain unsure possibly might could another different reconsider "
    "rethink backtrack retry recheck revisit doubt confused wrong mistake error "
    "incorrect"
).split()


def test_shipped_tokens_match_paper():
    # the list was once copied from the paper's PDF with line-wrap hyphens, which
    # added " -" (the minus sign, which must never be penalized) and dropped the
    # leading space of three tokens
    root = Path(__file__).resolve().parents[4]
    with open(root / "overthink_tokens.json") as file:
        tokens = json.load(file)
    assert tokens == [" " + token for token in PAPER_TOKENS]
    assert len(tokens) == 50


def test_negative_lam_warns(caplog):
    from loguru import logger

    handler = logger.add(caplog.handler, format="{message}")
    try:
        OverthinkPenalizer(token_ids=[2], lam=-0.5)
    finally:
        logger.remove(handler)
    assert "boosts them far more strongly" in caplog.text
