import json

from tokenizers import Tokenizer, models
from transformers import (
    AutoTokenizer,
    LlamaConfig,
    LlamaForCausalLM,
    PreTrainedTokenizerFast,
)

from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import QuantizationModifier
from llmcompressor.transformers.compression.processor_utils import (
    modify_save_pretrained,
)
from llmcompressor.utils import load_context


def _tokenizer():
    backend = Tokenizer(
        models.WordLevel(
            vocab={"a": 0, "b": 1, "[UNK]": 2, "[PAD]": 3}, unk_token="[UNK]"
        )
    )
    return PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="[UNK]", pad_token="[PAD]"
    )


def _source_dir(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    _tokenizer().save_pretrained(source)
    return source


def _mutate(processor):
    """Mutate a tokenizer the way a compression run would.

    Encoding with truncation/padding arguments persists that state on the
    backend tokenizer, which transformers then serializes into
    ``tokenizer.json`` on save. A plain load/save round trip is also enough
    to drift ``tokenizer_config.json``.
    """
    processor("a b a b a b a b", truncation=True, max_length=4, padding="max_length")


def test_save_without_patch_drifts(tmp_path):
    source = _source_dir(tmp_path)
    original = json.loads((source / "tokenizer.json").read_text())

    processor = AutoTokenizer.from_pretrained(source)
    _mutate(processor)

    destination = tmp_path / "destination"
    processor.save_pretrained(destination)

    saved = json.loads((destination / "tokenizer.json").read_text())
    assert saved["truncation"] is not None
    assert saved["padding"] is not None
    assert original["truncation"] is None


def test_save_restores_original_files(tmp_path):
    source = _source_dir(tmp_path)
    original = {
        name: (source / name).read_bytes()
        for name in ("tokenizer.json", "tokenizer_config.json")
    }

    processor = AutoTokenizer.from_pretrained(source)
    _mutate(processor)
    # a chat template set by dataset code has no original to restore
    processor.chat_template = "template"

    modify_save_pretrained(processor)
    destination = tmp_path / "destination"
    processor.save_pretrained(destination)

    # saved files are byte-identical to the originals, rather than
    # serializations of the modified in-memory state
    for name, content in original.items():
        assert (destination / name).read_bytes() == content

    # files without an original are still saved
    assert (destination / "chat_template.jinja").read_text() == "template"


def test_save_skips_model_owned_files(tmp_path):
    source = _source_dir(tmp_path)
    # originals for model-owned files, which must not be restored over the
    # saved versions
    (source / "config.json").write_text('{"original": true}')
    (source / "model.safetensors").write_text("original weights")
    (source / "model.safetensors.index.json").write_text('{"original": true}')
    (source / "model-00001-of-00002.safetensors").write_text("original shard")

    processor = AutoTokenizer.from_pretrained(source)

    # a save which also writes model-owned files, as happens when the model
    # save and the processor save write to the same directory
    inner_save = processor.save_pretrained

    def save_with_model_files(save_directory, **kwargs):
        (save_directory / "config.json").write_text('{"quantization_config": {}}')
        (save_directory / "model.safetensors").write_text("quantized weights")
        (save_directory / "model.safetensors.index.json").write_text(
            '{"quantization_config": {}}'
        )
        (save_directory / "model-00001-of-00002.safetensors").write_text(
            "quantized shard"
        )
        return inner_save(save_directory, **kwargs)

    processor.save_pretrained = save_with_model_files

    modify_save_pretrained(processor)
    destination = tmp_path / "destination"
    processor.save_pretrained(destination)

    # model-owned files are kept as written
    assert (destination / "config.json").read_text() == '{"quantization_config": {}}'
    assert (destination / "model.safetensors").read_text() == "quantized weights"
    assert (destination / "model.safetensors.index.json").read_text() == (
        '{"quantization_config": {}}'
    )
    assert (destination / "model-00001-of-00002.safetensors").read_text() == (
        "quantized shard"
    )
    # tokenizer files are still restored
    assert (destination / "tokenizer.json").read_bytes() == (
        source / "tokenizer.json"
    ).read_bytes()


def test_oneshot_saves_original_processor_files(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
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
    model.save_pretrained(source)
    _tokenizer().save_pretrained(source)
    model.name_or_path = str(source)
    model.config.name_or_path = str(source)
    original = {
        name: (source / name).read_bytes()
        for name in ("tokenizer.json", "tokenizer_config.json")
    }

    processor = AutoTokenizer.from_pretrained(source)
    _mutate(processor)

    destination = tmp_path / "destination"
    oneshot(
        model=model,
        processor=processor,
        recipe=QuantizationModifier(scheme="FP8_DYNAMIC", ignore=["lm_head"]),
        output_dir=str(destination),
    )

    for name, content in original.items():
        assert (destination / name).read_bytes() == content


def test_load_context_wraps_constructed_processors(tmp_path):
    source = _source_dir(tmp_path)
    original = {
        name: (source / name).read_bytes()
        for name in ("tokenizer.json", "tokenizer_config.json")
    }

    # processors constructed outside the context are not wrapped
    plain = AutoTokenizer.from_pretrained(source)
    assert not getattr(plain.save_pretrained, "_overridden", False)

    # processors constructed under the context are wrapped
    with load_context():
        processor = AutoTokenizer.from_pretrained(source)
        assert getattr(processor.save_pretrained, "_overridden", False)

    # the patch is removed once the context exits
    after = AutoTokenizer.from_pretrained(source)
    assert not getattr(after.save_pretrained, "_overridden", False)

    # a later save by the wrapped processor restores the original files,
    # discarding in-memory modifications
    _mutate(processor)
    destination = tmp_path / "destination"
    processor.save_pretrained(destination)
    for name, content in original.items():
        assert (destination / name).read_bytes() == content


def test_load_context_processor_cls_none(tmp_path):
    source = _source_dir(tmp_path)

    with load_context(processor_cls=None):
        processor = AutoTokenizer.from_pretrained(source)

    assert not getattr(processor.save_pretrained, "_overridden", False)


def test_load_context_single_processor_cls(tmp_path):
    source = _source_dir(tmp_path)

    # a single class is accepted in addition to a tuple of classes
    with load_context(processor_cls=AutoTokenizer):
        processor = AutoTokenizer.from_pretrained(source)

    assert getattr(processor.save_pretrained, "_overridden", False)
