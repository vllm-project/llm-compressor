from pathlib import Path

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from llmcompressor.args import DatasetArguments, ModelArguments
from llmcompressor.entrypoints.utils import pre_process


def _save_tokenizer(path: Path) -> None:
    vocab = {"[UNK]": 0, "[PAD]": 1, "hello": 2}
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel(vocab, unk_token="[UNK]")),
        unk_token="[UNK]",
        pad_token="[PAD]",
    )
    tokenizer.save_pretrained(path)


def _tiny_model() -> LlamaForCausalLM:
    config = LlamaConfig(
        vocab_size=16,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
    )
    return LlamaForCausalLM(config)


@pytest.mark.unit
@pytest.mark.parametrize("field", ["processor", "tokenizer"])
def test_pre_process_accepts_path_processor(tmp_path, field):
    _save_tokenizer(tmp_path)
    model_args = ModelArguments(model=_tiny_model(), **{field: tmp_path})
    # mirrors parse_args, which assigns `tokenizer` to `processor`
    if field == "tokenizer":
        model_args.processor, model_args.tokenizer = model_args.tokenizer, None

    pre_process(model_args, DatasetArguments(), output_dir=None)

    assert isinstance(model_args.processor, PreTrainedTokenizerFast)
