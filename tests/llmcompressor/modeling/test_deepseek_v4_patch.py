import json
import os

import pytest
from jinja2.sandbox import ImmutableSandboxedEnvironment
from transformers import AutoTokenizer

from llmcompressor.args import DatasetArguments
from llmcompressor.modeling.patch import deepseek_v4_patch
from llmcompressor.modeling.patch.deepseek_v4_patch import (
    _DSV4_CHAT_TEMPLATE_PLACEHOLDER,
    _normalize_messages,
    install_dsv4_chat_template,
)
from llmcompressor.transformers import TextGenerationDataset
from llmcompressor.transformers.data import UltraChatDataset

# Stub of the `encoding/encoding_dsv4.py` helper bundled with DeepSeek-V4
# checkpoints. It serializes its arguments so that tests can assert exactly
# what the patched `apply_chat_template` hands to the real encoder.
STUB_ENCODER_SOURCE = """
import json


def encode_messages(
    messages,
    thinking_mode,
    context=None,
    drop_thinking=True,
    add_default_bos_token=True,
    reasoning_effort=None,
):
    return json.dumps(
        {
            "messages": messages,
            "thinking_mode": thinking_mode,
            "drop_thinking": drop_thinking,
            "reasoning_effort": reasoning_effort,
        }
    )
"""


@pytest.fixture
def tiny_llama_tokenizer():
    # like DeepSeek-V4, this tokenizer ships no chat template
    tokenizer = AutoTokenizer.from_pretrained("nm-testing/tinysmokellama-3.2")
    assert tokenizer.chat_template is None
    return tokenizer


@pytest.fixture
def dsv4_model_path(tmp_path):
    """A local model path carrying a stub `encoding/encoding_dsv4.py`."""
    encoding_dir = tmp_path / "encoding"
    encoding_dir.mkdir()
    (encoding_dir / "encoding_dsv4.py").write_text(STUB_ENCODER_SOURCE)
    return str(tmp_path)


def _decode_rendered(text):
    return json.loads(text)


@pytest.mark.unit
def test_normalize_assistant_thought():
    # SWE-smith trajectories store the trace in `thought` and duplicate it in
    # `content`; the duplicate is dropped so it is not rendered twice
    messages = [
        {"role": "user", "content": "fix the bug"},
        {
            "role": "assistant",
            "thought": "inspect the code",
            "content": "inspect the code",
        },
    ]
    assert _normalize_messages(messages)[1] == {
        "role": "assistant",
        "reasoning_content": "inspect the code",
        "content": "",
    }


@pytest.mark.unit
def test_normalize_assistant_reasoning_content():
    # conversations written by the official encoder store the trace in
    # `reasoning_content`, which must survive normalization
    messages = [
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "content": "hello!",
            "reasoning_content": "the user greeted me",
        },
    ]
    assert _normalize_messages(messages)[1] == {
        "role": "assistant",
        "reasoning_content": "the user greeted me",
        "content": "hello!",
    }

    # `thought` takes precedence when both fields are present
    messages[1]["thought"] = "greet the user back"
    assert (
        _normalize_messages(messages)[1]["reasoning_content"] == "greet the user back"
    )


@pytest.mark.unit
def test_normalize_carries_tools_and_response_format():
    # `encode_messages` reads tool definitions and the response format from the
    # system message and renders them into the prompt, so they must be carried
    # through rather than dropped
    tools = [
        {
            "type": "function",
            "function": {"name": "get_weather", "parameters": {"city": "string"}},
        }
    ]
    response_format = {"type": "json_object"}
    messages = [
        {
            "role": "system",
            "content": "you are helpful",
            "tools": tools,
            "response_format": response_format,
        },
        {"role": "user", "content": "weather in paris?"},
    ]
    normalized = _normalize_messages(messages)
    assert normalized[0] == {
        "role": "system",
        "content": "you are helpful",
        "tools": tools,
        "response_format": response_format,
    }
    assert normalized[1] == {"role": "user", "content": "weather in paris?"}


@pytest.mark.unit
def test_normalize_tool_observations():
    tool_calls = [
        {"id": "call_1", "function": {"name": "run_tests", "arguments": "{}"}}
    ]
    messages = [
        {"role": "user", "content": "run the tests"},
        {
            "role": "assistant",
            "content": "",
            "thought": "",
            "tool_calls": tool_calls,
        },
        # SWE-smith observations carry a list of ids
        {"role": "tool", "tool_call_ids": ["call_1"], "content": "3 passed"},
        # OpenAI observations carry a scalar id and may use list-of-parts content
        {
            "role": "tool",
            "tool_call_id": "call_2",
            "content": [{"type": "text", "text": "logs here"}],
        },
    ]
    normalized = _normalize_messages(messages)

    # tool_calls pass through unchanged
    assert normalized[1]["tool_calls"] == tool_calls
    assert normalized[2] == {
        "role": "tool",
        "content": "3 passed",
        "tool_call_id": "call_1",
    }
    assert normalized[3] == {
        "role": "tool",
        "content": "logs here",
        "tool_call_id": "call_2",
    }


@pytest.mark.unit
def test_install_routes_apply_chat_template(tiny_llama_tokenizer, dsv4_model_path):
    install_dsv4_chat_template(
        tiny_llama_tokenizer, dsv4_model_path, thinking_mode="chat"
    )

    conversation = [{"role": "user", "content": "hello"}]
    text = tiny_llama_tokenizer.apply_chat_template(conversation)
    decoded = _decode_rendered(text)
    assert decoded["messages"] == conversation
    assert decoded["thinking_mode"] == "chat"
    assert decoded["drop_thinking"] is False

    # tokenize=True round trips the rendered text through the tokenizer
    input_ids = tiny_llama_tokenizer.apply_chat_template(
        conversation, tokenize=True, add_special_tokens=False
    )
    assert (
        input_ids == tiny_llama_tokenizer(text, add_special_tokens=False)["input_ids"]
    )


@pytest.mark.unit
def test_install_fetches_encoder_from_hub(
    tiny_llama_tokenizer, dsv4_model_path, monkeypatch
):
    # a model_path which is not a local directory is treated as a hub repo id
    downloads = {}

    def fake_download(repo_id, filename):
        downloads["repo_id"] = repo_id
        downloads["filename"] = filename
        return os.path.join(dsv4_model_path, "encoding", "encoding_dsv4.py")

    monkeypatch.setattr(deepseek_v4_patch, "hf_hub_download", fake_download)
    install_dsv4_chat_template(
        tiny_llama_tokenizer, "deepseek-ai/DeepSeek-V4-Flash-0731"
    )

    assert downloads == {
        "repo_id": "deepseek-ai/DeepSeek-V4-Flash-0731",
        "filename": "encoding/encoding_dsv4.py",
    }
    text = tiny_llama_tokenizer.apply_chat_template(
        [{"role": "user", "content": "hello"}]
    )
    assert _decode_rendered(text)["messages"] == [{"role": "user", "content": "hello"}]


@pytest.mark.unit
def test_install_sets_chat_template_placeholder(tiny_llama_tokenizer, dsv4_model_path):
    install_dsv4_chat_template(tiny_llama_tokenizer, dsv4_model_path)
    assert tiny_llama_tokenizer.chat_template == _DSV4_CHAT_TEMPLATE_PLACEHOLDER

    # the placeholder is a valid Jinja template which renders to an empty string;
    # conversations are rendered by the patched apply_chat_template instead
    template = ImmutableSandboxedEnvironment(
        trim_blocks=True, lstrip_blocks=True
    ).from_string(tiny_llama_tokenizer.chat_template)
    assert template.render(messages=[{"role": "user", "content": "hi"}]) == ""


@pytest.mark.unit
def test_ultrachat_dataset_after_install(tiny_llama_tokenizer, dsv4_model_path):
    # Regression test: prebaked chat datasets install their own generic Jinja
    # template when `chat_template` is None, and that template would be saved
    # into the checkpoint by `save_pretrained` even though calibration text is
    # rendered by `encode_messages`. The install must keep them from touching
    # `chat_template`.
    install_dsv4_chat_template(tiny_llama_tokenizer, dsv4_model_path)

    dataset = TextGenerationDataset.load_from_registry(
        "ultrachat_200k",
        dataset_args=DatasetArguments(dataset="ultrachat_200k"),
        split="train_sft",
        processor=tiny_llama_tokenizer,
    )
    assert isinstance(dataset, UltraChatDataset)

    # the dataset found a chat_template already set and left it alone
    assert tiny_llama_tokenizer.chat_template == _DSV4_CHAT_TEMPLATE_PLACEHOLDER
    assert tiny_llama_tokenizer.chat_template != UltraChatDataset.DEFAULT_CHAT_TEMPLATE

    # calibration text is still rendered by the installed encoder
    rendered = dataset.dataset_template(
        {"messages": [{"role": "user", "content": "hello"}]}
    )
    decoded = _decode_rendered(rendered["text"])
    # UltraChatDataset inserts an empty system message when one is missing
    assert decoded["messages"] == [
        {"role": "system", "content": ""},
        {"role": "user", "content": "hello"},
    ]
    assert decoded["drop_thinking"] is False


@pytest.mark.unit
def test_saved_tokenizer_keeps_placeholder(
    tiny_llama_tokenizer, dsv4_model_path, tmp_path
):
    # `tokenizer.save_pretrained` must write the placeholder (and not a generic
    # Jinja template installed by a prebaked dataset) into the checkpoint
    install_dsv4_chat_template(tiny_llama_tokenizer, dsv4_model_path)
    save_dir = tmp_path / "saved"
    tiny_llama_tokenizer.save_pretrained(save_dir)

    reloaded = AutoTokenizer.from_pretrained(save_dir)
    assert reloaded.chat_template == _DSV4_CHAT_TEMPLATE_PLACEHOLDER
