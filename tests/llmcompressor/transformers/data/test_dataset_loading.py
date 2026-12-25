import pytest
from datasets import Dataset, DatasetDict, IterableDataset, load_dataset
from transformers import AutoProcessor

from llmcompressor.args import DatasetArguments
from llmcompressor.datasets import format_calibration_data, get_processed_dataset
from llmcompressor.transformers import TextGenerationDataset


@pytest.mark.unit
def test_tokenizer_truncation_not_leaked(tiny_llama_tokenizer):
    # Regression test for #1418. Calibration tokenization passes
    # truncation=True/max_length, which transformers>=4.51 persists onto the fast
    # tokenizer's backend. That state would then be serialized into tokenizer.json
    # on save and silently break downstream inference (for VLMs, a large image
    # expands past max_length -> "Mismatch in image token count"). The saved
    # tokenizer must match the base model, so calibration must not leave
    # truncation/padding behind.
    backend = tiny_llama_tokenizer.backend_tokenizer
    truncation_before = backend.truncation
    padding_before = backend.padding

    manager = TextGenerationDataset.load_from_registry(
        "open_platypus",
        dataset_args=DatasetArguments(dataset="open_platypus", max_seq_length=64),
        split="train[:5%]",
        processor=tiny_llama_tokenizer,
    )
    manager()  # tokenizes calibration data; without the fix this leaks truncation state

    assert backend.truncation == truncation_before
    assert backend.padding == padding_before


@pytest.mark.unit
def test_concatenation_tokenization(tiny_llama_tokenizer):
    dataset_args = DatasetArguments(
        dataset="wikitext",
        dataset_config_name="wikitext-2-raw-v1",
        concatenate_data=True,
    )

    wiki_manager = TextGenerationDataset.load_from_registry(
        dataset_args.dataset,
        dataset_args=dataset_args,
        split="train[:5%]",
        processor=tiny_llama_tokenizer,
    )
    raw_dataset = wiki_manager.load_dataset()
    assert len(raw_dataset) > 0
    assert raw_dataset.split == "train[:5%]"
    assert raw_dataset.info.config_name == "wikitext-2-raw-v1"

    tokenized_dataset = wiki_manager(add_labels=True)
    assert "input_ids" in tokenized_dataset.features
    assert "labels" in tokenized_dataset.features
    assert len(tokenized_dataset) > 0
    for i in range(len(tokenized_dataset)):
        assert len(tokenized_dataset[i]["input_ids"]) == wiki_manager.max_seq_length


@pytest.mark.unit
@pytest.mark.parametrize(
    "wrap",
    [lambda dataset: dataset, lambda dataset: DatasetDict({"train": dataset})],
    ids=["dataset", "dataset_dict"],
)
def test_concatenation_raises_on_empty_result(tiny_llama_tokenizer, wrap):
    # Without max_seq_length, rows are packed into chunks of model_max_length tokens
    # and the remainder is dropped. These rows cannot fill one chunk.
    dataset_args = DatasetArguments(
        dataset=wrap(Dataset.from_dict({"text": ["hello world"] * 20})),
        concatenate_data=True,
    )
    manager = TextGenerationDataset.load_from_registry(
        "custom",
        dataset_args=dataset_args,
        split=None,
        processor=tiny_llama_tokenizer,
    )

    with pytest.raises(ValueError, match="empty dataset"):
        manager()


@pytest.mark.unit
def test_no_padding_tokenization(tiny_llama_tokenizer):
    dataset_args = DatasetArguments(dataset="open_platypus", pad_to_max_length=False)

    op_manager = TextGenerationDataset.load_from_registry(
        dataset_args.dataset,
        dataset_args=dataset_args,
        split="train[5%:7%]",
        processor=tiny_llama_tokenizer,
    )
    dataset = op_manager.load_dataset()  # load
    dataset = op_manager.map(  # preprocess
        dataset,
        op_manager.preprocess,
        batched=False,
        num_proc=op_manager.dataset_args.preprocessing_num_workers,
    )
    dataset = op_manager.rename_columns(dataset)  # rename
    assert len(dataset) > 0
    ex_item = dataset[0]["text"]
    assert "Below is an instruction that describes a task" in ex_item

    assert dataset.split == "train[5%:7%]"
    tokenized_dataset = op_manager(add_labels=True)
    assert "input_ids" in tokenized_dataset.features
    assert "labels" in tokenized_dataset.features
    print(tokenized_dataset[0]["input_ids"])

    for i in range(len(tokenized_dataset)):
        assert len(tokenized_dataset[i]["input_ids"]) <= op_manager.max_seq_length


@pytest.mark.unit
def test_max_seq_len_clipped(tiny_llama_tokenizer):
    dataset_args = DatasetArguments(dataset="open_platypus", max_seq_length=4096)

    op_manager = TextGenerationDataset.load_from_registry(
        dataset_args.dataset,
        dataset_args=dataset_args,
        split="train[95%:]",
        processor=tiny_llama_tokenizer,
    )

    assert op_manager.max_seq_length == tiny_llama_tokenizer.model_max_length


@pytest.mark.unit
def test_dataset_kwargs_and_percent(tiny_llama_tokenizer):
    dataset_args = DatasetArguments(
        dataset="wikitext",
        raw_kwargs={
            "data_files": {"train": "wikitext-2-raw-v1/train-00000-of-00001.parquet"}
        },
    )

    c4_manager_a = TextGenerationDataset.load_from_registry(
        dataset_args.dataset,
        dataset_args=dataset_args,
        split="train[5%:6%]",
        processor=tiny_llama_tokenizer,
    )
    raw_dataset_a = c4_manager_a.load_dataset()

    c4_manager_b = TextGenerationDataset.load_from_registry(
        dataset_args.dataset,
        dataset_args=dataset_args,
        split="train[6%:8%]",
        processor=tiny_llama_tokenizer,
    )
    raw_dataset_b = c4_manager_b.load_dataset()

    assert len(raw_dataset_b) == 2 * len(raw_dataset_a)


@pytest.mark.unit
@pytest.mark.parametrize(
    "dataset_key, dataset_config, split, do_concat",
    [
        ["gsm8k", "main", "train[:5%]", True],
        ["ultrachat_200k", "default", "train_sft[:1%]", False],
    ],
)
def test_datasets(tiny_llama_tokenizer, dataset_key, dataset_config, split, do_concat):
    dataset_args = DatasetArguments(
        dataset=dataset_key,
        dataset_config_name=dataset_config,
        concatenate_data=do_concat,
    )
    manager = TextGenerationDataset.load_from_registry(
        dataset_args.dataset,
        dataset_args=dataset_args,
        split=split,
        processor=tiny_llama_tokenizer,
    )
    raw_dataset = manager.load_dataset()
    assert len(raw_dataset) > 0
    assert raw_dataset.split == split
    assert raw_dataset.info.config_name == dataset_config

    tokenized_dataset = manager(add_labels=True)
    assert "input_ids" in tokenized_dataset.features
    assert "labels" in tokenized_dataset.features
    for i in range(len(tokenized_dataset)):
        if do_concat:
            assert len(tokenized_dataset[i]["input_ids"]) == manager.max_seq_length
        else:
            assert len(tokenized_dataset[i]["input_ids"]) <= manager.max_seq_length


@pytest.mark.unit
def test_evol(tiny_llama_tokenizer):
    dataset_args = DatasetArguments(
        dataset="evolcodealpaca",
        dataset_config_name=None,
        concatenate_data=False,
    )

    evol_manager = TextGenerationDataset.load_from_registry(
        dataset_args.dataset,
        dataset_args=dataset_args,
        split="train[:2%]",
        processor=tiny_llama_tokenizer,
    )
    raw_dataset = evol_manager.load_dataset()
    assert len(raw_dataset) > 0
    assert raw_dataset.split == "train[:2%]"

    tokenized_dataset = evol_manager(add_labels=True)
    assert "input_ids" in tokenized_dataset.features
    assert "labels" in tokenized_dataset.features
    for i in range(len(tokenized_dataset)):
        assert len(tokenized_dataset[i]["input_ids"]) <= evol_manager.max_seq_length


@pytest.mark.unit
def test_stream_loading(tiny_llama_tokenizer):
    dataset_args = DatasetArguments(
        dataset="wikitext",
        dataset_config_name="wikitext-2-raw-v1",
        concatenate_data=True,
        streaming=True,
    )

    manager = TextGenerationDataset.load_from_registry(
        dataset_args.dataset,
        dataset_args=dataset_args,
        split="train",
        processor=tiny_llama_tokenizer,
    )

    processed = manager(add_labels=True)
    assert isinstance(processed, IterableDataset)
    with pytest.raises(TypeError):
        # in streaming mode we don't know the length of the dataset
        _ = len(processed)

    # confirm tokenization of streamed item works correctly
    item = next(iter(processed))
    assert "labels" in item
    assert len(item["input_ids"]) <= manager.max_seq_length


@pytest.mark.unit
@pytest.mark.parametrize(
    "split_def",
    [
        "train[95%:]",  # new string format
        {
            "calibration": "train[:5%]"
        },  # old dict (calibration key - only accepted form)
    ],
)
def test_split_loading(split_def, tiny_llama_tokenizer):
    dataset_args = DatasetArguments(
        dataset="open_platypus",
        splits=split_def,
    )

    dataset = get_processed_dataset(
        dataset_args=dataset_args, processor=tiny_llama_tokenizer
    )

    assert dataset is not None
    assert isinstance(dataset, Dataset)


@pytest.mark.unit
@pytest.mark.parametrize(
    "split_def",
    [
        {"calibration": "train[:5%]"},  # deprecated dict form
        {"calibration": "train[:5%]", "train": "train[:5%]"},  # dict with extra keys
        ["train[:5%]"],  # deprecated list form
    ],
)
def test_split_dict_emits_deprecation_warning(split_def, tiny_llama_tokenizer):
    """Dict-based splits should emit a loguru deprecation warning."""
    import io

    from loguru import logger

    dataset_args = DatasetArguments(
        dataset="open_platypus",
        splits=split_def,
    )

    log_output = io.StringIO()
    handler_id = logger.add(log_output, level="WARNING")
    try:
        get_processed_dataset(dataset_args=dataset_args, processor=tiny_llama_tokenizer)
        log_text = log_output.getvalue()
        assert (
            "deprecated" in log_text.lower()
        ), f"Expected deprecation warning for dict splits, got: {log_text!r}"
    finally:
        logger.remove(handler_id)


@pytest.mark.unit
def test_split_none_returns_none_when_no_dataset():
    """splits=None with no dataset should return None (data-free flow)."""
    dataset_args = DatasetArguments(dataset=None, splits=None)
    result = get_processed_dataset(dataset_args=dataset_args, processor=None)
    assert result is None


@pytest.mark.unit
@pytest.mark.parametrize(
    "invalid_splits",
    [
        12345,  # invalid type
        {"train": "train[:5%]"},  # dict with non-calibration key
    ],
)
def test_split_invalid_input_raises_value_error(invalid_splits):
    """Unsupported splits types or non-calibration dict keys should raise ValueError."""
    dataset_args = DatasetArguments(dataset="open_platypus", splits=invalid_splits)
    with pytest.raises((ValueError, TypeError)):
        get_processed_dataset(dataset_args=dataset_args, processor=None)


@pytest.fixture
def open_platypus_dataset():
    num_calibration_samples = 64
    dataset = load_dataset("garage-bAInd/Open-Platypus")["train"]
    dataset = dataset.shuffle(seed=42).select(range(num_calibration_samples))
    return dataset


def test_load_tokenized_data(open_platypus_dataset, tiny_llama_tokenizer):
    num_calibration_samples = len(open_platypus_dataset)
    max_seq_length = 512

    def preprocess(sample):
        concat_text = "INPUT: " + sample.get("input", "")
        concat_text += "INSTRUCTIONS: " + sample.get("instruction", "")
        concat_text += "OUTPUT: " + sample.get("output", "")

        return tiny_llama_tokenizer(
            concat_text, padding=False, max_length=max_seq_length, truncation=True
        )

    tokenized_dataset = open_platypus_dataset.map(
        preprocess, remove_columns=["input", "output", "instruction", "data_source"]
    )

    dataset_args = DatasetArguments(
        dataset=tokenized_dataset, shuffle_calibration_samples=False
    )

    calib_dataset = get_processed_dataset(
        dataset_args=dataset_args,
        processor=tiny_llama_tokenizer,
    )

    assert len(calib_dataset) == num_calibration_samples
    data_cols = calib_dataset.column_names
    assert len(data_cols) == 2
    assert "input_ids" in data_cols
    assert "attention_mask" in data_cols

    calib_dataloader = format_calibration_data(
        dataset_args, calib_dataset, tiny_llama_tokenizer
    )
    assert len(calib_dataloader) == num_calibration_samples
    dataloader_sample = next(iter(calib_dataloader))["input_ids"]
    assert dataloader_sample[0].tolist() in calib_dataset["input_ids"]


@pytest.mark.unit
@pytest.mark.parametrize(
    "dataset_key, dataset_config, split, processor_id",
    [
        ["perfectblend", None, "train[:8]", None],
        ["open_platypus", None, "train[:8]", None],
        ["evolcodealpaca", None, "train[:8]", None],
        ["gsm8k", "main", "train[:8]", None],
        ["ultrachat_200k", None, "train_sft[:8]", None],
        ["wikitext", "wikitext-2-raw-v1", "train[:8]", None],
        ["razorcal", None, "train[:8]", None],
        ["cnn_dailymail", None, "train[:8]", None],
        # multimodal pre-baked datasets; only their text tokenization is
        # exercised, using a processor stub matching the expected processor type
        ["flickr", None, "test[:2]", "Qwen/Qwen3-VL-8B-Instruct"],
        ["peoples_speech", None, "test[:2]", "openai/whisper-large-v3"],
    ],
)
def test_prebaked_datasets_generate_no_padding(
    tiny_llama_path, dataset_key, dataset_config, split, processor_id
):
    """
    Every pre-baked dataset processed through get_processed_dataset should
    produce samples with no padding.

    The default data_collator is "truncation" and pad_to_max_length is False, so
    tokenization is run with padding=False. As a result, no sample may contain
    padding tokens.

    The no-padding check depends on the emitted features:
      - Text datasets and the vision dataset (flickr) emit `input_ids` plus an
        `attention_mask`. A sample is padded iff its attention_mask has a zero,
        so we assert every sample's attention_mask is all ones.
      - peoples_speech uses a Whisper processor which emits `decoder_input_ids`
        (no attention_mask). That sequence is a single, un-padded transcription
        ending in a single EOS/pad terminator, so we assert it is non-empty, is
        not entirely padding, and contains at most one pad token.

    Note: we intentionally do NOT assert on `pad_token_id in input_ids`. When a
    tokenizer defines no pad token, the framework substitutes the EOS token as
    the pad token (pad_token_id == eos_token_id), and EOS legitimately appears in
    the text -- so that check would produce false positives.

    "custom" is not a pre-baked HF dataset (it requires a local path), so it is
    not covered here.
    """
    processor = AutoProcessor.from_pretrained(
        processor_id if processor_id is not None else tiny_llama_path
    )

    dataset_args = DatasetArguments(
        dataset=dataset_key,
        dataset_config_name=dataset_config,
        splits=split,
    )

    dataset = get_processed_dataset(dataset_args=dataset_args, processor=processor)

    assert dataset is not None
    assert len(dataset) > 0

    if "attention_mask" in dataset.column_names:
        assert "input_ids" in dataset.column_names
        for i in range(len(dataset)):
            input_ids = dataset[i]["input_ids"]
            attention_mask = dataset[i]["attention_mask"]
            assert len(attention_mask) == len(input_ids)
            num_padded = len(attention_mask) - sum(attention_mask)
            assert num_padded == 0, (
                f"{dataset_key} sample {i} is padded with {num_padded} padding "
                f"token(s); attention_mask sum={sum(attention_mask)}, "
                f"len={len(attention_mask)}"
            )
    else:
        # whisper: `decoder_input_ids` (no attention_mask is emitted)
        assert "decoder_input_ids" in dataset.column_names
        pad_token_id = processor.tokenizer.pad_token_id
        for i in range(len(dataset)):
            ids = dataset[i]["decoder_input_ids"]
            if ids and not isinstance(ids[0], int):  # nested [[...]]
                ids = ids[0]
            assert len(ids) > 0
            assert not all(
                tok == pad_token_id for tok in ids
            ), f"{dataset_key} sample {i} decoder_input_ids is entirely padding"
            num_pad = ids.count(pad_token_id)
            assert num_pad <= 1, (
                f"{dataset_key} sample {i} decoder_input_ids has {num_pad} pad "
                f"tokens; padding should not be introduced"
            )
