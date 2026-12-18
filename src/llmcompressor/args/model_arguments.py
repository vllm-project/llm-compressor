"""
Model argument classes for LLM compression workflows.

This module defines dataclass-based argument containers for configuring model
loading, tokenization, and preprocessing parameters. Supports various model
sources including HuggingFace model hub, local paths, and custom
configurations for compression workflows.
"""

from dataclasses import dataclass, field


@dataclass
class ModelArguments:
    """
    Model variables used for oneshot calibration, finetuning and
    stage runners (sequential run of oneshot and finetune).

    """

    model: str = field(
        metadata={
            "help": (
                "A pretrained model or a string as a path to pretrained model, "
                "HF stub, or model identifier from huggingface.co/models."
            )
        },
    )
    config_name: str | None = field(
        default=None,
        metadata={
            "help": "Pretrained config name or path if not the same as model_name"
        },
    )
    tokenizer: str | None = field(
        default=None,
        metadata={
            "help": "Pretrained tokenizer name or path if not the same as model_name"
        },
    )
    processor: str | None = field(
        default=None,
        metadata={
            "help": "Pretrained processor name or path if not the same as model_name"
        },
    )
    precision: str = field(
        default="auto",
        metadata={"help": "Precision to cast model weights to, default to auto"},
    )

    tie_word_embeddings: bool = field(
        default=True,
        metadata={
            "help": "Whether the model's input and output word embeddings "
            "should attempt to be left tied. False means always untie."
            " Note that this is only relevant if the "
            "model has a output word embedding layer."
        },
    )
    trust_remote_code_model: bool = field(
        default=False,
        metadata={
            "help": "Whether or not to allow for custom models to execute their "
            "own modeling files. This option should only be set to True for "
            "repositories you trust and in which you have read the code"
        },
    )
    # TODO: potentialy separate out/expand to additional saving args
    save_compressed: bool = field(
        default=True,
        metadata={"help": "Whether to compress models during save"},
    )
    streaming_save: bool = field(
        default=False,
        metadata={
            "help": (
                "Write compressed sequential subgraphs directly to model checkpoint "
                "shards during offload. Sequential checkpoint writes require "
                "output_dir, save_compressed=True, and layerwise_compression=True. "
                "Streaming consumes the final model's tensor storage; reload the "
                "checkpoint to reuse the model. "
                "Data-free execution uses the normal save path."
            )
        },
    )
    model_revision: str = field(
        default="main",
        metadata={
            "help": "The specific model version to use "
            "(can be a branch name, tag name or commit id)"
        },
    )
    # HfArgumentParser treats a str | int field as int and rejects "subgraph".
    # Programmatic oneshot calls can also supply an integer byte count.
    max_shard_size: str = field(
        default="subgraph",
        metadata={
            "help": (
                "For streaming saves, write one shard per subgraph by default. "
                "Set a size in bytes or use a string such as '20GB' to group "
                "tensors into size-limited shards."
            )
        },
    )
