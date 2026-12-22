import argparse
from contextlib import nullcontext
from typing import Any

import torch
import transformers
from torch.utils.data import DataLoader
from transformers import AutoProcessor, AutoTokenizer, PreTrainedModel

from llmcompressor.args import DatasetArguments
from llmcompressor.pipelines.sequential.helpers import Subgraph, trace_subgraphs
from llmcompressor.transformers import TextGenerationDataset
from llmcompressor.utils.dev import skip_weights_download
from llmcompressor.utils.pytorch.module import get_no_split_params

__all__ = ["trace"]


def parse_args():
    parser = argparse.ArgumentParser(description="Trace a model into subgraphs")
    parser.add_argument("--model_id", type=str, required=True, help="The stub of the model to load")  # noqa: E501
    parser.add_argument("--model_class", type=str, required=True, help="The class name of the model")  # noqa: E501
    parser.add_argument("--sequential_targets", type=str, nargs="*", default=None, metavar="TARGET", help="List of targets for sequential tracing")  # noqa: E501
    parser.add_argument("--ignore", type=str, nargs="*", default=DatasetArguments().tracing_ignore, metavar="PATTERN", help="List of patterns to ignore during tracing")  # noqa: E501
    parser.add_argument("--modality", type=str, default="text", help="Modality of calibration dataset, defaults to text")  # noqa: E501
    parser.add_argument("--trust_remote_code", action=argparse.BooleanOptionalAction, default=False, help="Whether to trust model remote code")  # noqa: E501
    parser.add_argument("--skip_weights", action=argparse.BooleanOptionalAction, default=True, help="Whether to load the model with dummy weights")  # noqa: E501
    parser.add_argument("--device_map", type=str, default="cpu", help="Device to load model and inputs onto")  # noqa: E501
    parser.add_argument("--targets_per_subgraph", type=int, default=1, help="Number of sequential targets to include per subgraph")  # noqa: E501
    return parser.parse_args()


def trace(
    model_id: str,
    model_class: type[PreTrainedModel],
    sequential_targets: list[str] | str | None = None,
    ignore: list[str] | str = DatasetArguments().tracing_ignore,
    modality: str = "text",
    trust_remote_code: bool = False,
    skip_weights: bool = True,
    device_map: str | dict = "cpu",
    targets_per_subgraph: int = 1
) -> tuple[PreTrainedModel, list[Subgraph], dict[str, torch.Tensor]]:
    """
    Debug traceability by tracing a pre-trained model into subgraphs

    :param model_id: stub of the model to load
    :param model_class: class constructor of the pre-trained model. Can use either
        HF transformers classes or `Traceable` classes defined by LLM Compressor
    :param sequential_targets: targets for sequential tracing, defaults to automatic
        inference
    :param ignore: patterns to ignore during tracing
    :param modality: data modality for dummy tracing data, defaults to 'text'
    :param trust_remote_code: trust remote model code
    :param targets_per_subgraph: number of targets to include per subgraph

    Example usage from CLI
    llmcompressor.trace \
        --model_id Qwen/Qwen2-VL-2B-Instruct \
        --model_class Qwen2VLForConditionalGeneration \
        --sequential_targets Qwen2VLDecoderLayer \
        --ignore "lm_head" "re:visual.*" \
        --modality text
    """
    # Load model
    with skip_weights_download(model_class) if skip_weights else nullcontext():
        model = model_class.from_pretrained(
            model_id,
            device_map=device_map,
            trust_remote_code=trust_remote_code,
            use_kernels=False,
        )
    # tracing and memory planning run on the meta device, like the sequential
    # pipeline; weights are irrelevant to tracing, so drop them
    model.to_empty(device="meta")
    if modality == "text":
        processor = AutoTokenizer.from_pretrained(
            model_id, trust_remote_code=trust_remote_code
        )
    else:
        processor = AutoProcessor.from_pretrained(
            model_id, trust_remote_code=trust_remote_code
        )
    print("Loaded model")

    # Prepare sample data
    dataset_args = DatasetArguments(**get_dataset_kwargs(modality, ignore))
    dataset = TextGenerationDataset.load_from_registry(
        dataset_args.dataset,
        dataset_args=dataset_args,
        split=dataset_args.splits,
        processor=processor,
    )(add_labels=False)
    sample = next(iter(dataset))
    sample = collate_sample(sample, device=model.device, dtype=model.dtype)
    print("Loaded sample data")

    # infer sequential targets
    if sequential_targets is None:
        sequential_targets = get_no_split_params(model)
    if isinstance(sequential_targets, str):
        sequential_targets = [sequential_targets]

    # Attempt trace
    print(
        "\nAttempting trace\n"
        f"    model_id={model_id}\n"
        f"    model_class={model_class.__name__}\n"
        f"    dataset={dataset_args.dataset}\n"
        f"    split={dataset.split}\n"
        f"    inputs={sample.keys()}\n"
        f"    sequential_targets={sequential_targets}\n"
        f"    ignore={dataset_args.tracing_ignore}\n"
    )
    subgraphs, token_budget = trace_subgraphs(
        model,
        DataLoader([sample], batch_size=None),
        sequential_targets,
        dataset_args.tracing_ignore,
        targets_per_subgraph,
        batch_size=1,
        modifiers=[],
        gpu_memory_utilization=1,
    )
    print(f"Successfully traced model into {len(subgraphs)} subgraphs!\n")
    print(f"Estimated token budget: {token_budget}\n")

    return model, subgraphs, sample


def get_dataset_kwargs(modality: str, ignore: list[str]) -> dict[str, str]:
    dataset_kwargs = {
        "text": {
            "dataset": "ultrachat-200k",
            "splits": "test_sft[:1]",
            "max_seq_length": 4096,
        },
        "vision": {
            "dataset": "flickr",
            "splits": "test[:1]",
            "max_seq_length": 4096,
        },
        "audio": {
            "dataset": "peoples_speech",
            "splits": "test[:1]",
            "max_seq_length": 4096,
        },
    }
    common_kwargs = {
        "max_seq_length": 4096,
        "tracing_ignore": ignore,
    }

    if modality not in dataset_kwargs:
        raise ValueError(f"Modality must be one of {list(dataset_kwargs.keys())}")

    return dataset_kwargs[modality] | common_kwargs


def collate_sample(
    sample: dict[str, Any], device: str, dtype: torch.dtype | None = None
) -> dict[str, torch.Tensor]:
    """
    Convert a dataset sample into batched tensors for tracing

    :param sample: single sample produced by the dataset processor
    :param device: device to place tensors on
    :param dtype: dtype for floating point tensors, typically the model dtype
    :return: sample with a batch dimension, ready to pass to the model
    """
    for name, value in sample.items():
        if name in ("input_ids", "attention_mask") and torch.tensor(value).ndim == 1:
            sample[name] = torch.tensor([value], device=device)

        else:
            sample[name] = torch.tensor(value, device=device)

        # processors emit float32 features; match the model dtype like calibration does
        if dtype is not None and sample[name].is_floating_point():
            sample[name] = sample[name].to(dtype)

    return sample


def main():
    args = parse_args()

    if isinstance(args.ignore, str):
        args.ignore = [args.ignore]

    trace(
        model_id=args.model_id,
        model_class=getattr(transformers, args.model_class),
        sequential_targets=args.sequential_targets,
        ignore=args.ignore,
        modality=args.modality,
        trust_remote_code=args.trust_remote_code,
        skip_weights=args.skip_weights,
        device_map=args.device_map,
        targets_per_subgraph=args.targets_per_subgraph
    )


if __name__ == "__main__":
    main()
