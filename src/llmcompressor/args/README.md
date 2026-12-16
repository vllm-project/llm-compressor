# Input arguments for the `oneshot` entrypoint

Parsers in `llm-compressor` define the input arguments required for various entry points, including `oneshot`, `train`, and `eval`.

Each entry point (e.g., oneshot) carries out its logic based on the provided input arguments, `model`, `recipe`, and `dataset`.

```python
from llmcompressor import oneshot

model = ...
recipe = ...
dataset = ...
oneshot(model=model, recipe=recipe, dataset=dataset)
```

In addition, users can futher control execution by providing additional arguments. For example, to save the optimized model after completion, the `output_dir` parameter can be specified:

```python
oneshot(
    ..., 
    output_dir=...,
)
```

These input arguments can be overloaded into the function signature and will be parsed using Hugging Face's [argument parser](https://github.com/huggingface/transformers/blob/main/src/transformers/hf_argparser.py). The parsers define the acceptable inputs; therefore any arguments to be passed in must be defined.

`llm-compressor` uses three parsers, located in `llm_compressor/args`:
* ModelArguments
* DatasetArguments
* RecipeArguments


## ModelArguments
Handles model loading and saving. For example, `ModelArguments.model` can be a Hugging Face model identifier or an instance of `AutoModelForCausalLM`. The `save_compressed` flag is a boolean that determines whether the model is saved in compressed safetensors format to minimize disk usage. `streaming_save=True` writes checkpoint shards during the final sequential calibration pass, including execution through the basic or independent pipeline. That sequential pass requires `output_dir`, `save_compressed=True`, and `layerwise_compression=True`. By default, `max_shard_size="subgraph"` writes each completed subgraph as a separate shard. Set `max_shard_size` to a byte count or a string such as `"20GB"` to group tensors into size-limited shards; tensors larger than the limit are written whole. The basic pipeline treats the entire model as one subgraph. The pipeline stops its writer before session finalization; post-processing saves the metadata and publishes the checkpoint. Reload the checkpoint to reuse the model. Data-free execution keeps its ordinary offload and save behavior.

`oneshot()` runs post-processing automatically. If calling `Oneshot.apply_recipe_modifiers()` directly, call `post_process()` afterward to finish publishing the streamed checkpoint.

## DataArguments
Manages data loading and preprocessing. The dataset argument can specify a Hugging Face dataset stub or a local dataset compatible with [`load_dataset`](https://github.com/huggingface/datasets/blob/3a4e74a9ace62ecd5c9cde7dcb6bcabd65cc7857/src/datasets/load.py#L1905).

`preprocessing_func` is deprecated and will be removed in a future release. For custom formatting or tokenization, process the dataset before passing it to `oneshot()`. See the [custom dataset example](../../../examples/custom_dataset_example.py) for a complete calibration workflow.

## RecipeArguments
Defines the model recipe. A `recipe` consists of user-defined instructions for optimizing the model. Examples of recipes can be found in the `/examples` directory.
