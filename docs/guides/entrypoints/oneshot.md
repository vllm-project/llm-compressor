# oneshot

`oneshot` is the primary entrypoint for post-training quantization (PTQ) when your algorithm or scheme requires calibration data. It loads a model through Hugging Face `transformers`, applies recipe-defined modifiers (such as GPTQ, AWQ, SmoothQuant, REAP, or QuantizationModifier), and optionally saves the compressed result.

## When to Use

Use `oneshot` when:

- Your quantization algorithm **requires calibration data** (GPTQ, AWQ, SmoothQuant, AutoRound, or REAP)
- Your scheme uses **static activation quantization** that requires calibration (FP8 per-tensor, INT8 per-tensor, NVFP4 with activations)
- Your model has a **Hugging Face model definition** available via `transformers`

For data-free schemes on models without a transformers definition, or when `oneshot` fails, see [`model_free_ptq`](model-free-ptq.md).

## Basic Usage

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import QuantizationModifier

model = AutoModelForCausalLM.from_pretrained("meta-llama/Meta-Llama-3-8B-Instruct")
tokenizer = AutoTokenizer.from_pretrained("meta-llama/Meta-Llama-3-8B-Instruct")

oneshot(
    model=model,
    recipe=QuantizationModifier(targets="Linear", scheme="FP8_DYNAMIC", ignore=["lm_head"]),
    output_dir="Meta-Llama-3-8B-Instruct-FP8",
)
```

## Lifecycle

The `oneshot` entrypoint runs three phases:

1. **Preprocessing**
    - Loads the model and tokenizer/processor from the provided identifiers or objects
    - Unties input and output embedding layers if they share tensors
    - Patches `save_pretrained` to support compressed-tensors serialization

2. **Calibration**
    - Wraps the model in a MoE calibration context (if applicable) to ensure all experts receive calibration data
    - Initializes modifiers defined in the recipe via a global `CompressionSession`
    - Runs calibration forward passes through the selected [pipeline](#calibration-pipelines)
    - Finalizes modifiers, applying any post-calibration transformations

3. **Postprocessing**
    - Saves the compressed model, tokenizer/processor, recipe, and config to `output_dir` (if specified)
    - Weights are saved in a compressed SafeTensors format via `compressed-tensors`

## Arguments

### Model Arguments

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `model` | `str \| PreTrainedModel` | — | HuggingFace model ID, local path, or a pre-loaded model instance |
| `tokenizer` | `str \| PreTrainedTokenizerBase \| None` | `None` | Tokenizer ID or path. Inferred from `model` if not set |
| `processor` | `str \| ProcessorMixin \| None` | `None` | Processor ID or path (for multimodal models). Inferred from `model` if not set |
| `config_name` | `str \| None` | `None` | Config name or path if different from `model` |
| `precision` | `str` | `"auto"` | Precision to cast model weights to on load (e.g. `"float16"`, `"bfloat16"`, `"auto"`) |
| `trust_remote_code_model` | `bool` | `False` | Allow custom model code from the repository |
| `save_compressed` | `bool` | `True` | Whether to save weights in compressed format |
| `model_revision` | `str` | `"main"` | Model version (branch, tag, or commit) |

### Recipe Arguments

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `recipe` | `str \| list \| None` | `None` | Path to a recipe file, a list of paths, or a modifier object / list of modifier objects |
| `recipe_args` | `list[str] \| None` | `None` | Recipe argument overrides in `"key=value"` format |
| `stage` | `str \| None` | `None` | Specific recipe stage to run. Runs all stages if not set |

### Dataset Arguments

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `dataset` | `str \| Dataset \| DatasetDict \| DataLoader \| None` | `None` | Dataset name (HuggingFace), a pre-loaded Dataset/DatasetDict, or a PyTorch DataLoader |
| `dataset_config_name` | `str \| None` | `None` | HuggingFace dataset configuration name |
| `dataset_path` | `str \| None` | `None` | Path to a local dataset (JSON, CSV, or DVC) |
| `num_calibration_samples` | `int` | `512` | Number of samples to use for calibration |
| `max_seq_length` | `int \| None` | `None` | Maximum sequence length after tokenization. Longer sequences are truncated. When `None`, the tokenizer's `model_max_length` is used |
| `batch_size` | `int \| str` | `1` | Calibration batch size, or `"auto"` to size batches by tokens to fit within `gpu_memory_utilization`. `"auto"` groups samples of similar length and falls back to 1 where memory cannot be estimated (no accelerator, `layerwise_decompression`, streamed data) |
| `data_collator` | `str \| Callable` | `"truncation"` | Batch collation strategy. `"truncation"` or `"padding"`, `"flatten"` to pack unpadded text samples into one row with `position_ids` restarting per sample, or a custom callable. `"flatten"` is for text models which build attention masks from `position_ids` (other model types are refused) and works best with `attn_implementation="flex_attention"` or flash attention; with eager or sdpa, `batch_size="auto"` falls back to 1. Automatic resizing also keeps the original batch size for custom collators and nested processor inputs. |
| `shuffle_calibration_samples` | `bool` | `True` | Whether to shuffle the dataset before selecting calibration samples |
| `text_column` | `str` | `"text"` | Dataset column to use as text input to the tokenizer/processor |
| `preprocessing_func` | `str \| Callable \| None` | `None` | Deprecated. Preprocess and tokenize custom datasets before passing them to `oneshot()`; see the [custom dataset example](https://github.com/vllm-project/llm-compressor/blob/main/examples/custom_dataset_example.py). This argument will be removed in a future release |
| `concatenate_data` | `bool` | `False` | Whether to concatenate samples to fill `max_seq_length` |
| `streaming` | `bool` | `False` | Stream data from a cloud-hosted dataset |
| `preprocessing_num_workers` | `int \| None` | `None` | Number of workers for dataset preprocessing |
| `dataloader_num_workers` | `int` | `0` | Number of workers for the DataLoader. Set to 2+ for faster loading if RAM allows |
| `moe_calibrate_all_experts` | `bool` | `True` | Route all tokens through all experts during calibration. Required for accurate MoE quantization |
| `min_tokens_per_module` | `float \| None` | `None` | Deprecated and has no effect. Will be removed in a future release |

For custom calibration data, apply formatting and tokenization with `Dataset.map()`
before calling `oneshot(dataset=processed_dataset, ...)`. The
[custom dataset example](https://github.com/vllm-project/llm-compressor/blob/main/examples/custom_dataset_example.py)
shows how to migrate from `preprocessing_func`.

### Pipeline Arguments

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `pipeline` | `str \| None` | `"independent"` | Calibration pipeline to use. See [Calibration Pipelines](#calibration-pipelines) |
| `sequential_targets` | `list[str] \| None` | `None` | Layer targets for the sequential pipeline (typically a single decoder layer class). Defaults to `no_split_modules` from the HF model definition |
| `sequential_offload_device` | `str` | `"cpu"` | Device to offload intermediate activations between sequential layers. Use `"cuda:1"` if a second GPU is available |
| `quantization_aware_calibration` | `bool` | `True` | Apply quantization during the calibration forward pass in the sequential pipeline |
| `layerwise_compression` | `bool` | `True` | Pack weights during calibration. Set `False` to defer packing until saving, or to avoid packing when exporting dense weights |
| `stage_weights_in_pinned_memory` | `bool` | `False` | Stage offloaded module tensors in pinned CPU memory before onloading them |
| `use_eager_attention` | `bool` | `False` | Force eager attention during tracing and calibration instead of using the model's configured attention implementation |

### Miscellaneous Arguments

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `output_dir` | `str \| None` | `None` | Directory to save the compressed model. Nothing is saved if `None` |
| `log_dir` | `str \| None` | `None` | Directory to write timestamped log files. Nothing is logged to file if `None` |

## Calibration Pipelines

The `pipeline` argument controls how calibration forward passes are run through the model.

| Pipeline | Description | Best For |
|----------|-------------|----------|
| `independent` | Each modifier manages its own forward passes independently *(default)* | Most use cases |
| `sequential` | Runs calibration layer-by-layer, offloading intermediate activations between layers | Large models that don't fit in GPU memory |
| `datafree` | Runs initialization and finalization without any forward passes | Data-free weight-only quantization |
| `basic` | Single set of forward passes shared across all modifiers | Simple post-hoc calibration |

## Examples

### FP8 Data-Free Quantization

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import QuantizationModifier

model = AutoModelForCausalLM.from_pretrained("meta-llama/Meta-Llama-3-8B-Instruct")
tokenizer = AutoTokenizer.from_pretrained("meta-llama/Meta-Llama-3-8B-Instruct")

oneshot(
    model=model,
    recipe=QuantizationModifier(targets="Linear", scheme="FP8_DYNAMIC", ignore=["lm_head"]),
    output_dir="Meta-Llama-3-8B-Instruct-FP8",
)
```

### GPTQ W4A16

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from llmcompressor import oneshot
from llmcompressor.modifiers.gptq import GPTQModifier

model = AutoModelForCausalLM.from_pretrained("meta-llama/Meta-Llama-3-8B-Instruct")
tokenizer = AutoTokenizer.from_pretrained("meta-llama/Meta-Llama-3-8B-Instruct")

oneshot(
    model=model,
    dataset="HuggingFaceH4/ultrachat_200k",
    recipe=GPTQModifier(targets="Linear", scheme="W4A16", ignore=["lm_head"]),
    num_calibration_samples=512,
    max_seq_length=2048,
    output_dir="Meta-Llama-3-8B-Instruct-W4A16-GPTQ",
)
```

### MoE Model with All-Expert Calibration

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import QuantizationModifier

model = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-4-Scout-17B-16E-Instruct")
tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-4-Scout-17B-16E-Instruct")

oneshot(
    model=model,
    dataset="HuggingFaceH4/ultrachat_200k",
    recipe=QuantizationModifier(
        targets="Linear",
        scheme="NVFP4",
        ignore=[
            "re:.*lm_head",
            "re:.*self_attn",
            "re:.*router",
            "re:.*vision_model.*",
            "re:.*multi_modal_projector.*",
            "Llama4TextAttention",
        ],
    ),
    num_calibration_samples=20,
    max_seq_length=2048,
    moe_calibrate_all_experts=True,
    output_dir="Llama-4-Scout-17B-NVFP4",
)
```

### REAP MoE Expert Pruning

Use `REAPPruningModifier` to structurally remove low-saliency experts from
Mixture-of-Experts layers. `sparsity` is the fraction of experts to remove per
layer, and `report_path` optionally writes per-expert statistics (routed-token
`count` and `saliency`, one inner list per MoE layer) to a `.json` report. Set
`sparsity=0.0` to only collect the report without modifying the model.
REAP only needs routed experts for its saliency calculation, so pruning-only
runs can set `moe_calibrate_all_experts=False`. When REAP is combined with a
quantization modifier, choose this setting based on whether the quantizer also
needs statistics from every expert.

```python
from llmcompressor import oneshot
from llmcompressor.modifiers.pruning import REAPPruningModifier

oneshot(
    model=model,
    dataset="perfectblend",
    recipe=REAPPruningModifier(
        sparsity=0.25,
        report_path="reap_report.json",
    ),
    num_calibration_samples=512,
    max_seq_length=2048,
    moe_calibrate_all_experts=False,
)
```

REAP can be followed by or combined with quantization in a recipe list. See
the [REAP examples](../../../examples/reap_expert_pruning/README.md) for
model-specific ignore patterns and combined FP8/NVFP4 recipes.

## Saving

With `layerwise_compression=True` (the default), quantized weights are packed during
calibration, including when `output_dir` is omitted. The first forward on the
returned model automatically decompresses its weights. Saving it compressed
afterward repacks those weights as needed.

Use `save_compressed=False` to export dense weights. Also set
`layerwise_compression=False` to avoid packing weights during calibration and then
unpacking them for the dense export. With layerwise compression disabled, compressed
saves pack the weights at save time.

The recommended way to save is via the `output_dir` argument, which automatically saves the model weights in compressed SafeTensors format along with the tokenizer/processor, recipe, and config:

```python
oneshot(..., output_dir="./my-compressed-model")
```

Alternatively, you can save manually after the call:

```python
model = oneshot(model=model, recipe=recipe)
model.save_pretrained("./my-compressed-model", save_compressed=True)
tokenizer.save_pretrained("./my-compressed-model")
```

For more details on save options, see [Saving a Compressed Model](../saving_a_model.md).
