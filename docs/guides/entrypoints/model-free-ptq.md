# model_free_ptq

`model_free_ptq` is a PTQ entrypoint for **data-free quantization schemes** that operates directly on safetensors checkpoint files without requiring a Hugging Face model definition or loading the model through `transformers`.

## When to Use

Use `model_free_ptq` when:

- Your quantization scheme is **data-free** (e.g. FP8 dynamic, FP8 block, NVFP4A16, MXFP4/MXFP8)
- The model **does not have a Hugging Face transformers definition** (e.g. a newly released model not yet in transformers)
- `oneshot` **fails** for your model

For schemes that require calibration data (GPTQ, AWQ, SmoothQuant, static activation quantization), use [`oneshot`](oneshot.md) instead.

## Basic Usage

```python
from llmcompressor import model_free_ptq

model_free_ptq(
    model_stub="meta-llama/Meta-Llama-3-8B-Instruct",
    save_directory="Meta-Llama-3-8B-Instruct-FP8-BLOCK",
    scheme="FP8_BLOCK",
    device="cuda:0",
)
```

Note that the `lm_head`, embeddings, and any MoE router layers are ignored automatically (see [Default Ignores](#default-ignores)).

## QuantizationConfig

Use `config` instead of `scheme` when different data-free schemes should be
applied to different layers, or when the output should include an optional KV
cache quantization scheme. `scheme` and `config` are mutually exclusive. Each
config group provides its own targets and quantization scheme; when groups
overlap, the first matching group wins.

```python
from compressed_tensors.quantization import QuantizationConfig, QuantizationScheme
from compressed_tensors.quantization.quant_scheme import FP8_BLOCK, MXFP4
from llmcompressor import model_free_ptq

model_free_ptq(
    model_stub="inference-optimization/GLM-5.2-0.8B-A0.8B",
    save_directory="GLM-5.2-0.8B-A0.8B-MXFP4-FP8-BLOCK",
    config=QuantizationConfig(
        config_groups={
            "attention": QuantizationScheme(
                targets=[r"re:.*self_attn.*"],
                weights=FP8_BLOCK["weights"],
                input_activations=FP8_BLOCK["input_activations"],
            ),
            "mlp": QuantizationScheme(
                targets=[r"re:.*mlp.*"],
                weights=MXFP4["weights"],
                input_activations=FP8_BLOCK["input_activations"],
            ),
        }
    ),
    device="cuda:0",
)
```

## Multi-GPU Execution

Pass a list of devices to use multiple GPUs:

```python
from llmcompressor import model_free_ptq

model_free_ptq(
    model_stub="meta-llama/Meta-Llama-3-8B-Instruct",
    save_directory="Meta-Llama-3-8B-Instruct-FP8-BLOCK",
    scheme="FP8_BLOCK",
    device=["cuda:0", "cuda:1", "cuda:2", "cuda:3"],
)
```

When `device=None`, all visible CUDA devices are selected automatically. 

## How It Works

`model_free_ptq` processes each `.safetensors` file in the checkpoint independently, without ever loading the full model into memory as a `torch.nn.Module`. For each file:

1. **Validate** — check that all quantizable tensors can be quantized with the given scheme
2. **Initialize** — create a minimal `torch.nn.Linear` module for each weight tensor
3. **Calibrate** — compute scale and zero point directly from the weight tensor (data-free)
4. **Estimate** — validate on the meta device and estimate each shard's peak memory
5. **Compress** — schedule each shard on a suitable device and call `compress_module` from `compressed-tensors` to pack/quantize the weights
6. **Save** — write the compressed tensors back to disk

After all files are processed, the safetensors index and model config are updated with the quantization metadata.

Multiple files are processed in parallel. By default (`max_workers="auto"`), the number of workers is chosen from the number of safetensors files, the estimated memory of each job, the free memory of each device, and the available CPUs. Pass an integer to set it explicitly, for example when host memory is tight, since `"auto"` does not account for host memory.

## Arguments

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `model_stub` | `str \| PathLike` | — | HuggingFace model ID or path to a local directory containing safetensors files |
| `save_directory` | `str \| PathLike` | — | Directory to save the quantized checkpoint |
| `scheme` | `QuantizationScheme \| str \| None` | `None` | One quantization scheme to apply. Mutually exclusive with `config` |
| `config` | `QuantizationConfig \| None` | `None` | One or more data-free config groups, optionally including `kv_cache_scheme`; mutually exclusive with `scheme` |
| `ignore` | `Iterable[str]` | `()` | Module names or regex patterns to skip, in addition to the default ignores. Modules ending in `"norm"`, MoE router layers, `lm_head` and embedding layers are always ignored automatically |
| `max_workers` | `int \| "auto"` | `"auto"` | Upper bound on concurrent worker threads for processing safetensors shards. `"auto"` chooses it from the number of shards, their estimated memory, free device memory, and available CPUs. Effective concurrency may be lower when GPU memory is tight |
| `device` | `str \| torch.device \| list[str \| torch.device] \| None` | `None` | Device or devices to use. A list enables multi-GPU shard scheduling; `None` automatically selects all visible CUDA devices, or CPU when no accelerator is available |
| `converter` | `Converter \| None` | `None` | Optional `compressed-tensors` converter to apply before quantization, e.g. to convert modelopt-format checkpoints to compressed-tensors format |

## Standard Flow (Non-Microscale Schemes)

For schemes without a global scale (e.g. `FP8_BLOCK`, `FP8_DYNAMIC`), call `model_free_ptq` directly:

```python
from llmcompressor import model_free_ptq

model_free_ptq(
    model_stub="unsloth/Kimi-K2-Thinking-BF16",
    save_directory="Kimi-K2-Thinking-FP8-BLOCK",
    scheme="FP8_BLOCK",
    ignore=[
        "re:.*kv_a_proj_with_mqa$",
        "re:.*q_a_proj$",
    ],
    device="cuda:0",
)
```

## Microscale Flow (NVFP4A16)

NVFP4 weight-only quantization requires a **global scale** that is fused across
related weight groups (e.g. qkv projections, gate/up projections).
`model_free_ptq` handles this fusion directly, so no preprocessing step is
required — run it just like the non-microscale schemes above. The fused groups
are defined by `FUSED_MODULE_MAPPINGS` in `llmcompressor.observers.fused_mappings`,
which `oneshot` uses as well.

```python
from llmcompressor import model_free_ptq
from compressed_tensors.quantization import preset_name_to_scheme

nvfp4_scheme = preset_name_to_scheme("NVFP4A16", targets=["Linear"])
nvfp4_scheme.weights.observer = "memoryless_mse"
nvfp4_scheme.weights.observer_kwargs = {
    "grid": 200,
    "grid_type": "linear",
    "maxshrink": 1 - 0.8 / 1.8,
    "expand": 1.8,
    "patience": 0,
    "norm": 3.0,
    "magnitude_normalization": True,
}

model_free_ptq(
    model_stub="unsloth/Kimi-K2-Thinking-BF16",
    save_directory="Kimi-K2-Thinking-NVFP4A16",
    scheme=nvfp4_scheme, # "NVFP4A16"
    ignore=[
        "re:.*kv_a_proj_with_mqa$",
        "re:.*q_a_proj$",
    ],
    device="cuda:0",
)
```

`model_free_ptq` uses the observer and `observer_kwargs` stored in each scheme.
The example explicitly selects `memoryless_mse` and supplies the NVFP4 range
and objective settings because it runs outside a quantization modifier.

This example opts into an MSE search for the model-free path. To use the
standard data-free NVFP4 behavior instead, omit the observer override and let
the scheme use `memoryless_minmax`.

## Ignoring Layers

The `ignore` argument accepts module name strings or regex patterns prefixed with `re:`. Modules whose names end in `"norm"` are automatically ignored regardless of the `ignore` list.

```python
ignore=[
    "model.layers.0.mlp.down_proj",  # exact name match
    r"re:.*visual.*",                # regex: vision modules of a multimodal model
    r"re:.*mlp\.experts\.[0-3]\.",   # regex: the first four experts
]
```

### Default Ignores

MoE router layers, the `lm_head`, and embedding layers are ignored by default, even when targeted by a scheme (including the default `"Linear"` target). All are sensitive to quantization: routers are small (`num_experts x hidden_size`) and quantizing the routing logits degrades expert selection, while `lm_head` and `embed_tokens` are vocabulary-shaped and lose accuracy when quantized.

Model-based quantization already excludes routers and embeddings implicitly (they are not `nn.Linear` modules), and `lm_head` is conventionally ignored by hand. Because `model_free_ptq` matches tensor names without a model definition, these layers are ignored explicitly here instead. The default patterns cover common naming conventions:

| Pattern | Layers | Architectures |
|---------|--------|---------------|
| `re:.*mlp\.gate$` | MoE routers | Qwen, DeepSeek, GLM, Kimi, Cohere, OLMoE, ... |
| `re:.*block_sparse_moe\.gate$` | MoE routers | Mixtral, Kimi K3, dbrx, Phi, ... |
| `re:.*moe\.gate$` | MoE routers | Step3.5, Grok |
| `re:.*mixer\.gate$` | MoE routers | Nemotron |
| `re:.*router$` | MoE routers | Llama 4, gpt-oss, Trinity |
| `re:.*lm_head$` | lm_head | most architectures, at any depth |
| `re:.*embed_tokens$` | token embeddings | most architectures, including MTP layers |

The router patterns only match a bare `gate`/`router` submodule, so gate projections (`gate_proj`, `gate_up_proj`), shared expert gates (`shared_expert_gate`), and attention gates (`forget_gate`) remain quantizable. All patterns are merged into the config's ignore list (entries you pass yourself are kept and not duplicated), so they are also recorded in the saved `quantization_config` and respected when the checkpoint is loaded. They are defined in `DEFAULT_IGNORE` (`llmcompressor.entrypoints.model_free.converter`).

## Supported Schemes

`model_free_ptq` supports any data-free weight quantization scheme. Common presets:

| Scheme | Description |
|--------|-------------|
| `FP8_DYNAMIC` | FP8 weights with dynamic per-token activation quantization |
| `FP8_BLOCK` | FP8 weights with 128x128 block scales and dynamic per-group FP8 activations |
| `NVFP4A16` | NVFP4 weight-only quantization with FP8 group scales and a global scale |
| `MXFP4/MXFP8` | MXFP4 or MXFP8 quantization with MX-format microscales |
| `MXFP4xFP8` | MXFP4 weights with dynamic FP8 activations; commonly paired with FP8 weights on dense layers of MoE models |

Note: Many of these schemes, such as NVFP4 and MXFP4 may potentially lead to improved recovery when applied with a calibration algorithm that requires data, such as GPTQ. Consider comparing performance using oneshot.
For the full list of supported schemes and formats, see [Compression Schemes](../compression_schemes.md).
