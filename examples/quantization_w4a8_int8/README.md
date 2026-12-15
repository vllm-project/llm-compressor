# `int4` Weight and `int8` Activation Quantization (W4A8)

`llm-compressor` supports quantizing weights to 4-bit integers and activations to 8-bit integers, for memory savings and faster inference with `vLLM`.

The scheme used here has:
* Weights: 4-bit symmetric integers with group-wise scales, computed by round-to-nearest (RTN). No calibration data is needed.
* Activations: 8-bit symmetric integers with dynamic per-token scales, computed at runtime.

> In `vLLM`, `int4` weight / `int8` activation computation for linear and MoE layers is supported on Arm CPUs (AArch64). It uses the PyTorch `_dyn_quant_matmul_4bit` kernels, which are backed by KleidiAI.

## Installation

To get started, install:

```bash
pip install llmcompressor
```

## Quickstart

The example includes an end-to-end script for quantizing `openai/gpt-oss-20b`.

```bash
python3 gptoss_20b_example.py
```

The resulting model `gpt-oss-20b-W4A8-G64` is ready to be loaded into vLLM.

## Code Walkthrough

Now, we will step through the code in the example. There are five steps:
1) Load model
2) Prepare the model for quantization
3) Apply quantization
4) Save the model
5) Run and evaluate in vLLM

### 1) Load Model

`openai/gpt-oss-20b` is published in MXFP4. We load it with `Mxfp4Config(dequantize=True)`, which converts the weights to BF16 at load time.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, Mxfp4Config

model_id = "openai/gpt-oss-20b"
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    dtype=torch.bfloat16,
    quantization_config=Mxfp4Config(dequantize=True),
)
tokenizer = AutoTokenizer.from_pretrained(model_id)
```

### 2) Prepare the Model for Quantization

The weights are now plain BF16, but the model still refers to the MXFP4 checkpoint in two places:
* At load time, transformers recorded weight renames for MXFP4. Clear them, so they are not reversed when saving.
* `oneshot` validates the `config.json` at `model.name_or_path`, which still describes MXFP4. Point it at a copy of the dequantized BF16 config.

```python
import tempfile

model._weight_conversions = []

config_dir = tempfile.mkdtemp()
model.config.save_pretrained(config_dir)
model.config._name_or_path = config_dir
model.name_or_path = config_dir
```

gpt-oss stores the weights of all experts in a layer as fused 3D parameters, not as `nn.Linear` modules. `linearize_moe` splits them into one `nn.Linear` per expert projection, so the `"Linear"` target covers the experts.

```python
from llmcompressor.modeling.restructures.moe.linearize import linearize_moe

linearize_moe(model)
```

### 3) Apply Quantization

Next, we define the W4A8 scheme. The built-in `W4A8` preset uses a group size of 128. The gpt-oss-20b expert intermediate size (2880) is not divisible by 128, so this example uses a group size of 64.

The MoE router and `lm_head` stay in full precision.

> See the `Recipes` documentation for more information on recipes

```python
from compressed_tensors.quantization import QuantizationArgs, QuantizationScheme

from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import QuantizationModifier

scheme = QuantizationScheme(
    targets=["Linear"],
    weights=QuantizationArgs(
        num_bits=4,
        type="int",
        strategy="group",
        group_size=64,
        symmetric=True,
        observer="minmax",
    ),
    input_activations=QuantizationArgs(
        num_bits=8,
        type="int",
        strategy="token",
        symmetric=True,
        dynamic=True,
    ),
)

recipe = QuantizationModifier(
    config_groups={"group_0": scheme},
    ignore=["lm_head", "re:.*router.*"],
)
oneshot(model=model, recipe=recipe)
```

Weights are quantized with round-to-nearest and activation scales are computed at runtime, so `oneshot` needs no calibration dataset.

### 4) Save the Model

`oneshot` has already compressed the weights of each per-expert module. vLLM loads gpt-oss experts in their original fused 3D layout, so use `repack_moe` to pack them back into that layout before saving.

```python
from llmcompressor.modeling.restructures.moe.linearize import repack_moe

repack_moe(model)

SAVE_DIR = model_id.rstrip("/").split("/")[-1] + "-W4A8-G64"
model.save_pretrained(SAVE_DIR, save_compressed=True)
tokenizer.save_pretrained(SAVE_DIR)
```

We have successfully created a `w4a8` model with 4-bit integer weights and 8-bit integer activations!

### 5) Run and Evaluate in vLLM

With the model created, we can now load and run it in vLLM (after installing) on an Arm CPU.

```python
from vllm import LLM

model = LLM("./gpt-oss-20b-W4A8-G64")
```

We can evaluate perplexity with `lm_eval` (`pip install "lm_eval>=0.4.12"`). Run the following to measure WikiText perplexity:

```bash
lm_eval --model vllm \
  --model_args pretrained="./gpt-oss-20b-W4A8-G64",dtype=bfloat16,max_model_len=2048 \
  --tasks wikitext \
  --batch_size auto
```

Result on an Arm CPU, all 62 WikiText documents:

```bash
|Tasks   |Version|Filter|n-shot|    Metric     |   | Value  |   |Stderr|
|--------|------:|------|-----:|---------------|---|-------:|---|------|
|wikitext|      2|none  |     0|bits_per_byte  |↓  |  1.4259|±  |   N/A|
|        |       |none  |     0|byte_perplexity|↓  |  2.6869|±  |   N/A|
|        |       |none  |     0|word_perplexity|↓  |197.4083|±  |   N/A|
```

### Questions or Feature Request?

Please open up an issue on `vllm-project/llm-compressor`
