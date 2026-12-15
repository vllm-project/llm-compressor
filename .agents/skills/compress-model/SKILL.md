---
name: compress-model
description: >
  Create a script which, when run, generates a compressed variant of the given base model
args:
  model_stub:
    type: string
    description: HuggingFace model ID or local checkpoint path to the base model to generate a compressed variant of
    required: true
  variant:
    type: string
    description: Natural language description of the compression to apply to the model. For example, "FP8 MoEs", "NVFP4 MLPs", "MEP 25%", "MoNE 25%"
    required: false
  algorithm:
    type: string
    description: Which algorithm to apply to the model. For example, "RTN" (round-to-nearest), "GPTQ", "AWQ + GPTQ", "REAP", "RAZOR", "MoNE"
    required: false
---

# Compress a model

Generate — and run — a Python script that produces a compressed variant of a
base model and saves it as a compressed-tensors checkpoint. The runnable script
is the deliverable: it must execute end-to-end and leave a validated checkpoint
on disk.

Run all Python with the repository's own environment (for example
`.venv/bin/python` from the repo root), so `llmcompressor` and its dependencies
resolve correctly.

Sibling skills this one hands off to:

- [`add-pytorch-model`](../add-pytorch-model/SKILL.md) — port a standalone
  `torch.nn.Module` into a Custom Modeling Package.
- [`add-vllm-model`](../add-vllm-model/SKILL.md) — port a vLLM model definition
  into a Custom Modeling Package.

Working example scripts for every pathway below live under the repository's
top-level `examples/` directory (e.g. `examples/model_free_ptq/`,
`examples/quantization_w8a8_fp8/`, `examples/quantization_w4a4_fp4/`,
`examples/reap_expert_pruning/`, `examples/disk_offloading/`). Read the closest
one before writing a new script.

---

## Step 1 — Gather information about the model

Inspect the model **without downloading its weights** first:

```bash
.venv/bin/python tools/inspect_tensors.py <model_stub>
```

This reads only the safetensors headers and prints each tensor's name, shape,
and dtype plus each key group's share of total size. Also fetch the config:

```bash
curl -sL https://huggingface.co/<model_stub>/raw/main/config.json
```

From these two sources determine:

- **Total size** — sum of the inspect-tensors table. Drives the loading strategy
  (Step 4) and whether `model_free_ptq` is preferable (Step 3).
- **Per-decoder-layer memory** — the size of one `...layers.N.*` group. For the
  `oneshot` path, a single layer (plus its activations and any Hessians) must fit
  on one GPU while that layer is onloaded.
- **Dense vs MoE** — look for `num_experts` / `num_local_experts` and expert
  weight keys (`...experts...`). MoE changes both the targets (the experts) and
  the required `ignore` (the router/gate). **You must identify the exact
  router/gate layer names from the checkpoint** before writing the recipe.
- **Attention type** — standard MHA/GQA (`q_proj`/`k_proj`/`v_proj`/`o_proj`)
  vs MLA (DeepSeek-style `q_a_proj`, `q_b_proj`, `kv_a_proj_with_mqa`,
  `kv_b_proj`). MLA has fused/irregular shapes. Note any `self_attn.indexer` /
  `indexer.compressor` weights — these are sensitive and should be ignored.
- **MLP type** — plain `gate/up/down_proj`, or shared + routed experts.
- **Multimodal** — a `vision_config` / `audio_config`, or a
  `*ForConditionalGeneration` architecture, means a VLM/ALM. Use `AutoProcessor`
  (not `AutoTokenizer`), the specific architecture class (never
  `AutoModelForCausalLM`), and ignore the vision/audio towers.
- **Architecture class** — the `architectures[0]` field. Check it imports:
  `.venv/bin/python -c "from transformers import <Class>"`. This decides Step 2.
- **Block-scheme compatibility** — if considering a block-scaled scheme
  (`FP8_BLOCK`, MXFP4), confirm the relevant weight dims are multiples of the
  block size (128). If not, prefer a per-channel/per-group scheme
  (`FP8_DYNAMIC`, NVFP4).

## Step 2 — Ensure modeling code exists

`oneshot` loads the model through `transformers`, so it needs a modeling
definition for the architecture. If `architectures[0]` does **not** import from
`transformers`:

- The author ships a standalone `torch.nn.Module` (e.g. an `inference/model.py`)
  → use the [`add-pytorch-model`](../add-pytorch-model/SKILL.md) skill.
- Only a vLLM model definition exists → use the
  [`add-vllm-model`](../add-vllm-model/SKILL.md) skill.

Both produce a Custom Modeling Package under `src/llmcompressor/modeling/<arch>/`
exposing a `<Arch>ForCausalLM` class you then import and pass to `load_context`
and `from_pretrained` in the script.

You can often avoid this entirely: if the scheme is **data-free** (see Step 3),
`model_free_ptq` operates directly on the safetensors and needs **no** modeling
definition at all — the preferred route for brand-new or very large
architectures.

## Step 3 — Build the recipe

### Choose the entrypoint: `oneshot` vs `model_free_ptq`

**`model_free_ptq`** operates directly on the checkpoint's safetensors — no
`transformers` load, no model definition. Use it when **both**:

- the scheme is **data-free** (needs no calibration activations): `FP8_DYNAMIC`,
  `FP8_BLOCK`, `MXFP8`, `MXFP4`, weight-only INT schemes, or converting an
  existing checkpoint's format; **and**
- the model has no `transformers` definition, **or** it is very large (~1 TB+)
  where loading through `oneshot` is impractical.

It takes `scheme=` (or `config=`), an `ignore=` list, a `device=` (e.g.
`"cuda:0"` or a device list), and `max_workers=`. It can also run a `converter=`
first (for example a dequantizer, a format converter, or `AIMERExpertPruner`),
applying the PTQ last. It **cannot** do anything that requires calibration data.

**`oneshot`** loads the model (under `load_context`, Step 4) and runs the recipe,
optionally over a calibration dataset. Use it for everything requiring
calibration (NVFP4 activations, GPTQ, AWQ/SmoothQuant, REAP/RAZOR/MoNE expert
pruning), and as the default for any model with a `transformers` definition that
fits the loading strategy.

### Schemes (the quantization format)

Pass a preset scheme name to `scheme=` / a modifier, or compose `config_groups`
for finer control (below). Common presets:

- `FP8_DYNAMIC` — weights fp8 per-channel, activations fp8 dynamic per-token. No
  calibration. Broad hardware support (Ampere+). The safe FP8 default.
- `FP8_BLOCK` — weights fp8 with 128×128 block scaling, activations dynamic. No
  calibration. Best throughput on Hopper/Blackwell, but only when weight dims
  tile cleanly into 128×128.
- `MXFP8` — weights and activations in MX fp8. No calibration. AMD MI300X target.
- `NVFP4` — W4A4: weights fp4 per-group-16, activations fp4 with a calibrated
  global scale. **Requires calibration data** and the `oneshot` path.
- `MXFP4` — W4 micro-scaled fp4, data-free; usable via `model_free_ptq`.
- Weight-only INT (e.g. `W4A16`, `W8A8` int) — group/channel int weights.

### Map the `variant` to targets

The `variant` says *what* to compress. Build `config_groups` / `targets` and
`ignore` to match (patterns must match the model's real layer names from Step 1):

- **"FP8 MoEs"** — an FP8 scheme on the expert MLP layers
  (`targets=[r"re:.*mlp.*"]` or the expert-specific pattern); attention stays in
  high precision. Ignore the router/gate.
- **"NVFP4 MLPs"** — NVFP4 on the MLP/expert linears; attention untouched.
- **Mixed precision** (e.g. attention `FP8_BLOCK` + experts `NVFP4`) — one
  `config_groups` entry per target set (see "config_groups", below).
- **"MEP 25%"** — **MEP = MoE Expert Sparsity**: structurally reduce the experts
  per MoE layer by the given fraction (here 25%, i.e. `sparsity=0.25`) using one
  of the expert-pruning algorithms below.
- **"MoNE 25%"** — collapse the lowest-saliency 25% of experts per layer into
  constant "novice" vectors (`MoNePruningModifier(sparsity=0.25)`); a form of MEP
  that keeps the router width.

### Ignore rules (apply for every recipe)

Always ignore, using regexes matched against the model's actual layer names:

- `lm_head` and token embeddings — `["lm_head"]` (and `re:.*embed_tokens` if a
  group targets it).
- **MoE router/gate layers** — quantizing these degrades routing. Derive the
  exact name from Step 1, escape literal dots, and anchor with `$` so a gate
  (`mlp.gate`) is not confused with a projection (`gate_proj`). Examples to
  verify against the real architecture: `"re:.*mlp\.gate$"`,
  `"re:.*shared_expert_gate.*"`, `"re:.*router$"`, `"re:.*mlp\.router.*"`. Use a
  raw string (`r"..."`) for any pattern containing a backslash. If the router is
  an `nn.Parameter` rather than an `nn.Linear`, `targets="Linear"` won't hit it,
  but list it in `ignore` anyway to document intent.
- **Norm layers** — `re:.*norm.*` (the `model_free_ptq` path already ignores
  `*norm`, routers, `lm_head`, and embeddings by default).
- **MLA indexer** — `re:.*self_attn\.indexer.*` for DeepSeek-like models.
- **Vision / audio towers** (multimodal only) —
  `["re:.*visual.*", "re:.*vision_tower.*"]`, `"re:.*audio.*"`.

Only add attention, embeddings, or projector layers to `ignore` when the user
explicitly asks to spare them.

### Map the `algorithm` to a modifier/converter

The `algorithm` says *how*. Default to **RTN** (round-to-nearest) unless the user
asks otherwise.

| algorithm | construct | calibration | entrypoint |
|---|---|---|---|
| **RTN** | `QuantizationModifier(...)` | none (except NVFP4 activations) | `oneshot` or `model_free_ptq` |
| **GPTQ** | `GPTQModifier(...)` | required | `oneshot` |
| **AWQ + GPTQ** | `[AWQModifier(...), GPTQModifier(...)]` | required | `oneshot` |
| **REAP** (MEP) | `REAPPruningModifier(sparsity=...)` | required | `oneshot` |
| **RAZOR** (MEP) | `RazorPruningModifier(sparsity=...)` | required | `oneshot` |
| **MoNE** (MEP) | `MoNePruningModifier(sparsity=...)` | required | `oneshot` |
| **AIMER** (MEP) | `AIMERExpertPruner` converter | none (weights only) | `model_free_ptq` converter |

Imports:

```python
from llmcompressor.modifiers.quantization import QuantizationModifier, GPTQModifier
from llmcompressor.modifiers.transform.awq import AWQModifier
from llmcompressor.modifiers.transform.smoothquant import SmoothQuantModifier
from llmcompressor.modifiers.pruning import (
    REAPPruningModifier,
    RazorPruningModifier,
    MoNePruningModifier,
)
from llmcompressor.entrypoints.converter import AIMERExpertPruner
```

- **RTN** is the data-free baseline; good for FP8. Just a `QuantizationModifier`
  (or the `scheme=` argument of `model_free_ptq`).
- **GPTQ** improves accuracy at the cost of calibration time; works with any
  scheme. Useful parameters: `scheme`/`config_groups`, `targets`, `ignore`,
  `actorder="static"` (recommended), `dampening_frac=0.01` (raise if Hessian
  inversion fails), `block_size=128`, `offload_hessians=True` for very large
  (~1 TB+) models to save GPU memory.
- **AWQ + GPTQ** — a transform (`AWQModifier`, or `SmoothQuantModifier`) placed
  **first** in a recipe list redistributes quantization difficulty before the
  quantization modifier runs. All transforms require calibration data.
- **Expert pruning (MEP)** — `REAP`, `RAZOR`, and `MoNE` modifiers take
  `sparsity` (fraction removed per layer, `[0, 1)`) and run during calibration;
  they can be combined with a quantization modifier in a recipe list (prune,
  then quantize). `AIMER` is calibration-free (scores experts from weights
  alone) and runs as a `model_free_ptq` converter.

### config_groups (fine-grained / mixed precision)

Instead of a single `scheme=`, map named groups to `QuantizationScheme`s (or
plain dicts) to quantize different layers differently:

```python
from compressed_tensors.quantization import QuantizationScheme
from compressed_tensors.quantization.quant_scheme import FP8_BLOCK, NVFP4
from llmcompressor.modifiers.quantization import QuantizationModifier

recipe = QuantizationModifier(
    config_groups={
        "attention": QuantizationScheme(targets=[r"re:.*self_attn\..*"], **FP8_BLOCK),
        "experts": QuantizationScheme(targets=[r"re:.*mlp.*"], **NVFP4),
    },
    ignore=["lm_head", r"re:.*mlp\.gate$"],
)
```

`scheme=` and `config_groups=` are mutually exclusive. The same `config_groups`
work with `GPTQModifier`.

### Calibration data

Required for GPTQ, AWQ/SmoothQuant, NVFP4, and every expert-pruning algorithm
except AIMER. Load → preprocess into a `"text"` (or chat-templated) column →
tokenize, then pass the dataset to `oneshot`; or pass a registered dataset by
name (the registered datasets live in
`src/llmcompressor/transformers/data/`, each declared with a
`@TextGenerationDataset.register(name=...)` decorator). Reasonable defaults:
`num_calibration_samples=256` (512 for GPTQ/transforms; MoE often benefits from
more), `max_seq_length=2048`. Data-free FP8 with a plain `QuantizationModifier`
needs no `dataset`.

## Step 4 — Pick how to load the model

**`oneshot` path — always load the model under `load_context`.** It linearizes
MoE experts so each expert becomes a targetable `nn.Linear` (restoring the
checkpoint's layout on save) and sets up offloaded / MTP loading:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from llmcompressor.utils import load_context

with load_context(AutoModelForCausalLM):  # or the specific VLM / custom class
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        device_map="auto_offload",       # fit as much as possible on CPU, rest to disk
        offload_folder="./offload_folder",
        max_memory={"cpu": 500e9},       # cap host RAM when needed
    )
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
```

- `device_map="auto_offload"` works for most models: it dispatches across
  GPU/CPU and spills the remainder to `offload_folder` on disk.
- `device_map="disk"` for the largest models when even CPU RAM is tight. (Saving
  disk-offloaded models requires a recent `transformers`; if save fails, upgrade
  it.)
- For a VLM/ALM or a Custom Modeling Package from Step 2, pass that specific
  class to both `load_context(...)` and `from_pretrained(...)`, and add
  `trust_remote_code=True` if it is not in standard `transformers`.
- Use the per-layer memory from Step 1 to confirm one decoder layer fits on a GPU
  during onloading.

**`model_free_ptq` path — no model load, no `load_context`.** It reads the
safetensors directly; route work with `device=` and lower `max_workers` if host
memory runs out.

## Step 5 — Write and run the script

- Place the script near the closest matching `examples/` subdirectory (e.g.
  `quantization_w8a8_fp8/`, `quantization_w4a4_fp4/`, `model_free_ptq/`,
  `reap_expert_pruning/`), named `<model_slug>_example.py`; or use a scratch
  directory for a one-off. Keep any downloaded model files in their own
  directory, separate from the script.
- Derive `SAVE_DIR` from the model name plus variant/algorithm, e.g.
  `Qwen3-30B-A3B-NVFP4-REAP-25`.
- Save the result:
  - `oneshot`: `model.save_pretrained(SAVE_DIR, save_compressed=True)` and
    `tokenizer.save_pretrained(SAVE_DIR)`.
  - `model_free_ptq`: writes to its `save_directory` directly.
- Run it: `.venv/bin/python <script>.py`.
- Iterate on failures:
  - **GPU OOM** → lower `max_memory`, switch `auto_offload` → `disk`, reduce
    `num_calibration_samples` / `max_seq_length`, or set `offload_hessians=True`
    for GPTQ.
  - **Host OOM (`model_free_ptq`)** → lower `max_workers`.
  - **Missing architecture class** → return to Step 2.
  - **Block-shape incompatibility** → switch `FP8_BLOCK` → `FP8_DYNAMIC`, or
    adjust `group_size`.
  - **Already-quantized source** (e.g. an fp8-block checkpoint) → dequantize
    first with a converter before applying the new scheme.
- If the script lives under `examples/`, run the repo's formatter (`make style`)
  before finishing.

## Step 6 — Validate the result

Confirm the compression actually landed:

```bash
.venv/bin/python tools/inspect_tensors.py <SAVE_DIR>
```

- Quantized weights appear in the expected dtype — `F8_E4M3` for FP8; packed
  `U8`/`I32` plus `weight_scale` / `weight_scale_2` / `global_scale` tensors for
  NVFP4/FP4. Ignored layers (router, `lm_head`, norms, towers) stay in the
  original dtype.
- Expert pruning (MEP): the expert dimension of the MLP weights is reduced by the
  requested fraction; MoNE additionally leaves novice constants.

Then inspect `<SAVE_DIR>/config.json`:

- A `quantization_config` block with the `format`, the `config_groups` / scheme,
  and the `ignore` list you intended.
- For expert pruning, a `moe_sparsity_config` (e.g. `method: "novice"` for MoNE)
  recording the per-layer retained expert counts.

Report what the inspection shows — dtypes, which layers were left alone, and the
size reduction — so the user can confirm it matches the requested variant.
