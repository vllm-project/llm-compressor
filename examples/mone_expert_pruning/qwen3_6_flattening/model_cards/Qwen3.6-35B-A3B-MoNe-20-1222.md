---
base_model: Qwen/Qwen3.6-35B-A3B
library_name: transformers
tags:
- llm-compressor
- moe
- expert-pruning
- mone
- compressed-tensors
datasets:
- inference-optimization/RazorCal
- inference-optimization/qwen3.6-35b-a3b-swesmith-traces
---

# Qwen3.6-35B-A3B-MoNe-20-1222

[Qwen/Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) with **20% MoNe expert sparsity**,
created on 2026-12-22 with [LLM Compressor](https://github.com/vllm-project/llm-compressor).

> **Revision (2026-12-23):** recalibrated. The first upload (2026-12-22) was calibrated with an LLM Compressor
> tracing bug that dropped `cu_seq_lens` before it reached the model, so Gated DeltaNet layers leaked state
> across packed calibration samples. This revision was calibrated with the fix (commit `b119db8ee`).

In each of the 40 MoE layers, the 51 least salient of 256 routed experts are collapsed into
constant "novice" vectors (their mean output over the calibration tokens). **205 experts are retained per layer.**
The router keeps its original width, so novices still receive their routing weights. Per-layer retained
counts are recorded in `quantization_config.moe_sparsity_config` (`method: novice`). Weights are otherwise
unmodified bf16; the vision encoder, shared experts, attention and MTP layers are unchanged.

## Method

`MoNePruningModifier(sparsity=0.20)`. Expert saliency is
`S_j = ||std_tokens(f_j)||_2 * E_tokens[g_j * 1(j in top-k)]`, the product of expert `j`'s output
fluctuation and its mean routing score. Statistics were gathered layer by layer with the sequential
pipeline (`moe_calibrate_all_experts=False`, so experts only saw tokens routed to them), with each pruned
layer's outputs propagated to the next layer.

## Calibration data

~4.73M tokens, 2,172 samples:

| Source | Samples | Tokens |
|---|---|---|
| [inference-optimization/RazorCal](https://huggingface.co/datasets/inference-optimization/RazorCal) (all samples; rendered with the Qwen3.6 chat template, tools included) | 2,048 | 2,226,489 |
| [inference-optimization/qwen3.6-35b-a3b-swesmith-traces](https://huggingface.co/datasets/inference-optimization/qwen3.6-35b-a3b-swesmith-traces) (random subset, seed 0) | 124 | 2,500,064 |

RazorCal contains only 2.23M tokens in total, so all of it was used. No `loss_mask` was applied: every token
contributed to the statistics. No sample was truncated (the longest is 32,768 tokens).

Samples were packed with the flattening data collator (`data_collator="flattening"`): whole samples were
concatenated into batches of at most 437,927 tokens (the token budget that LLM Compressor's memory planner
chose for an A100 80GB), with no padding or truncation. Sequence boundaries were passed to the model through
`position_ids` and `cu_seq_lens`, using flash attention for full-attention layers and segment-aware kernels
for the Gated DeltaNet layers, so no sample attended to another.

## Reproduction

```python
from datasets import load_from_disk
from transformers import Qwen3_5MoeForConditionalGeneration
from llmcompressor import oneshot
from llmcompressor.modifiers.pruning import MoNePruningModifier
from llmcompressor.utils import load_context

with load_context(Qwen3_5MoeForConditionalGeneration):
    model = Qwen3_5MoeForConditionalGeneration.from_pretrained(
        "Qwen/Qwen3.6-35B-A3B", attn_implementation="kernels-community/flash-attn2"
    )

ds = ...  # RazorCal + SWE-smith traces mix described above, as `input_ids`

oneshot(
    model=model,
    dataset=ds,
    recipe=MoNePruningModifier(sparsity=0.20),
    data_collator="flattening",
    num_calibration_samples=len(ds),
    shuffle_calibration_samples=False,
    moe_calibrate_all_experts=False,
)
model.save_pretrained("Qwen3.6-35B-A3B-MoNe-20", save_compressed=True)
```

Created with LLM Compressor branch `kylesayrs/flattening-collator` (commit `b119db8ee`)
([vllm-project/llm-compressor#3730](https://github.com/vllm-project/llm-compressor/pull/3730)) on
transformers 5.24. The Gated DeltaNet causal conv was patched to respect packed-sequence boundaries
(`fla.modules.convolution.causal_conv1d` with `cu_seqlens`).

## Evaluation

Not yet evaluated.
