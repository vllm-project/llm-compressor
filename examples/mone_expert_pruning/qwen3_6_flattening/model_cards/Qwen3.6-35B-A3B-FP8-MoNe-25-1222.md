---
base_model: RedHatAI/Qwen3.6-35B-A3B-FP8
library_name: transformers
tags:
- llm-compressor
- moe
- expert-pruning
- mone
- compressed-tensors
- fp8
datasets:
- inference-optimization/RazorCal
- inference-optimization/qwen3.6-35b-a3b-swesmith-traces
---

# Qwen3.6-35B-A3B-FP8-MoNe-25-1222

[RedHatAI/Qwen3.6-35B-A3B-FP8](https://huggingface.co/RedHatAI/Qwen3.6-35B-A3B-FP8) with **25% MoNe expert sparsity**,
created on 2026-12-22 with [LLM Compressor](https://github.com/vllm-project/llm-compressor).

> **Revision (2026-12-23):** recalibrated. The first upload (2026-12-22) was calibrated with an LLM Compressor
> tracing bug that dropped `cu_seq_lens` before it reached the model, so Gated DeltaNet layers leaked state
> across packed calibration samples. This revision was calibrated with the fix (commit `b119db8ee`).

In each of the 40 MoE layers, the 64 least salient of 256 routed experts are collapsed into
constant "novice" vectors (their mean output over the calibration tokens). **192 experts are retained per layer.**
The router keeps its original width, so novices still receive their routing weights. Per-layer retained
counts are recorded in `quantization_config.moe_sparsity_config` (`method: novice`).

The checkpoint uses the compressed-tensors format: FP8 (e4m3) weights with 128x128 block scales and dynamic
FP8 activations (`float-quantized`). The base checkpoint uses transformers' native `fp8` format, so it was first
converted losslessly to compressed-tensors: tensors were renamed (`weight_scale_inv` -> `weight_scale`) and
the FP8 weights themselves are unchanged. The retained experts keep their **original FP8 weights and block scales,
unchanged bit for bit**. Attention, linear-attention projections, shared experts, the vision encoder and
the (FP8) MTP layer are the same as the base model. Only the router
rows (reordered so retained experts come first) and the new `mlp.experts.novices` tensors differ.
`mone_retained_experts.json` maps each layer's retained experts to their original expert indices.

## Method

`MoNePruningModifier(sparsity=0.25)`. Expert saliency is
`S_j = ||std_tokens(f_j)||_2 * E_tokens[g_j * 1(j in top-k)]`, the product of expert `j`'s output
fluctuation and its mean routing score. Statistics were gathered layer by layer with the sequential
pipeline (`moe_calibrate_all_experts=False`, so experts only saw tokens routed to them), with each pruned
layer's outputs propagated to the next layer. Calibration ran on the FP8 model: experts were dequantized
exactly from their FP8 weights, and the other quantized modules ran from their compressed weights.

## Calibration data

~4.73M tokens, 2,172 samples:

| Source | Samples | Tokens |
|---|---|---|
| [inference-optimization/RazorCal](https://huggingface.co/datasets/inference-optimization/RazorCal) (all samples; rendered with the Qwen3.6 chat template, tools included) | 2,048 | 2,226,489 |
| [inference-optimization/qwen3.6-35b-a3b-swesmith-traces](https://huggingface.co/datasets/inference-optimization/qwen3.6-35b-a3b-swesmith-traces) (random subset, seed 0) | 124 | 2,500,064 |

RazorCal contains only 2.23M tokens in total, so all of it was used. No `loss_mask` was applied: every token
contributed to the statistics. No sample was truncated (the longest is 32,768 tokens).

Samples were packed with the flattening data collator (`data_collator="flattening"`): whole samples were
concatenated into batches of at most 401,388 tokens (the token budget that LLM Compressor's memory planner
chose for an A100 80GB), with no padding or truncation. Sequence boundaries were passed to the model through
`position_ids` and `cu_seq_lens`, using flash attention for full-attention layers and segment-aware kernels
for the Gated DeltaNet layers, so no sample attended to another.

## Reproduction notes

Created with LLM Compressor branch `kylesayrs/flattening-collator` (commit `b119db8ee`)
([vllm-project/llm-compressor#3730](https://github.com/vllm-project/llm-compressor/pull/3730)), the
compressed-tensors branch `kylesayrs/compressed-forward-merge`, and transformers 5.24, using these
run-script patches:
- The base checkpoint was converted with compressed-tensors' `FP8Converter` (`convert_checkpoint`).
- transformers' `CompressedTensorsDequantize` cannot expand FP8 block scales when fusing experts at load.
  The experts were instead dequantized with compressed-tensors' compressor (bit-exact).
- transformers cannot load the Qwen3.6 MTP layer, so it was excluded during calibration and copied
  unchanged from the converted base checkpoint.
- The Gated DeltaNet causal conv was patched to respect packed-sequence boundaries
  (`fla.modules.convolution.causal_conv1d` with `cu_seqlens`).

LLM Compressor saves the retained experts dequantized, so after calibration the original FP8 expert
tensors were restored. Each retained expert was matched to the base-checkpoint expert whose dequantized
weights are bit-identical.

## Evaluation

Not yet evaluated.
