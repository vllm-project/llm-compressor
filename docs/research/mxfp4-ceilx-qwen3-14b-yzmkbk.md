---
title: "MXFP4 ceil_x observer on Qwen3-14B: rounding shared exponents up recovers accuracy lost to minmax"
tags:
  - MXFP4
  - ceil_x
  - Qwen3
  - RTN
---

<div class="entry-byline" markdown>
[![yzmkbk](https://github.com/yzmkbk.png?size=64){ .entry-avatar }](https://github.com/yzmkbk)
**[@yzmkbk](https://github.com/yzmkbk)** posted on **2026-11-10**
</div>

# MXFP4 ceil_x observer on Qwen3-14B: rounding shared exponents up recovers accuracy lost to minmax

## Summary

The evaluation below used the original BF16 ceil-log implementation. The current
`mxfp4_ceil_x` implementation scales observed min/max by `7 / 7.25` before standard
MXFP4 qparam generation; the task results below have not been rerun with that change.

Replacing the MXFP4 minmax shared exponent with a ceil-based exponent
(`ceil(log2(absmax / 7.25))`, the `ceil_x` observer) improved Qwen3-14B
weight-only MXFP4 accuracy by +1.52pp on GPQA Diamond and +3.00pp on AIME
(10-round averages), recovering roughly a quarter of the BF16-to-MXFP4 gap.

## Setup

- Model(s): `Qwen/Qwen3-14B`, baseline precision BF16
- Scheme/recipe: weight-only MXFP4A16 (E2M1 elements, 32-value blocks, E8M0
  shared exponents), `QuantizationModifier(targets="Linear",
  ignore=["lm_head"])`; weight observer `ceil_x` with the fixed divisor
  `c=7.25` (now registered as `mxfp4_ceil_x` in
  [PR #3492](https://github.com/vllm-project/llm-compressor/pull/3492)),
  compared against `memoryless_minmax`
- Calibration: none, data-free RTN weight quantization
- Hardware: 8x Ascend950PR, 114GB HBM per card, used for both quantization
  and serving
- Software/serving: vLLM; version not recorded
- Evaluation: GPQA Diamond and AIME, 10 rounds per task, accuracy in percent;
  harness settings (temperature, few-shot, seeds) not recorded

## Results

### Primary tasks

Accuracy is the mean over 10 rounds. Recovery is the fraction of the
minmax-to-BF16 gap closed by ceil_x.

| Configuration | GPQA Diamond | AIME | Recovery (GPQA / AIME) |
|---------------|-------------:|-----:|-----------------------:|
| BF16 baseline | 62.83% | 71.67% | - |
| MXFP4, `memoryless_minmax` | 55.91% | 60.33% | - |
| MXFP4, `ceil_x` (c=7.25) | **57.43%** | **63.33%** | 22% / 26% |

Per-round accuracy spread widely: GPQA rounds spanned 53.54-60.10%
(minmax) and 55.56-61.11% (ceil_x); AIME rounds, which have roughly 30
answers per round, spanned 53.33-66.67% (minmax) and 50.00-73.33%
(ceil_x). ceil_x won 6 of 10 rounds on both tasks.

## Observations

### Rounding the shared exponent up trades outlier truncation for resolution

The minmax path rounds each block maximum to the nearest magnitude E2M1 can
represent and switches to the coarser exponent once the scaled block maximum
reaches 7.0. Blocks whose scaled maximum lies in `[6, 7)` therefore cannot
represent their largest values (E2M1 tops out at 6.0) and truncate them. The
ceil_x observer instead computes `ceil(log2(absmax / c))` with a fixed divisor
`c = 7.25`: it keeps the finer exponent until the scaled block maximum passes
7.25, so 1-2 outliers per 32-value block may still be truncated, while the
remaining values quantize with a halved step size. The divisor is fixed rather
than configurable because it is specific to the E2M1 element format. `7.25` is the
boundary derived for Universal Optimal Scaling (UOS) in
[MXAttention](https://arxiv.org/abs/2607.24377); an offline sweep over
`[6.0, 12.0]` confirmed it for these weights.

### bfloat16 arithmetic at the exponent boundary matters

The `ceil(log2(absmax / c))` chain is evaluated in bfloat16 on purpose.
Log2 values just below an integer (for example -6.9936) round to the exact
integer under bfloat16's 8-bit mantissa, so `ceil` returns the coarser
exponent. Evaluating the same chain in float32 preserves the fraction,
returns the finer exponent for about 2% of groups, and measurably degraded
task accuracy in our runs. Reproducing this observer with other
precisions should keep this in mind.

### Improvements were consistent but modest

ceil_x improved both tasks over minmax, but roughly three quarters of the
BF16-to-MXFP4 gap remained. The gains are close to the per-round noise
floor on AIME despite the 10-round averaging.

### Limitations and next steps

The accuracy results cover a single model and a single scheme; other
architectures and formats (NVFP4, FP8) were not tested. The observer applies
the fixed heuristic directly and runs no grid search; the block-level
comparison below shows why. Evaluation harness settings and vLLM version
were not recorded.

## Block-level comparison of exponent rules

To see how much the choice of shared exponent matters, we compared three
rules on real weights: `memoryless_minmax`, `memoryless_mse` (the default
observer for MXFP4 without calibration data) and ceil_x. For each 32-value
block we recorded the exponent each rule picks and the squared
reconstruction error of the block. We also computed the error of the best
exponent per block, searching up to three exponents on either side of the
ceil_x choice. Weights were quantized to MXFP4 and dequantized, and the
error is relative to the squared norm of the weights.

Mean relative reconstruction error:

| Weights | `memoryless_minmax` | `memoryless_mse` | ceil_x | Best exponent per block |
|---|---:|---:|---:|---:|
| Qwen3-8B, 6 Linear layers | 0.01318 | 0.01310 | 0.01308 | 0.01304 |
| Qwen3.5-35B-A3B, 5 tensors of layer 20 | 0.01316 | 0.01306 | 0.01301 | 0.01298 |

The Qwen3.5-35B-A3B tensors are the expert gate-up and down projections
(first 32 experts), the linear-attention input and output projections, and
the shared expert down projection.

The three rules agree on most blocks: ceil_x and `memoryless_minmax` pick
different exponents in about 8% of the blocks, and ceil_x and
`memoryless_mse` in about 6%. `memoryless_mse` differs from
`memoryless_minmax` in under 2% of the blocks.

Two observations follow:

- Most of the error comes from rounding to 4 bits, not from the exponent.
  Even the best exponent per block is only about 1% better than
  `memoryless_minmax` on Qwen3-8B (1.4% on Qwen3.5-35B-A3B), and ceil_x is
  within 0.3% of that best.
- Searching finer exponents than ceil_x does not help: it lowers the error
  in under 0.4% of the blocks. Whatever improvement is left lies in coarser
  exponents, which the MSE search does not visit. On the weights above, a
  search over the ceil_x range and its halves returned the ceil_x exponent
  for every block. For this reason the `mxfp4_ceil_x` observer runs no
  search.

## Reproducing

Recipe and per-round results are in
[PR #3492](https://github.com/vllm-project/llm-compressor/pull/3492).
The quantization recipe:

```python
recipe = QuantizationModifier(
    targets="Linear",
    scheme="MXFP4A16",
    weight_observer="mxfp4_ceil_x",
    ignore=["lm_head"],
)
```

The `mxfp4_ceil_x` observer applies the fixed ceil_x heuristic measured
above directly and takes no options.
