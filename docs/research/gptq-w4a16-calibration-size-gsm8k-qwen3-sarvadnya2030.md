---
title: "GPTQ W4A16 on Qwen3-1.7B: no calibration vs 64 vs 512 samples, scored on GSM8K"
tags:
  - GPTQ
  - W4A16
  - Qwen3
  - calibration
  - GSM8K
---

<div class="entry-byline" markdown>
[![sarvadnya2030](https://github.com/sarvadnya2030.png?size=64){ .entry-avatar }](https://github.com/sarvadnya2030)
**[@sarvadnya2030](https://github.com/sarvadnya2030)** posted on **2026-12-03**
</div>

# GPTQ W4A16 on Qwen3-1.7B: no calibration vs 64 vs 512 samples, scored on GSM8K

## Summary

On an 8 GB RTX 2070, data-free W4A16 lost 12.8 points of GSM8K accuracy against the FP16
baseline. GPTQ with 64 calibration samples cut the loss to 4.8 points in 92 s. Going to 512
samples took 776 s and gave a further 1.1 points, which I could not distinguish from noise.

## Setup

- Model: `Qwen/Qwen3-1.7B` (revision `70d244cc86`)
- Scheme: `W4A16` (INT4 symmetric weights, group size 128), `targets="Linear"`,
  `ignore=["lm_head"]`
  - `rtn`: `QuantizationModifier`, no data
  - `gptq64`, `gptq512`: `GPTQModifier`, static activation ordering
- Calibration: `neuralmagic/calibration`, `LLM` config, shuffled with seed 42, chat template
  applied, truncated to 2048 tokens. The 64 samples are the first 64 of the 512
- Hardware: GeForce RTX 2070 8 GB, driver 570.211.01, i7-10875H
- Compression: llm-compressor 0.15.0, compressed-tensors 0.20.1, transformers 5.21.0,
  torch 2.10.0+cu128
- Serving and eval: vLLM 0.19.1 offline `LLM`, compressed-tensors 0.15.0.1,
  transformers 5.22.2, torch 2.10.0+cu128, `dtype="float16"`, `max_model_len=2048`,
  `gpu_memory_utilization=0.85`, prefix caching off, `attention_backend="TRITON_ATTN"`
- Eval: full GSM8K test set (1319 questions), zero-shot, Qwen3 chat template with
  `enable_thinking=False`, greedy, `max_tokens=512`. Each prompt is the question followed by
  "End your reply with '#### <number>'." The last number in the reply is compared with the
  gold answer. Replies often copy the literal `<number>` placeholder (for example
  `#### <number> 18 ####`); taking the last number still reads the answer.

**The baseline is FP16, not BF16.** vLLM rejects BF16 on this card (compute capability 7.5,
8.0 required), and I did not run a BF16 reference elsewhere.

## Results

### Accuracy

| Configuration | GSM8K | vs FP16 | Replies cut off at 512 tokens | Output tokens |
|---------------|-------|---------|-------------------------------|---------------|
| FP16 baseline | 79.53% | | 23 | 257,071 |
| rtn (no data) | 66.72% | -12.81 | 123 | 330,184 |
| gptq64 | 74.75% | -4.78 | 54 | 282,869 |
| gptq512 | 75.89% | -3.64 | 33 | 293,628 |

Paired exact McNemar tests on per-question correctness (not corrected for multiple
comparisons):

| Comparison | Difference (points) | p |
|------------|---------------------|---|
| FP16 vs rtn | -12.81 | 2e-24 |
| FP16 vs gptq64 | -4.78 | 5e-05 |
| FP16 vs gptq512 | -3.64 | 0.0013 |
| rtn vs gptq64 | +8.04 | 1.5e-09 |
| gptq64 vs gptq512 | +1.14 | 0.37 |

### Cost, size and speed

| Configuration | Compression time | Peak torch GPU memory | Size on disk | vLLM weight memory | Batch output tok/s | Single request, 128 tokens |
|---------------|------------------|-----------------------|--------------|--------------------|--------------------|----------------------------|
| FP16 baseline | | | 4.08 GB | 3.22 GiB | 1568 | 1.71 s |
| rtn | 14 s | 1.45 GiB | 1.36 GB | 1.27 GiB | 1890 | 0.87 s |
| gptq64 | 92 s | 1.46 GiB | 1.36 GB | 1.27 GiB | 1887 | 0.87 s |
| gptq512 | 776 s | 1.60 GiB | 1.36 GB | 1.27 GiB | 1893 | 0.85 s |

The FP16 download is stored as BF16, so "size on disk" for the baseline is the original
checkpoint. Speed was measured separately from accuracy: batch is 256 GSM8K questions with
`ignore_eos` and 128 output tokens, median of 3 runs; single request is the median over 20
prompts. Each configuration started with the GPU at 55-58 C and ended at 84-85 C. The FP16
batch runs were uneven (1612, 1568, 1238 tok/s), so treat the batch speedup of about 1.2x as
rough. The single-request speedup of about 2x was much larger than that spread.

## Observations

- Calibration mattered a lot here, but more of it did not matter much. 64 samples is a
  reasonable first pass on a small card; 512 cost 8x the time for a gain this test could not
  confirm. A single seed and one calibration draw per size, so this is not a general rule.
- The uncalibrated model wrote 28% more output tokens than FP16 and hit the 512-token cap
  five times as often (123 vs 23). Part of its GSM8K loss goes along with replies that never
  finished. I did not rerun with a higher cap to separate the two effects.
- Even the best 4-bit run stayed 3.6 points under FP16.

### Setup gotchas on an older GPU and driver

- The current torch and vLLM releases I installed first were built for CUDA 13 and did not
  work with driver 570. torch 2.10.0 with vLLM 0.19.1 did.
- vLLM's default FlashInfer attention tried to JIT-compile on this card and failed on my
  machine because it looked for `/usr/local/cuda-11.8/bin/nvcc`. `attention_backend="TRITON_ATTN"`
  with `VLLM_USE_FLASHINFER_SAMPLER=0` avoided it. This may be specific to my install.

### Not tested

BF16 baseline, other models, `W4A16_ASYM`, other calibration datasets or seeds, `mse`
observers, thinking mode, and newer vLLM versions.

## Reproduction

```python
from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import GPTQModifier, QuantizationModifier

# rtn
oneshot(model=model, recipe=QuantizationModifier(targets="Linear", scheme="W4A16", ignore=["lm_head"]))

# gptq, N = 64 or 512; ds is the tokenized calibration subset described above
oneshot(model=model, dataset=ds, num_calibration_samples=N, max_seq_length=2048,
        recipe=GPTQModifier(targets="Linear", scheme="W4A16", ignore=["lm_head"]))
```
