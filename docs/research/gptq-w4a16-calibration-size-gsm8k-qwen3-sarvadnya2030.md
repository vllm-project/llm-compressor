---
title: "GPTQ W4A16 on Qwen3-1.7B: calibration size, AWQ, FP8 attention and SpinQuant on GSM8K"
tags:
  - GPTQ
  - W4A16
  - Qwen3
  - AWQ
  - FP8
  - SpinQuant
  - calibration
  - GSM8K
---

<div class="entry-byline" markdown>
[![sarvadnya2030](https://github.com/sarvadnya2030.png?size=64){ .entry-avatar }](https://github.com/sarvadnya2030)
**[@sarvadnya2030](https://github.com/sarvadnya2030)** posted on **2026-12-03**
</div>

# GPTQ W4A16 on Qwen3-1.7B: calibration size, AWQ, FP8 attention and SpinQuant on GSM8K

## Summary

On an 8 GB RTX 2070, data-free W4A16 lost 12.2 points of GSM8K accuracy against the FP16
baseline. GPTQ with 64 calibration samples cut the loss to 4.7 points. Going to 512 samples
took 8x as long and gave a further 1.7 points, which I could not distinguish from noise.
I then tried AWQ + GPTQ, FP8 attention projections and SpinQuant, as suggested in review.
None of them clearly beat plain GPTQ on this model and card.

## Setup

- Model: `Qwen/Qwen3-1.7B` (revision `70d244cc86`)
- Scheme: `W4A16` (INT4 symmetric weights, group size 128), `targets="Linear"`,
  `ignore=["lm_head"]`
  - `rtn`: `QuantizationModifier`, no data
  - `gptq64`, `gptq512`: `GPTQModifier`, static activation ordering
  - `awq64`, `awq512`: `AWQModifier(duo_scaling="both")`, then the same `GPTQModifier`
  - `fp8attn64`: GPTQ W4A16 outside attention, `FP8_DYNAMIC` on the attention projections
  - `spin12`, `spin124`: `SpinQuantModifier` (Hadamard, block size 128) with R1,R2 or R1,R2,R4,
    then GPTQ, 64 samples
- Calibration: `neuralmagic/calibration`, `LLM` config, shuffled with seed 42, chat template
  applied, truncated to 2048 tokens. The 64 samples are the first 64 of the 512
- Hardware: GeForce RTX 2070 8 GB, i7-10875H. Models were compressed on driver 570.211.01;
  all accuracy and speed numbers below were measured on driver 580.196.11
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
| FP16 baseline | 79.38% | | 25 | 257,241 |
| rtn (no data) | 67.17% | -12.21 | 132 | 331,447 |
| gptq64 | 74.68% | -4.70 | 62 | 283,729 |
| gptq512 | 76.35% | -3.03 | 29 | 293,931 |
| awq64 + gptq | 73.09% | -6.29 | 23 | 267,100 |
| awq512 + gptq | 73.62% | -5.76 | 89 | 262,345 |
| fp8attn64 | 75.21% | -4.17 | 42 | 270,944 |
| spin12 + gptq | 67.78% | -11.60 | 13 | 233,968 |
| spin124 + gptq (patched vLLM, see below) | 74.15% | -5.23 | 21 | 237,719 |

Paired exact McNemar tests on per-question correctness (not corrected for multiple
comparisons). Difference is first minus second:

| Comparison | Difference (points) | p |
|------------|---------------------|---|
| FP16 vs rtn | +12.21 | 3e-22 |
| FP16 vs gptq64 | +4.70 | 6e-05 |
| FP16 vs gptq512 | +3.03 | 0.0087 |
| gptq64 vs rtn | +7.51 | 2e-08 |
| gptq512 vs gptq64 | +1.67 | 0.18 |
| awq64 vs gptq64 | -1.59 | 0.23 |
| awq512 vs gptq512 | -2.73 | 0.028 |
| fp8attn64 vs gptq64 | +0.53 | 0.71 |
| spin12 vs gptq64 | -6.90 | 4e-07 |
| spin124 vs gptq64 | -0.53 | 0.73 |

How much to read into small gaps: running gptq64 a second time on the same driver gave
74.98% instead of 74.68%. Only 984 of 1319 replies were identical and 40 questions changed
between right and wrong.

Cross-check in plain transformers (no vLLM): gptq64 75.13%, spin12 67.63%, spin124 74.00%.

### Cost, size and speed

| Configuration | Compression time | Peak torch GPU memory | Size on disk | vLLM weight memory | Batch output tok/s | Single request, 128 tokens |
|---------------|------------------|-----------------------|--------------|--------------------|--------------------|----------------------------|
| FP16 baseline | | | 4.08 GB | 3.22 GiB | 1589 | 1.54 s |
| rtn | 14 s | 1.45 GiB | 1.36 GB | 1.27 GiB | 1893 | 0.84 s |
| gptq64 | 92 s | 1.46 GiB | 1.36 GB | 1.27 GiB | 1895 | 0.86 s |
| gptq512 | 776 s | 1.60 GiB | 1.36 GB | 1.27 GiB | 1897 | 0.83 s |
| awq64 + gptq | 899 s | 1.61 GiB | 1.36 GB | 1.27 GiB | 1893 | 0.85 s |
| awq512 + gptq | 9280 s | 6.28 GiB | 1.36 GB | 1.27 GiB | 1893 | 0.84 s |
| fp8attn64 | 86 s | 1.46 GiB | 1.53 GB | 1.43 GiB | 1863 | 0.91 s |
| spin12 + gptq | 123 s | 5.80 GiB | 1.98 GB | 1.85 GiB | 1817 | 0.86 s |
| spin124 + gptq | 162 s | 5.80 GiB | 1.99 GB | 1.85 GiB | not measured | not measured |

The FP16 download is stored as BF16, so "size on disk" for the baseline is the original
checkpoint. Speed was measured separately from accuracy: batch is 256 GSM8K questions with
`ignore_eos` and 128 output tokens, median of 3 runs; single request is the median over 20
prompts. Runs started with the GPU at about 55 C and ended at 84-86 C, and batch throughput
fell a few percent across the 3 runs, so gaps of 2% or less mean little. The SpinQuant
models are larger because `lm_head` is stored separately instead of being tied to the
embeddings.

## Observations

- Calibration mattered a lot here, but more of it did not matter much. 64 samples is a
  reasonable first pass on a small card; 512 cost 8x the time for a gain this test could not
  confirm. A single seed and one calibration draw per size, so this is not a general rule.
- The uncalibrated model wrote 29% more output tokens than FP16 and hit the 512-token cap
  about five times as often (132 vs 25). Part of its GSM8K loss goes along with replies that
  never finished. I did not rerun with a higher cap to separate the two effects.
- Plain W4A16 (rtn, GPTQ, AWQ) was about 1.2x faster than FP16 in batch and 1.8x faster
  for a single request.
- AWQ before GPTQ did not help, and at 512 samples it was slightly behind plain GPTQ (p = 0.028,
  which would not survive a correction for this many comparisons). It was also far slower to
  compress.
- FP8 attention projections gave no clear gain for 0.17 GB more. The 2070 has no native FP8,
  so vLLM ran those weights as weight-only FP8.
- SpinQuant with R1,R2 alone scored 6.9 points below plain GPTQ, in both vLLM and
  transformers. I don't know why: I did not evaluate the rotations without quantization.
  Adding R4 brought it back to about the GPTQ level.
- Scoring depends on the "last number" rule above. A strict parse of the `####` line gives much
  lower scores for every configuration and changes the ranking, because it mostly measures
  whether the reply follows the format.

### Setup gotchas on an older GPU and driver

- SpinQuant with R4 compresses but does not load in vLLM 0.19.1 on this card: the
  `hadacore_transform` op raises `cudaErrorNoKernelImageForDevice` (on both drivers I tried;
  on 580 also when called on its own). To score it, I replaced that op with a dense multiply by
  the same Sylvester Hadamard matrix that is stored in the checkpoint, scaled by 1/sqrt(128), and set
  `VLLM_DISABLE_COMPILE_CACHE=1` so a cached graph would not bypass the replacement. Transformers
  5.21.0 skipped the R4 weights on load, so the transformers cross-check adds R4 with a forward
  pre-hook. The vLLM replacement is shown under Reproduction.
- The current torch and vLLM releases I installed first were built for CUDA 13 and did not
  work with driver 570. torch 2.10.0 with vLLM 0.19.1 did.
- vLLM's default FlashInfer attention tried to JIT-compile on this card and failed on my
  machine because it looked for `/usr/local/cuda-11.8/bin/nvcc`. `attention_backend="TRITON_ATTN"`
  with `VLLM_USE_FLASHINFER_SAMPLER=0` avoided it. This may be specific to my install.

### Not tested

BF16 baseline, other models, `W4A16_ASYM`, other calibration datasets or seeds, `mse`
observers, thinking mode, speed of the patched R4 model, and newer vLLM versions.

## Reproduction

```python
from llmcompressor import oneshot
from llmcompressor.modifiers.gptq import GPTQModifier
from llmcompressor.modifiers.quantization import QuantizationModifier
from llmcompressor.modifiers.transform import SpinQuantModifier
from llmcompressor.modifiers.transform.awq import AWQModifier

# load a fresh model for each recipe
# rtn
oneshot(model=model, recipe=QuantizationModifier(targets="Linear", scheme="W4A16", ignore=["lm_head"]), output_dir="out-rtn")

# gptq, N = 64 or 512; ds is the tokenized calibration subset described above
oneshot(model=model, dataset=ds, num_calibration_samples=N, max_seq_length=2048,
        recipe=GPTQModifier(targets="Linear", scheme="W4A16", ignore=["lm_head"]),
        output_dir="out-gptq")

gptq = GPTQModifier(targets="Linear", scheme="W4A16", ignore=["lm_head"])
# pass the same dataset arguments as above
# awq: recipe=[AWQModifier(duo_scaling="both"), gptq]
# spin: recipe=[SpinQuantModifier(rotations=["R1", "R2"],  # or ["R1", "R2", "R4"]
#                                 transform_block_size=128, transform_type="hadamard"), gptq]
# fp8attn: recipe=[GPTQModifier(targets="Linear", scheme="W4A16", ignore=["lm_head", "re:.*self_attn.*"]),
#                  QuantizationModifier(targets="re:.*self_attn\\..*_proj$", scheme="FP8_DYNAMIC")]
```

### Running spin124 on this card

```python
# VLLM_DISABLE_COMPILE_CACHE=1 VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_USE_FLASHINFER_SAMPLER=0 python run_r4.py
import torch
import vllm._custom_ops as ops

def sylvester(n, device=None):
    h = torch.ones(1, 1, device=device)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h

def hadamard_dense(x, inplace=True):
    n = x.shape[-1]
    return ((x.float() @ sylvester(n, x.device)) * n ** -0.5).to(x.dtype)

ops.hadacore_transform = hadamard_dense  # top level, so the spawned engine process gets it too

if __name__ == "__main__":
    from vllm import LLM, SamplingParams
    llm = LLM(model="path/to/spin124", dtype="float16", max_model_len=2048,
              gpu_memory_utilization=0.85, enable_prefix_caching=False,
              attention_backend="TRITON_ATTN")
    out = llm.generate(["What is 12*7? Answer:"], SamplingParams(temperature=0, max_tokens=20))
    print(out[0].outputs[0].text)
```
