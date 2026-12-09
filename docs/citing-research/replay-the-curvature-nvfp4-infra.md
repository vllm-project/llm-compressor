# Replay the Curvature: Accurate and Scalable NVFP4 Quantization for Large Language Model Inference

- **Authors:** Ruiyi Ding, Jie Li, Kang He, Ziyan Liu, Chengru Song, Yuedong Xu, Yuan Cheng (KlingAI Research, Fudan University)
- **Published:** 2026-09-29
- **Link:** [arXiv:2609.36654](https://arxiv.org/abs/2609.36654)

## Summary

The paper introduces Schur Replay, a GPTQ block-scale selection algorithm for
NVFP4 quantization, together with an execution infrastructure for quantizing
very large MoE models (hundreds of billions of parameters) across multiple
GPUs without holding full-precision weights, calibration activations, and
second-order state on one accelerator at once.

## How LLM Compressor is used

This is not a dependency: LLM Compressor is one of two public baselines
(alongside NVIDIA ModelOpt) the paper benchmarks its distributed GPTQ
**infrastructure** against. The accuracy/algorithm comparisons in the paper's
main tables (GPTQ, AWQ+GPTQ, MR-GPTQ, SmoothQuant+GPTQ, ScaleSweep, etc.) do
not include an "LLM Compressor" row — the library only appears as the
infrastructure baseline for distributed GPTQ runtime and memory. From the
paper: "LLM Compressor's documented distributed GPTQ assigns each module to
one owner rank; we found no public design [that] fully utilize[s] the
layerwise and parallel feature for efficient PTQ solving."

## Headline results

Infrastructure comparison on Qwen3.5-397B-A17B and Llama-3.3-70B-Instruct
(GPTQ quantization, measured on the authors' hardware):

| Metric | Schur Replay (ours) | ModelOpt | LLM Compressor |
|---|---|---|---|
| Steady-layer time, 397B (s) | 120.25 | 1,824.29 | 2,782.89 |
| 70B GPTQ total time (h) | 0.80 | 0.91 | 2.09 |
| Peak memory, 397B (GB/GPU) | 35.0 | 218.6 | 86.6 |

In a separate calibration-state scaling stress test on a mock Qwen3.5-397B
layer, LLM Compressor took 16.48s / 46.46s / 595.56s at 32 / 128 / 512
calibration blocks (vs. 8.51s / 10.63s / 46.89s for the paper's method), and
failed under host-memory pressure at 8,192 blocks, as did ModelOpt.

## Limitations and notes

This is an infrastructure/throughput comparison of LLM Compressor's
distributed GPTQ path (which uses a Hugging Face-based module assignment),
not an accuracy comparison — LLM Compressor does not appear in the paper's
accuracy/recovery tables. Numbers reflect the authors' own hardware (TP8/EP8
Megatron-style parallelism) and software versions at the time of writing, and
have not been independently reproduced by LLM Compressor maintainers. LLM
Compressor's distributed GPTQ support has continued to evolve since; check
the current [Distributed Oneshot guide](../guides/big_models_and_distributed/distributed_oneshot.md)
rather than assuming these numbers describe current performance.
