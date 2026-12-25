# OSFP4: Joint Optimization of Diagonal Smoothing and Block Scales for NVFP4 Quantization

- **Authors:** Neriah Ben David, Ori Meir, Or Ordentlich (Hebrew University of Jerusalem, Pearl Research Labs)
- **Published:** 2026-10-06 (v1), revised 2026-11-23 (v2)
- **Link:** [arXiv:2610.08231](https://arxiv.org/abs/2610.08231)

## Summary

OSFP4 is an NVFP4 quantization scheme that jointly optimizes a per-group
diagonal smoothing transform and the NVFP4 block scales to minimize matrix-
product quantization error, accounting for whether weights are rounded with
round-to-nearest or GPTQ-style successive interference cancellation (SIC).
The paper's own abstract and related-work sections do not mention LLM
Compressor; it only appears in the implementation paragraph near the end of
the introduction, which is why an earlier search pass over abstracts/snippets
missed it.

## How LLM Compressor is used

Direct downstream dependency: "We provide an add-on package for LLM
Compressor [Red Hat AI & vLLM Project (2024)] that implements our OSFP4
quantization method and exports quantized models as vLLM checkpoints,
together with a vLLM plugin that supports the additional diagonal smoothing
layers."

## Headline results

On Llama-3.1-8B-Instruct (mean accuracy across MMLU-CoT, GSM8K, HellaSwag,
WinoGrande; BF16 baseline 79.22%):

| Configuration | Avg. accuracy | WikiText-2 PPL |
|---|---|---|
| BF16 | 79.22% | 7.22 |
| GPTQ (W4A4, FP-Quant) | 76.34% | - |
| MR-GPTQ (W4A4, FP-Quant) | 76.18% | - |
| Absmax RTN (W4A4) | - | 7.88 |
| OSFP4 W-SIC/X-RTN (W4A4) | **77.03%** | **7.67** |
| RTN (W4A16, weights only) | 77.67% | 7.55 |
| OSFP4 W-SIC (W4A16, weights only) | **78.42%** | **7.39** |

Across four additional models (Qwen3-8B, Mistral-7B-Instruct-v0.3, OLMo-3-7B-
Instruct, Qwen3-30B-A3B-Instruct MoE, Gemma-4-31B-IT), the paper reports OSFP4
attained the highest average accuracy among compared W4A4 schemes, and the
highest W4A16 average for most of those models. OSFP4 retains approximately
94-97% of vendor NVFP4 prefill throughput on the measured workloads.

## Limitations and notes

This summary reflects the paper's own reported numbers; LLM Compressor
maintainers have not independently reproduced them. Results are scoped to the
models, task suite, and calibration setup described in the paper (see its
Appendix E/F for full tables and additional models) — check the paper before
generalizing the accuracy/perplexity figures to other models or evaluation
protocols.
