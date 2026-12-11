# QDA: Closed-Loop LLM Quantization Design with Agents

- **Authors:** Xingyang Li, Tianlang Zhao, Song Han, Ligeng Zhu
- **Published:** 2026-11-17
- **Link:** [arXiv:2611.23388](https://arxiv.org/abs/2611.23388)

## Summary

QDA is an agent-driven system that searches post-training quantization (PTQ)
recipes in a closed loop, scoring candidate recipes quickly with output KL
divergence instead of running a full evaluation suite for every candidate.
The authors build their search library as an extension of LLM Compressor,
which they describe as covering 21 quantization methods in their setup, and
use LLM Compressor's `GPTQModifier` and `AWQModifier` as default baselines to
compare against.

## How LLM Compressor is used

LLM Compressor is the foundation their search library extends, not just a
baseline comparison point. The paper reports that building a single GPTQ
checkpoint for Qwen3.6-35B-A3B with LLM Compressor 0.13 took 16 GPU-hours,
against 0.42 GPU-hours for one QDA search iteration, and notes it took roughly
three weeks of engineering effort to add Qwen3-Next calibration support to
their LLM-Compressor-based pipeline.

## Headline results

- On GLM-5.3-Flash (a 320B-parameter MoE model) quantized to NVFP4 W4A4, QDA
  recovers 98.3% of FP8 accuracy, compared to 96.9% for the best available
  public vendor checkpoint at the same precision.
- Across four reasoning models at W4A16/W4A8/W3A16, QDA's discovered recipes
  beat the best public recipe by 0.9-2.2 points of average accuracy, using
  about 64 GPU-hours per search.

## Limitations and notes

This summary reflects the paper's own reported numbers; LLM Compressor
maintainers have not independently reproduced them. The comparison baselines
(GPU-hours for a single LLM Compressor GPTQ run, and the "best public recipe")
are defined by the authors' experimental setup — check the paper for the exact
models, hardware, and recipe configurations before drawing conclusions about
LLM Compressor's own GPTQ/AWQ performance in isolation.
