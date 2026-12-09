# Why Gated DeltaNet Survives 4-Bit Quantization: NVFP4 W4A4 for the Recurrent Half of a Hybrid 27B LLM

- **Authors:** Sergii Kozyrev, Davyd Maiboroda (mnma.ai)
- **Published:** 2026-09-03
- **Link:** [arXiv:2609.04098](https://arxiv.org/abs/2609.04098)

## Summary

The authors investigate whether the recurrent (Gated DeltaNet) layers of a
hybrid attention/recurrent 27B model tolerate aggressive 4-bit quantization as
well as the attention layers do, and find that they do. They use LLM
Compressor to quantize all 496 linear layers of Qwen3.8-27B — including the
Gated DeltaNet layers — to NVFP4 W4A4, producing a checkpoint they call
"Minima," and also use LLM Compressor's KV-cache quantization scheme to apply
calibrated FP8 KV-cache scales.

## How LLM Compressor is used

This is a direct dependency, not just a citation: LLM Compressor is the tool
used to produce the quantized checkpoint, covering both the NVFP4 W4A4 weight
quantization across all linear layers and the FP8 KV-cache scheme.

## Headline results

- The NVFP4 W4A4 checkpoint matches BF16 accuracy within seed noise, averaging
  -0.52 points across a 5-task suite.
- The checkpoint is 2.9x smaller (17.5 GiB vs. the BF16 baseline).
- Prefill is 14-19% faster; time-to-first-token at 32K context drops from
  6.90s to 4.03s.
- Calibrated FP8 KV-cache scales recover 83% of a long-context perplexity
  penalty that appears without calibration.

## Limitations and notes

This summary reflects the paper's own reported numbers; LLM Compressor
maintainers have not independently reproduced them. The paper's central claim
is about the recurrent (Gated DeltaNet) architecture's quantization
tolerance specifically — check the paper for the task suite, context lengths,
and seeds used before generalizing the accuracy-recovery numbers to other
architectures or sequence lengths.
