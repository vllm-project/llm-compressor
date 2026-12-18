# The Structure of Quantization Damage in LLMs: Why the Next Bit Should Be Spent Globally

- **Authors:** Jundong Hu, Shekar Ramachandran (PayPal AI)
- **Published:** 2026-11-15 (workshop paper, v2)
- **Link:** [arXiv:2609.01587](https://arxiv.org/abs/2609.01587)

## Summary

A causal-intervention study of where post-training quantization accuracy loss
actually concentrates, across 9 models spanning 4 model families and a
22-task evaluation suite. The paper tests whether damage-localization signals
can identify which layers most need restored precision, and whether spending
an extra bit is better allocated to a few "sensitive" layers or spread
globally across the network at finer granularity. All quantization in the
study is run with LLM Compressor 0.6.0.1, using GPTQ and AWQ at W4A16 with
group size 128.

## How LLM Compressor is used

LLM Compressor is the quantization implementation underlying every
experiment in the paper — not a comparison baseline, but the tool used to
produce every W4A16 checkpoint studied.

## Headline results

- None of the damage-localization signals tested reliably predict which
  layers are worth restoring to higher precision.
- Spending an extra bit at finer granularity across the whole network beats
  selectively restoring precision in the layers flagged as most "damaged," by
  21 to 52 points depending on the model and task.
- Quantization granularity accounts for roughly 5x more of the accuracy gain
  at 4-bit than the choice of algorithm (GPTQ vs. AWQ).

## Limitations and notes

This summary reflects the paper's own reported numbers; LLM Compressor
maintainers have not independently reproduced them. The paper's conclusions
are scoped to W4A16 GPTQ/AWQ with group-128 quantization on the 9 models and
22 tasks it studies — check the paper before extrapolating the
granularity-vs-algorithm finding to other bit-widths, schemes, or model
families.
