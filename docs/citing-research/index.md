---
title: Citing Research
---

# Citing Research

A growing list of published papers that cite or build on LLM Compressor,
summarized at a high level for readers who want pointers into the broader
literature.

This is different from the [Open Research Hub](../research/index.md). Hub
entries are firsthand experiment logs written by the person who ran them, with
a byline, hardware, and calibration details you can ask follow-up questions
about. Entries here summarize work we did not author: third-party papers that
used LLM Compressor (or cite it) as part of their own research. We did not
reproduce their results, and a summary here is not an endorsement of a paper's
methodology or conclusions. Read the paper before relying on a number quoted
here.

## Papers

| Paper | Date | How LLM Compressor is used | Headline result |
|-------|------|------------------------------|------------------|
| [QDA: Closed-Loop LLM Quantization Design with Agents](qda-closed-loop-quantization-design.md) | 2026-11-17 | Extended as the 21-method baseline library their agent searches over | On GLM-5.3-Flash (320B MoE) NVFP4 W4A4, recovers 98.3% of FP8 accuracy vs. 96.9% for the best public checkpoint |
| [Why Gated DeltaNet Survives 4-Bit Quantization](gated-deltanet-nvfp4-qwen3-27b.md) | 2026-09-03 | Used directly to produce an NVFP4 W4A4 + FP8 KV-cache checkpoint of a 27B hybrid model | Matches BF16 within seed noise, 2.9x smaller, 14-19% faster prefill |
| [The Structure of Quantization Damage in LLMs](quantization-damage-structure.md) | 2026-11-15 | Used as the GPTQ/AWQ W4A16 quantization implementation for a 9-model damage-localization study | Granularity (how finely bits are spent) drives ~5x more of the 4-bit accuracy gain than algorithm choice (GPTQ vs. AWQ) |

## Adding an entry

Found a paper that cites or uses LLM Compressor? Open a pull request that adds
a short Markdown file to `docs/citing-research/`, linked from the table above.
Each entry should state:

- The paper's title, authors, arXiv (or other) link, and publication date.
- How the paper actually uses LLM Compressor: which algorithm/scheme, which
  models, and whether it is a direct dependency or just a citation.
- The paper's own headline quantitative result, in the paper's own terms.

Verify claims against the paper's own text before summarizing them; do not
rely on search snippets or abstracts alone. If a paper merely cites LLM
Compressor in related work without using it or reporting LLM-Compressor-based
results, it is not a good fit for this list.
