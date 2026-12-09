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
| [OSFP4: Joint Optimization of Diagonal Smoothing and Block Scales for NVFP4 Quantization](osfp4-nvfp4-diagonal-smoothing.md) | 2026-10-06 | Ships an add-on package for LLM Compressor implementing the method and exporting vLLM-compatible checkpoints | On Llama-3.1-8B-Instruct W4A4, improves average accuracy from 76.34% (GPTQ) to 77.03% |
| [Replay the Curvature: Accurate and Scalable NVFP4 Quantization](replay-the-curvature-nvfp4-infra.md) | 2026-09-29 | Benchmarks LLM Compressor's distributed GPTQ infrastructure as a performance baseline (not an accuracy baseline) | On Qwen3.5-397B-A17B, reports 23.14x lower steady-layer GPTQ time than LLM Compressor |

## Adding an entry

Found a paper that cites or uses LLM Compressor? Open a pull request that adds
a short Markdown file to `docs/citing-research/`, linked from the table above.
Each entry should state:

- The paper's title, authors, arXiv (or other) link, and publication date.
- How the paper actually uses LLM Compressor: which algorithm/scheme, which
  models, and whether it is a direct dependency or just a citation.
- The paper's own headline quantitative result, in the paper's own terms.

Verify claims against the paper's own full text before summarizing them; do
not rely on search snippets or the abstract alone. Several confirmed papers in
this list (e.g. OSFP4) mention LLM Compressor only in an implementation
paragraph or experimental setup section, not in the abstract or related work,
so an abstract-only or title/keyword search will miss real usage. Conversely,
a title/repo-name match is not sufficient either: a paper's public code
repository may happen to be named with "llm-compressor" in it (e.g. as a
descriptive suffix chosen by the author) without the paper using or even
mentioning the LLM Compressor library anywhere in its body.

Search coverage: generic web search and search-engine snippets are not
reliable for finding citing papers — many relevant mentions only appear in a
paper's full body text, not its abstract, so a web search over abstracts
misses them. Prefer arXiv's own listing search
(`https://arxiv.org/search/?searchtype=all&query=...`), which indexes
titles/abstracts/comments directly, and run it with multiple phrasings
("llm compressor", "llm-compressor", "llmcompressor", "compressed-tensors")
since results differ by exact string. Arxiv's listing search does not index
full PDF body text either, so still confirm every candidate (and look for
further candidates) by fetching the actual paper and searching its full text.

Full-text verification: when fetching a paper, extract real text rather than
trusting an AI tool's summary of the raw file — PDF text is often stored in
compressed streams that general-purpose fetch/summarize tools can silently
fail to decode (and may then guess or hallucinate instead of reporting the
failure). Download the PDF and extract it with `pdftotext` (or equivalent) or
read the arXiv HTML version when available, then `grep -i` the extracted text
for "llm compressor", "llm-compressor", "llmcompressor", and
"compressed-tensors" and read the surrounding context for every hit. If a
paper merely cites LLM Compressor in related work, or only shares a repo-name
coincidence, without using it or reporting LLM-Compressor-based results, it is
not a good fit for this list.
