---
title: "Finding Overthink marker tokens from BF16 vs GPTQ W4A16 sampling on Qwen3 0.6B to 4B"
tags:
  - GPTQ
  - W4A16
  - Qwen3
  - Overthink
  - GSM8K
  - HumanEval
---

<div class="entry-byline" markdown>
[![sarvadnya2030](https://github.com/sarvadnya2030.png?size=64){ .entry-avatar }](https://github.com/sarvadnya2030)
**[@sarvadnya2030](https://github.com/sarvadnya2030)** posted on **2027-01-01**
</div>

# Finding Overthink marker tokens from BF16 vs GPTQ W4A16 sampling on Qwen3 0.6B to 4B

## Summary

Negative result. Ranking tokens by how much more often the GPTQ model samples them than BF16
did not give a useful penalty list: it did worse than the fixed 50-token Overthink list on
GSM8K and HumanEval at all three sizes, and much of the ranking was within seed-to-seed noise.
This is item 4 of [#3703](https://github.com/vllm-project/llm-compressor/issues/3703).

## Setup

- Models: `Qwen/Qwen3-0.6B` (revision `c1899de289`), `Qwen/Qwen3-1.7B` (`70d244cc86`),
  `Qwen/Qwen3-4B` (`1cfa9a7208`)
- Scheme: INT4 symmetric weights, group size 64, `targets="Linear"`, `ignore=["lm_head"]`,
  with `GPTQModifier`
- Calibration: `neuralmagic/calibration`, `LLM` config, shuffled with seed 42, 512 samples,
  truncated to 2048 tokens
- Compression: llm-compressor 0.15.0, compressed-tensors 0.20.1, transformers 5.21.0,
  torch 2.10.0+cu128
- Generation: vLLM 0.33.0 offline `LLM`, torch 2.14.0, transformers 5.20.2, `dtype="bfloat16"`,
  `max_model_len=6144`, `gpu_memory_utilization=0.85`, prefix caching off,
  `attention_backend="TRITON_ATTN"`, `VLLM_USE_FLASHINFER_SAMPLER=0`
- Sampling: thinking on, temperature 0.6, top_p 0.95, top_k 20, max 4096 tokens, seed 42
- Hardware: RTX A5000 Laptop 16 GB, i9-11950H. A driver update interrupted the study: the
  discovered-list GSM8K run on 4B and all 4B HumanEval runs used 580.196.11, the rest
  580.196.07
- Discovery: 200 GSM8K train questions. Counts inside `<think>` only, tokens used at least 30
  times in at least 10 replies, top 50 with ratio > 1
- Evaluation: 1319 GSM8K test questions (last number after `</think>` must equal the gold
  answer) and HumanEval, 164 tasks (last Python block run against the tests in a sandbox;
  reference solutions pass 164/164). Unfinished replies count as wrong
- Penalty: `lm_head` rows of the listed tokens scaled by exp(-0.5), the same edit as the
  Overthink converter, applied with my own script
- Lists: the 50 Overthink tokens (49 are single tokens in the Qwen3 tokenizer), 18 tokens
  suggested by @mrAndreyIsachenko on #3703, and the discovered 50

## Results

### GSM8K (correct % / mean output tokens / unfinished)

| | 0.6B | 1.7B | 4B |
|---|---|---|---|
| BF16 | 73.7 / 1728 / 164 | 79.5 / 2144 / 194 | 84.8 / 2069 / 142 |
| GPTQ | 69.4 / 1718 / 125 | 80.4 / 2113 / 197 | 82.0 / 2366 / 200 |
| GPTQ + 50 | 69.7 / 1406 / 72 | 83.9 / 1868 / 135 | 86.5 / 2079 / 130 |
| GPTQ + 18 | 71.0 / 1576 / 104 | 82.3 / 1957 / 170 | 85.2 / 2118 / 145 |
| GPTQ + discovered | 63.2 / 1895 / 209 | 77.4 / 2162 / 232 | 83.2 / 2255 / 174 |

Exact McNemar p against plain GPTQ, not corrected for multiple comparisons:

| | 0.6B | 1.7B | 4B |
|---|---|---|---|
| BF16 | 0.0005 | 0.43 | 0.003 |
| 50 | 0.90 | 5e-5 | 2e-7 |
| 18 | 0.19 | 0.02 | 0.0002 |
| discovered | 7e-6 | 0.002 | 0.19 |

### HumanEval (pass % / mean output tokens / p against plain GPTQ)

| | 0.6B | 1.7B | 4B |
|---|---|---|---|
| BF16 | 41.5 / 2621 / 0.10 | 71.3 / 2543 / 0.02 | 80.5 / 2408 / 0.001 |
| GPTQ | 35.4 / 2331 / - | 64.0 / 2886 / - | 71.3 / 2679 / - |
| GPTQ + 50 | 42.7 / 1837 / 0.07 | 63.4 / 2585 / 1.0 | 78.7 / 2318 / 0.04 |
| GPTQ + 18 | 39.6 / 2182 / 0.23 | 58.5 / 2741 / 0.12 | 73.2 / 2463 / 0.71 |
| GPTQ + discovered | 31.7 / 2991 / 0.39 | 56.1 / 2961 / 0.01 | 73.8 / 2510 / 0.57 |

### Which tokens shift

Top 15 inside `<think>` by GPTQ/BF16 frequency ratio, including ones within noise.

| model | token and ratio |
|---|---|
| 0.6B | `\\` 7.1, `}\n` 7.1, `for` 3.6, `ased` 3.1, `a` 3.0, ` you` 3.0, `Number` 2.9, ` actually` 2.4, `\".` 2.4, `how` 2.3, ` Is` 2.3, ` Suppose` 2.2, `?\"` 2.2, `s` 2.1, ` person` 2.1 |
| 1.7B | `\\` 5.8, `}\n` 5.8, `ased` 3.3, ` ph` 3.0, ` why` 2.7, ` meant` 2.6, ` parse` 2.6, ` m` 2.4, ` thing` 2.3, ` weeks` 2.0, ` statement` 2.0, ` were` 1.9, ` English` 1.8, ` works` 1.8, `r` 1.8 |
| 4B | ` buy` 3.3, ` additional` 2.4, ` making` 2.3, ` made` 2.1, ` combined` 2.1, ` through` 1.9, `),` 1.9, `a` 1.7, ` thought` 1.7, `how` 1.7, ` want` 1.7, ` ambiguous` 1.7, ` thinking` 1.7, ` moving` 1.7, ` order` 1.6 |

### Noise check

The same ratio for BF16 seed 43 against BF16 seed 42, with no quantization.

| | tokens > 1.5x, GPTQ | tokens > 1.5x, seed only | max ratio, GPTQ | max ratio, seed only |
|---|---|---|---|---|
| 0.6B | 41 | 22 | 7.1 | 2.5 |
| 1.7B | 30 | 14 | 5.8 | 2.1 |
| 4B | 27 | 17 | 3.3 | 3.3 |

## Observations

- On 0.6B and 1.7B the tokens clearly above noise were mostly LaTeX pieces and symbols.
  ` actually` was 2.4x on 0.6B, but 1.8x from the seed change alone.
- The 50-token list shortened GSM8K output by 12 to 18% at all three sizes, and raised
  accuracy on 1.7B and 4B.
- GPTQ gave longer GSM8K output than BF16 only on 4B (2366 vs 2069 tokens).
- I did not see the 50-token list lower HumanEval on these models. In plain GPTQ replies its
  tokens were 2.3 to 2.5% of tokens inside `<think>` and about 0.26% after it. HumanEval does
  not cover tool calls or diffs.
- A better discovery method would probably need a seed-noise control and a filter for symbols
  and common words. I have not tested either.

### Not tested

The lists applied to BF16 (so the gains cannot be attributed to repairing quantization
damage), other penalty strengths, more seeds per test run, other schemes, larger models and
llm-compressor's own `OverthinkPenalizer` code path.

## Reproduction

Scripts and per-model results: [sarvadnya2030/overthink-marker-discovery](https://github.com/sarvadnya2030/overthink-marker-discovery).

The penalty, applied to a saved checkpoint's `lm_head` weights (untied from the embeddings
where needed):

```python
head[token_ids] *= math.exp(-0.5)
```

The discovery ratio, with add-one smoothing on counts inside `<think>`:

```python
ratio = ((gptq_count + 1) / gptq_total) / ((bf16_count + 1) / bf16_total)
```
