---
title: "NVFP4, FP8, and INT4-AWQ thinking-mode quantization on Qwen3.8-27B (4,672 rollouts)"
tags:
  - NVFP4
  - FP8
  - AWQ
  - Qwen3.8
  - reasoning
---

<div class="entry-byline" markdown>
[![rekpero](https://github.com/rekpero.png?size=64){ .entry-avatar }](https://github.com/rekpero)
**[@rekpero](https://github.com/rekpero)** posted on **2026-12-01**
</div>

# NVFP4, FP8, and INT4-AWQ thinking-mode quantization on Qwen3.8-27B (4,672 rollouts)

## Summary

Across 4,672 paired thinking-mode rollouts of `Qwen3.8-27B` on 1x NVIDIA RTX PRO 6000 Blackwell (96 GB) in vLLM 0.34.0, FP8, NVFP4 (with both forced BF16 KV and shipped FP8 KV), and INT4-AWQ all showed **no measurable accuracy loss** on 16K MATH-500 and MMLU-Pro Hard-393. On 32K AIME 2024+2025, however, **every quantized scheme dropped 5.8 to 7.5 points** (`-7.5` FP8, `-6.7` NVFP4, `-5.8` INT4-AWQ) — driven by higher 32K cap truncation rates (`15.0%–15.8%` vs. `9.2%` BF16) rather than reasoning errors on completed traces. At the dense SLA knee, NVFP4 served `1,559.3 tok/s` (`3.02x` BF16) and cut cost per 1,000 solved AIME problems from `$20.97` to `$8.14`.

**Evidence:** full interactive tables, pre-registered paired bootstrap scripts, and all 7 CSVs are in [Spheron Research Study 4](https://www.spheron.network/research/qwen38-27b-thinking-quantization/), the [public research repo](https://github.com/spheronai/research/tree/main/2026-11-30-qwen38-27b-thinking-quantization), and the [Hugging Face dataset](https://huggingface.co/datasets/spheron/qwen38-27b-thinking-quantization) (CC BY 4.0 / MIT).

## Setup

- Models (pre-quantized Hugging Face checkpoints evaluated as shipped, with Arm C overriding KV cache to BF16 to isolate weights):
  - Arm A (BF16 baseline): `Qwen/Qwen3.8-27B`
  - Arm B (FP8): `Qwen/Qwen3.8-27B-FP8`
  - Arm C (NVFP4, forced BF16 KV): `unsloth/Qwen3.8-27B-NVFP4`
  - Arm F (NVFP4, shipped FP8 KV): `unsloth/Qwen3.8-27B-NVFP4`
  - Arm D (INT4-AWQ): `cyankiwi/Qwen3.8-27B-AWQ-INT4`
- Schemes compared: BF16 vs. FP8 vs. NVFP4 (BF16 KV and FP8 KV) vs. INT4-AWQ
- Serving: `vLLM 0.34.0` (`--max-model-len 40960`, `--reasoning-parser qwen3`, `enable_thinking: true`, `presence_penalty=0.0`)
- Evaluation suite: AIME 2024+2025 (60 problems x 2 rollouts = 120/arm, 32K cap), MATH-500 (500 problems, 16K cap), MMLU-Pro Hard-393 (393 Study 1 consensus-hard items, 16K cap); paired 10,000-resample bootstrap 95% CIs vs. Arm A (BF16)
- Throughput: 87 `vllm bench serve` dense sweeps (512 in / 2,048 out, concurrencies up to 128) with active-window `nvidia-smi` power logging
- Hardware: 1x NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB, 600 W limit), driver `595.91.07`, CUDA `13.2`, Ubuntu 24.04 LTS
- Dates: measured 2026-11-30 to 2026-12-01

## Results

### Paired thinking-mode accuracy and truncation rates

| Arm | Scheme | AIME 24+25 (32K) | AIME Delta vs. BF16 (95% CI) | AIME Trunc/Loop | MATH-500 (16K) | MMLU-Pro Hard (16K) |
| --- | --- | ---: | --- | ---: | ---: | ---: |
| A | BF16 baseline | 90.83% | — | 9.17% | 96.60% | 33.08% |
| B | FP8 | 83.33% | -7.50 pts [-15.00, -0.83] (loss) | 15.83% | 96.60% | 34.10% |
| C | NVFP4 (BF16 KV) | 84.17% | -6.67 pts [-11.67, -2.50] (loss) | 15.83% | 96.20% | 35.88% |
| F | NVFP4 (FP8 KV) | 83.33% | -7.50 pts [-12.50, -2.50] (loss) | 15.00% | 96.60% | — |
| D | INT4-AWQ | 85.00% | -5.83 pts [-10.83, -1.67] (loss) | 15.00% | 96.60% | 33.33% |

### Dense serving throughput and cost per 1,000 solved problems (`$2.712/h` dedicated)

| Arm | Scheme | C=1 tok/s | SLA Knee tok/s (C) | Peak tok/s (C=128) | AIME $/1k Solved | MATH-500 $/1k Solved | MMLU-Pro Hard $/1k Solved |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| A | BF16 baseline | 26.7 | 516.7 (C=24) | 1,195.8 | $20.97 | $3.26 | $36.02 |
| B | FP8 | 46.5 | 1,023.5 (C=32) | 2,020.1 | $12.36 | $1.65 | $17.51 |
| C | NVFP4 (BF16 KV) | 60.7 | 1,559.3 (C=48) | 2,306.9 | $8.14 | $1.07 | $10.34 |
| D | INT4-AWQ | 70.6 | 1,080.8 (C=24) | 1,966.3 | $10.72 | $1.52 | $16.54 |

*Note: Dense serving throughput sweeps were measured on Arms A–D (with BF16 KV cache). Arm F (`NVFP4 (FP8 KV)`) was run as an accuracy-only check against Arm C on AIME 24+25 and MATH-500 and is not included in the throughput/cost table above.*

## Observations

- **Quantization failure mode on 32K math is tail token inflation into the budget cap, not broken arithmetic.** On AIME 24+25, median completion length on wrong rollouts was exactly `32,768` across every arm, while NVFP4 mean tokens grew `+1,116.4` tokens (`1.086x` BF16, 95% CI `[1.018, 1.159]`). Repetition loop rates stayed low (`0.0%` BF16/NVFP4, `0.83%` INT4-AWQ, `2.50%` FP8).
- **Shipped FP8 KV cache on NVFP4 vs. forced BF16 KV (Arm F vs. Arm C):** Paired delta was inconclusive on AIME (`-0.83 pts`, CI `[-5.0, +4.17]`) and showed no measurable loss on MATH-500 (`+0.40 pts`, CI `[-0.8, +1.8]`).
- **What was not tested:** We evaluated pre-quantized public checkpoints rather than re-calibrating custom recipes with `llm-compressor` on long-CoT calibration sets. Testing whether long-reasoning calibration data eliminates the 32K token-budget inflation on FP8/NVFP4/AWQ is an open follow-up.
