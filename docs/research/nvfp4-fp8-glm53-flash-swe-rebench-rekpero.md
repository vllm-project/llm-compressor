---
title: "NVFP4 and FP8 coding-agent evaluation on GLM-5.3-Flash (1,665 SWE-rebench trials)"
tags:
  - NVFP4
  - FP8
  - GLM-5.3-Flash
  - coding-agents
  - SWE-rebench
---

<div class="entry-byline" markdown>
[![rekpero](https://github.com/rekpero.png?size=64){ .entry-avatar }](https://github.com/rekpero)
**[@rekpero](https://github.com/rekpero)** posted on **2026-11-27**
</div>

# NVFP4 and FP8 coding-agent evaluation on GLM-5.3-Flash (1,665 SWE-rebench trials)

## Summary

Across 1,665 paired coding-agent trials (`111` SWE-rebench tasks x `5` runs per arm) on one 8x NVIDIA B200 node with `vLLM 0.28.1rc1.dev580`, neither **FP8** (`63.24%`, `+0.36 pts`, 95% CI `[-3.78, +4.50]`) nor **NVFP4** (`65.59%`, `+2.70 pts`, 95% CI `[-1.62, +7.03]`) showed measurable accuracy loss versus **BF16** (`62.88%`). NVFP4 also used the least compute per resolved trial (`0.91` vs. `1.02` node-minutes per resolved trial, and `27.1` vs. `29.3–30.5` min median trial duration) while forcing KV cache to BF16 across all arms so only weight precision varied.

**Evidence:** full interactive tables, trial classifications, paired bootstrap scripts, and all 9 CSVs are in [Spheron Research Study 3](https://www.spheron.network/research/glm53-flash-bf16-vs-fp8-vs-nvfp4-swe-rebench/) and the [public research repo](https://github.com/spheronai/research/tree/main/2026-11-26-swe-rebench-glm-quantization) (CC BY 4.0 / MIT).

## Setup

- Models (upstream Hugging Face checkpoints evaluated as published, distinct from the `RedHatAI/GLM-5.3-Flash-*` exports referenced in `examples/`, with KV cache forced to BF16 across all three arms so weight quantization is isolated):
  - Arm A (BF16 baseline): `zai-org/GLM-5.3-Flash-BF16`
  - Arm B (FP8): `zai-org/GLM-5.3-Flash`
  - Arm C (NVFP4): `nvidia/GLM-5.3-Flash-NVFP4`
- Scheme: BF16 vs. FP8 vs. NVFP4 (weights only; NVIDIA's default FP8 KV cache on Arm C was overridden to BF16 for controlled comparison)
- Serving: `vLLM 0.28.1rc1.dev580` pinned by image digest across all arms (`transformers >= 5.16.1`, `--seed 0`)
- Agent harness: Harbor (`-k 5`) + `mini-swe-agent` with SWE-rebench prompt, step limit `250`, `600 s` per-command timeout, `5,000`-character observation cap, and `50 min` task wall limit; 48 trials in flight
- Evaluation: `111` SWE-rebench tasks (`555` trials per arm, `1,665` total) plus an `offline_108` subset (`540` trials per arm); paired per-task 95% bootstrap confidence intervals vs. Arm A (BF16)
- Hardware: 1x 8x NVIDIA B200 node
- Dates: measured 2026-11-26 to 2026-11-27

## Results

### Paired SWE-rebench resolved rates (5 runs per task)

| Scope | Arm | Precision | Resolved / Trials | Resolved Rate (SEM) | Pass@5 | Delta vs. BF16 (95% CI) | Verdict |
| --- | --- | --- | ---: | ---: | ---: | --- | --- |
| All 111 | A | BF16 baseline | 349 / 555 | 62.88% (1.25%) | 83.78% | — | — |
| All 111 | B | FP8 | 351 / 555 | 63.24% (1.04%) | 88.29% | +0.36 pts [-3.78, +4.50] | No measurable loss |
| All 111 | C | NVFP4 | 364 / 555 | 65.59% (1.49%) | 89.19% | +2.70 pts [-1.62, +7.03] | No measurable loss |
| Offline 108 | A | BF16 baseline | 341 / 540 | 63.15% (1.29%) | 84.26% | — | — |
| Offline 108 | B | FP8 | 341 / 540 | 63.15% (1.26%) | 87.96% | 0.00 pts [-4.26, +4.26] | No measurable loss |
| Offline 108 | C | NVFP4 | 354 / 540 | 65.56% (1.61%) | 88.89% | +2.41 pts [-1.67, +6.67] | No measurable loss |

### Node time and throughput at 48 concurrent trials

| Arm | Precision | Total Trial Hours | Node Hours (at 48 in flight) | Resolved Trials | Node-Min / Resolved | Median Trial Duration |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| A | BF16 | 283.5 h | 5.91 h | 349 | 1.02 min | 29.3 min |
| B | FP8 | 285.4 h | 5.95 h | 351 | 1.02 min | 30.5 min |
| C | NVFP4 | 264.9 h | 5.52 h | 364 | **0.91 min** | **27.1 min** |

## Observations

- **No measurable coding-agent regression on NVFP4 weights:** Both `+2.70 pts` (NVFP4) and `+0.36 pts` (FP8) confidence intervals cross zero, so this supports **no measurable loss** rather than a proven accuracy gain over BF16.
- **Faster wall time compounds in multi-turn agent loops:** Even at fixed 48-way agent concurrency, NVFP4 cut total 8x B200 node hours from `5.91 h` (BF16) and `5.95 h` (FP8) to `5.52 h` while resolving 15 more trials (`0.91` vs. `1.02` node-minutes per resolved task, `-10.8%`).
- **Caveats and what was not tested:** This run uses `mini-swe-agent` rather than the private SWE-rebench leaderboard scaffold, so absolute rates are comparable across arms here rather than against leaderboard entries. All arms forced BF16 KV cache; combining NVFP4 weights with FP8 KV cache on agentic trajectories was not separately ablated in this run.
