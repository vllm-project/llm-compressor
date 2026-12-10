# Benchmarks

## Moving-average MSE observer unsqueeze

[`bench_mse_unsqueeze.py`](bench_mse_unsqueeze.py) measures the wall time and
peak CUDA memory of the two grid-search modes of
`MovingAverageMSEObserver.update_statistics_from_observed`:

- **per-token** (default, `averaging_constant < 1`): the search runs on
  `observed.unsqueeze(0)` so it reduces over each group only, returning one
  candidate range per observation, which `ema_reduce` then folds into the
  running average.
- **whole-batch** (no unsqueeze, taken when `averaging_constant >= 1`): the
  search reduces over every observation, returning one candidate range per
  quantization group.

### Workload

Running the script without arguments uses this workload:

| Setting | Value |
| --- | --- |
| GPU | NVIDIA A100-SXM4-80GB |
| PyTorch | 2.14.0+cu130 |
| Observed dtype | bfloat16 |
| Quantization | 8-bit INT, asymmetric, `observer="mse"` (defaults: `maxshrink=0.2`, `grid=100`, `patience=5`, `norm=2.4`) |
| Grid | 20 linear candidates |
| Shapes | activations with `{512, 2048, 8192}` tokens x hidden 4096, group sizes `{128, 16}` and TENSOR strategy |
| Large shapes (`--large`) | `[1, N, 4096]` with N up to 2²⁰ (inputs up to 8 GiB); also covers the 2³¹-element Triton addressing boundary |
| Timed reps | 10 (median reported), 3 warmup |

### Results

Grid search alone (eager and Triton backends), default Gaussian data:

| Shape | Mode | Eager cand. | Eager ms | Triton ms | Eager Δmem | Triton Δmem |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| group128, 2048 tokens (16 MiB input) | with unsqueeze | 8/20 | 6.9 | 1.9 | 82 MiB | 2.0 MiB |
| group128, 2048 tokens | whole batch | 20/20 | 15.8 | 2.3 | 80 MiB | 1.3 MiB |
| group128, 8192 tokens (64 MiB input) | with unsqueeze | 8/20 | 15.8 | 6.0 | 328 MiB | 8.0 MiB |
| group128, 8192 tokens | whole batch | 20/20 | 39.5 | 7.2 | 320 MiB | 5.0 MiB |
| group16, 2048 tokens | with unsqueeze | 7/20 | 6.0 | 2.0 | 96 MiB | 16.0 MiB |
| group16, 2048 tokens | whole batch | 13/20 | 10.0 | 2.6 | 80 MiB | 1.3 MiB |

Through the public method (`update_statistics_from_observed`, CUDA dispatch
selects Triton), per-token mode including its `ema_reduce` overhead matches or
undercuts the whole-batch mode: 1.99 vs 2.25 ms (2048 tokens), 6.06 vs
7.18 ms (8192 tokens). The isolated `ema_reduce` pair costs a flat ~0.2 ms and
at most 8 MiB.

Findings:

- **Both modes do the same per-element work.** The dominant cost is the
  fake-quantize + powered-error pass over every observed element for every
  grid candidate, which is shape-invariant. The `unsqueeze(0)` is a view and
  costs nothing itself.
- **Triton: the unsqueeze is ~free and slightly faster** (packed per-qparam
  kernel with a larger program count vs the split kernel plus its
  partial-error buffer and reduce launch), within a few percent up to ~20%.
- **Eager: timing differences come entirely from the patience early-exit**,
  which is per qparam. With `--patience 0` (both modes scan all 20
  candidates) the two modes time identically (11.96 vs 11.96 ms at 2048
  tokens). With default patience the per-token search stopped after 7-8
  candidates while the whole-batch search scanned 10-20, on both Gaussian and
  1%-outlier data. This ordering is data-dependent, so treat it as typical,
  not guaranteed.
- **Memory is dominated by the backend, not the unsqueeze**: eager allocates
  full-tensor fp32 temporaries (~4-5x the input size) in both modes; the
  unsqueeze adds only per-token bookkeeping (a few MiB, scaling with
  tokens x groups — most visible at group16: 16 vs 1.3 MiB in Triton). The
  Triton path allocates MiB-scale extras either way.
- Passing `observed.unsqueeze(0)` as the *caller* of the method changes
  nothing about cost (the method unsqueezes internally regardless) but
  changes the statistics: the whole batch is folded as a single EMA token and
  a spurious token dimension remains in the retained statistics.

### Very large token counts (`--large`)

Batches of the form `[1, very_large_num_tokens, 4096]` (so
`num_observations == very_large_num_tokens` after flattening) add two
scale-dependent effects, measured with `--large --reps 5`:

| Shape | Mode | Eager cand. | Eager ms | Triton ms | Eager Δmem | Triton Δmem |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| group128, 524288 tokens (4 GiB input, 2³¹ elements) | with unsqueeze | 8/20 | 810 | 354 | 21.0 GiB (5.12x) | 512 MiB (0.13x) |
| group128, 524288 tokens | whole batch | 20/20 | 1995 | 426 | 20.0 GiB (5.00x) | 320 MiB (0.08x) |
| group16, 131072 tokens (1 GiB input) | with unsqueeze | 7/20 | 235 | 103 | 6.0 GiB (6.00x) | 1.0 GiB (1.00x) |
| group16, 131072 tokens | whole batch | 20/20 | 513 | 106 | 5.0 GiB (5.00x) | 80 MiB (0.08x) |
| group128, 1048576 tokens (8 GiB input, 2³² elements) | with unsqueeze | 8/20 | 1620 | **CRASH** | 41 GiB (5.12x) | — |
| group128, 1048576 tokens | whole batch | 20/20 | 4000 | **CRASH** | 40 GiB (5.00x) | — |

Findings:

- **Triton hard-cliffs at 2³¹ observed elements — in both modes.** The
  `_grid_search_observer_triton_packed_kernel` computes
  `qparam * group_size` and the split kernel computes
  `obs_idx * num_qparams * group_size` with int32 values, so once
  `observed.numel() > 2**31` the offsets wrap negative and the kernel hits an
  illegal memory access. The boundary was isolated with per-step probes
  (`CUDA_LAUNCH_BLOCKING=1`, one fresh process per step): exactly
  2³¹ elements (524,288 tokens x 4096) passes in both modes — the maximum
  offset is exactly `INT32_MAX` — while 1.5x2³¹ and 2³² (786,432 and
  1,048,576 tokens) crash in both. For `[1, very_large_num_tokens, hidden]`
  batches this is the dominant effect: past the cliff only the eager backend
  works. Sizes below the cliff keep the previous interpretation. The
  benchmark reports the crash and stops (the CUDA context is unusable
  after it). The int32 overflow has since been fixed by computing the
  element offsets in int64; the crash rows above document the pre-fix
  behavior.
- **The per-token bookkeeping becomes visible.** The unsqueeze mode's
  `(tokens x groups)`-shaped buffers (search min/max/zp/best-step bases, the
  returned per-token ranges, and the `ema_reduce` temporaries) scale linearly
  with tokens x groups: negligible at 2k tokens, 512 MiB (0.13x input) at
  group128/524k tokens, and **equal to the whole input (1.0x)** at
  group16/131k tokens — where the batch mode's Triton extra stays at
  0.08x input and the with-unsqueeze Triton time advantage shrinks from
  ~20% to ~3%. Eager shows the same effect as a 6.00x-input peak versus
  5.00x for the batch mode.
- **The eager early-exit advantage persisted** rather than converging to the
  full grid: even at 2²⁰ tokens (2³² elements), the per-token search evaluated
  8/20 candidates versus 20/20 for the whole-batch search, keeping
  `unsqueeze` mode ~2.5x faster in eager. This remained true for both
  Gaussian and 1%-outlier data, but is distribution-dependent.
- At these sizes eager's ~5x-input transient footprint is itself the binding
  constraint: the 1M-token whole-batch eager search briefly failed to
  allocate its 17.2 GiB fp32 error tensor (the allocator recovered by
  emptying the cache) and peaked at ~41 GiB on an 80 GiB A100 — with model
  weights resident that call would OOM.

## Subgraph tracing

[`bench_trace_subgraphs.py`](bench_trace_subgraphs.py) measures the end-to-end
runtime of `trace_subgraphs` on a synthetic sequential model, as requested in
[#2981](https://github.com/vllm-project/llm-compressor/issues/2981).

### Workload

Running the script without arguments uses this workload:

```bash
python benchmarks/bench_trace_subgraphs.py \
    --num-targets 100000 \
    --targets-per-subgraph 300 \
    --num-parameters 500000 \
    --num-parameter-accesses 200 \
    --repeat 3
```

| Setting | Value |
| --- | ---: |
| Matched sequential targets | 100,000 |
| Targets per subgraph | 300 |
| Generated subgraphs | 335 |
| Registered synthetic `Parameter` objects | 500,000 |
| Distinct `Parameter` objects accessed | 200 |
| Runs | 3 |

Each synthetic `Parameter` has one element. All 500,000 are discoverable through
`named_parameters()`, while 200 are accessed during tracing.

Each run builds a fresh model, then times only `trace_subgraphs`. Model
construction, the separate target-count validation, and pre-timing garbage
collection are excluded.

This workload triggers the existing subgraph-count warning because it groups
multiple targets per subgraph. The script independently checks for 335 subgraphs
and fails if the count differs.

### Results

Environment: Intel Core i7-13700KF, Ubuntu 26.04 under WSL2, Python 3.12.13,
PyTorch 2.13.0+cpu.

| Revision | Run 1 (s) | Run 2 (s) | Run 3 (s) | Median (s) |
| --- | ---: | ---: | ---: | ---: |
| Baseline (`28c9c76b`) | 27.085 | 26.902 | 26.455 | 26.902 |
| Optimized | 8.617 | 8.519 | 8.555 | 8.555 |

- Median speedup: **3.14x**
- Median runtime reduction: **68.2%**
