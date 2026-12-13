# Ergo NVFP4 MoE GPTQ — handoff notes for the next agent

Goal: quantize `Amazon-FMR/Ergo-bf16` (~1.1T-param MoE: 64 layers, 256 experts,
8 active, layer 0 dense, vocab 262144) to NVFP4 on the routed experts (GPTQ,
`nvfp4_expanded_imatrix`) + FP8_BLOCK (RTN) on shared experts and attention
qkv/o_proj, then save a compressed-tensors checkpoint.

Status as of 2026-12-13: **not yet achieved.** The example is written,
committed, and its individual phases run (linearize → trace → calibrate → kill),
but no full run has completed. Every launch so far has died to a different
cause (crash/OOM/tool-timeout/infra revocation). The current committed config
is **not viable** (would take ~2–6 weeks). Use this document to fix the
bottlenecks and then run with as much hardware as is available.

Branch: `kylesayrs/ergo-nvfp4-moe-gptq-example` (local only, not pushed).
Base branch for diff: `b96395daf` is the first Ergo example commit.

## User requirements (hard)

1. `device_map="disk"` (model is ~2.2 TB; never fully materialize on GPU/CPU).
2. DDP (torchrun, one process per GPU).
3. Maximal `batch_size` with `data_collator="padding"`.
4. `propagate_error=False`.
5. FP8_BLOCK quantization of shared experts and attention linear layers.
6. Offload and save directories must be subdirectories of `/data/kylesayrs/hub/`.
7. Reserve GPUs via `chg` (e.g. `chg run --gpus 6 -- torchrun ...`); use ~6
   GPUs or however many are available.
8. Commit fixes required to get the model working to this branch.

GPU ground rules: **GPU 0** is fynnsu's dev GPU (usable if needed but do not
block it with long jobs); **GPU 7** is kylesayrs's Zaya1.5 eval reservation —
do not touch. GPUs 1–6 are fair game (GPU 6 was free again on 2026-12-13).

## What the example does today

`examples/quantization_w4a4_fp4/ergo_nvfp4_moe_gptq_example.py`:

- Monkeypatches `modeling_ergo.ErgoMoE.forward` (rebinds with the experts
  call on its own statement) so the sequential pipeline's FX tracer can see
  the experts; must be named `forward` (autowrapper recompiles patched
  forwards from source). Numerically identical, load-time only.
- Loads with `load_context(AutoModelForCausalLM)` +
  `from_pretrained(..., device_map="disk", offload_folder=OFFLOAD_FOLDER)`;
  `init_dist()` is called before loading so non-source ranks build on meta
  tensors and share rank 0's offload folder.
- Recipe: `GPTQModifier(targets=["re:.*mlp\.experts\..*"], scheme="NVFP4",
  weight_observer="nvfp4_expanded_imatrix", ...)` +
  `QuantizationModifier(targets=[shared_experts up/down, self_attn qkv/o],
  scheme="FP8_BLOCK")`. Routed experts stay NVFP4/GPTQ; everything else is
  ignored or FP8_BLOCK'd; layer-0 dense MLP and router excluded.
- `oneshot(...)` with `dataset="perfectblend"`, `splits="train[:4096]"`,
  `max_seq_length=2048`, `num_calibration_samples=2048`, `batch_size=32`,
  `data_collator="padding"`, `propagate_error=False`,
  `moe_calibrate_all_experts=True`,
  `sequential_targets=["ErgoAttention","ErgoSharedExpert","ErgoMLP",
  "ExpertMLPWithoutGate","ExpertMLPWithGate"]`,
  `sequential_targets_per_subgraph=1`.
- Saves with `save_compressed=True` to
  `$ERGO_SAVE_DIR` (default `/data/kylesayrs/hub/Ergo-bf16-NVFP4-MoE-GPTQ-FP8BLOCK-DDP{world_size}`),
  rank 0 only.
- Env overrides: `ERGO_OFFLOAD_DIR`, `ERGO_SAVE_DIR`.
- Sample-generation step was removed (onloading ~2.2 TB to generate is infeasible).

Library changes on this branch (committed):

- `src/llmcompressor/modeling/moe/helpers.py`: `case "ergo"` — relu2 experts,
  `moe_latent_size=0` → `hidden_dim=hidden_size`.
- `src/llmcompressor/modeling/moe/linear_experts.py`: all-experts
  (`moe_calibrate_all_experts`) dispatch rewritten as an FX-traceable static
  expert×slot masked loop (bitwise identical outputs; `self.num_slots` from
  config; eager fallback for ragged shapes). Commits `98734a41b`, `8c6e165a1`.
- `b9ca620ca`: example rewritten for DDP/disk offload; `340f625c9`: initial
  DDP/disk/FP8_BLOCK/batch-32/propagate_error commit; `626a6b55b`:
  `sequential_targets_per_subgraph=1` with the full rationale in the commit
  message and in the example comment.

## Measured state of the committed config (do not trust, do not rerun as-is)

Five launches attempted; zero completed; save dir never created. Fifth launch
(2026-12-12 19:32 → 2026-12-13 01:09) died to an infrastructure revocation
(below), not to our code.

- **Expert linearization works**: 63 layers, ~52 s/layer (~59 min total).
- **FX trace/plan works**; `plan_subgraph_memory` logs
  "Memory budget per subgraph 69.03 GiB (gpu_memory_utilization=0.9), of
  which 50.00 GiB is reserved for activations and compression".
- **`sequential_targets_per_subgraph="auto"` packs ~42 targets per subgraph**
  regardless of real memory need (the activation estimate is flat per subgraph,
  ~50 GiB, independent of how many experts are packed) → OOM at calibration
  start with ~72 GB allocated per GPU (`activations.py: torch.square`). That is
  why the example pins `=1`.
- **With `=1`: 16257 subgraphs** (attention + shared experts + 8 experts ×
  2 proj × 63 MoE layers ≈ 16256 targets + 1). No OOM — but every rank ran
  **64/64 batches** (see below), so per-rank work is 16257 × 64 batches.
- **Calibration is far too slow.** Early batches ran ~3.7 s/it; by subgraph
  5 (of 16257) the pace had degraded to ~4–5 min per batch (final tqdm showed
  ~3300 s/it bursts around the time the coordination service started failing).
  Even at a healthy 3 s/batch: 16257 × 64 × 3 s ≈ **36 days** of GPU time.
  The wall-clock progression (5 subgraphs in ~1.5 h of calibration) is
  consistent with an intractable config regardless of the infra failure.
- **Reserved-but-unused Hessian worry**: whole-decoder-layer targets were
  tried earlier and OOM'd for this reason (~34 GB experts + 512 Hessians
  ≈ 85 GB fp32 per layer). Keep targets small; that's what
  `sequential_targets` splitting does.
- **Memory headroom during calibration is thin**: ranks sat at ~51–75 GB per
  GPU at calibration time (rank 3 hit 74.7 GB of 79.18 GB). Per-target
  subgraphs are safe; packing without measuring is not.
- The ~30 GB resident per GPU before calibration starts, and the climb to
  ~50–75 GB during calibration, were never fully explained. Treat calibration
  memory as roughly proportional to `batch_size × padded_seq` and to how many
  experts are live per subgraph.

## Root-cause suspects to fix (in priority order)

### 1. DDP is not sharding the calibration set (biggest lever)

Each rank loads all 2048 samples (`Preparing cache: 64/64` on every rank) and
the log never contains `Detected distributed setting with identical datasets
across ranks` — so the partition branch in `_make_sampler`
(`src/llmcompressor/datasets/utils.py:_make_sampler`, ~line 257) never fired,
meaning `_is_dist_and_same_ds(dataset)` returned False (or wasn't reached with
an identical dataset).

Investigate:

- `_is_dist_and_same_ds` (`datasets/utils.py:~228`): log the per-rank
  `_fingerprint` (or fall-back `hash(str(dataset[0]))`) and `is_distributed()`
  at the time `_make_sampler` is called. If fingerprints differ per rank
  (e.g. because the perfect-blend prebaked dataset is re-materialized with a
  per-process cache key, or because the `split="train[:4096]"` slice produces
  a fingerprint that includes the slice, computed identically — so more likely
  the prebaked path stores a tokenizer map step whose cache key differs per
  rank), the partition is skipped and every rank calibrates on all samples.
- Note `get_rank_partition` (same file, ~line 405) is a separate API that
  asserts `"[" not in split`; it is not what `oneshot` uses. Don't chase it
  unless `_make_sampler` can't be fixed.
- Desired outcome: each rank `.select()`s a disjoint `num_calibration_samples`
  subset → ~410 samples/rank → **~11–13 batches/rank** instead of 64. Verify
  by counting `Preparing cache` totals per rank (should read ~13/13) and by
  the `Detected distributed setting ... partitioning` log line appearing.
- Also check whether the fix should live in the example (e.g. pass a
  pre-sharded `Dataset` via `dataset=`, or use `num_calibration_samples` per
  rank correctly) rather than in `llmcompressor` — prefer the library fix if
  `_is_dist_and_same_ds` is genuinely broken, but keep the example simple.
- If fingerprints legitimately differ per rank, the honest fix may be to make
  the partition unconditional-on-DDP with a deterministic rank-based slice
  (mod world_size) when fingerprints are unavailable.

Expected effect: ~5× less calibration compute per rank (64 → ~11 batches).

### 2. Pack multiple targets per subgraph (second lever)

With DDP sharding alone this is still ~10+ days; combine with packing.

- Do **not** use `"auto"` (packs ~42 targets; flat activation estimate).
- Try `sequential_targets_per_subgraph=4` and `=8` and measure peak memory on
  a **short probe run** before committing:
  `num_calibration_samples=64`, `max_seq_length=2048` (or 512), 6 ranks, watch
  `nvidia-smi`. Rule of thumb from measurements: per-target steady-state was
  ~51–75 GB, so even modest packing risks OOM until the activation source is
  understood. If packing 8 OOMs, try 2–4.
- Also consider trimming `batch_size` to 16 if headroom is needed for packing
  (requirement 3 says maximal batch_size — keep it as high as memory allows;
  negotiate with the user if a lower value is required for viability).
- Optional bigger lever: reduce `max_seq_length` (2048 → 512/1024) and/or
  `num_calibration_samples` (2048 → 256/512). Ask the user before shrinking;
  these change calibration quality.
- Combined estimate: ~2000 subgraphs × ~11 batches × ~3 s ≈ **~19 h** at 6×
  H100-class GPUs, assuming per-batch rate stays ~3 s (it degraded over time
  in launch 5 — if that recurs, suspect host/offload-cache degradation or the
  coordination failures, and check `dmesg`/`iostat`/NFS or locality of the
  offload folder).

### 3. Infrastructure fragility

- Launch 5 was SIGTERMed at ~01:09 on 2026-12-13 after repeated
  `Failed to send heartbeat ... dial tcp: lookup localhost: i/o timeout` /
  `Redis health check failed` from the `chg` coordination service, and the
  reservation was revoked. Not a code bug.
- **Killing an opencode background shell does NOT kill the `chg` process
  group** — the reservation lingers. Kill the `chg`/orchestrator process
  itself (`pgrep -af "chg run"`), then confirm with `chg status`.
- **Tool timeouts SIGTERM background commands.** Do not run the launch under a
  short timeout; launch in background with a very large timeout (the harness
  moves it to background) and monitor via logs.
- `chg` queue is FCFS; reservations can be revoked under network/infra
  failure. For a multi-day run, expect at least one revocation; make runs
  restartable (below) rather than assuming one clean 40 h window.
- Disk: model cache (2.1 TB) + offload (~2.2 TB, uuid-named, **not reusable
  across launches — always `rm -rf` the offload dir before relaunching**) +
  save (~0.7 TB) ≈ 5 TB peak. Only ~3.9 TB free with a stale offload deleted;
  1.7 TB free with one present (93% used). **Check `df -h /mnt/data` before
  launching and flag anything >90%.** If disk is too tight, ask the user
  whether to delete the stale offload (it can always be regenerated).

## Suggested plan for the future agent

1. `df -h /mnt/data`; `rm -rf /data/kylesayrs/hub/ergo-nvfp4-moe-gptq-offload`
   (stale, unusable). Confirm ≥3.9 TB free.
2. Implement fix (1) — DDP sharding — in `llmcompressor` with tests if the
   bug is in `_make_sampler`/`_is_dist_and_same_ds`; otherwise pre-shard in
   the example. Add/extend a unit test that runs `_make_sampler` under a
   fake `torch.distributed` group (gloo, 2 ranks) and asserts disjoint
   indices + the partition log line.
3. Update the example docstring (it currently claims "Each rank calibrates on
   a disjoint shard", which is aspirational, not observed) and this notes
   file once sharding is verified.
4. Probe with tiny settings on the real model:
   `num_calibration_samples=32`, `max_seq_length=512`, 6 GPUs. Confirm: no OOM,
   `Detected distributed setting ... partitioning` logged, `Preparing cache`
   ~6/6 per rank, and measure s/batch.
5. Ramp `sequential_targets_per_subgraph` (2 → 4 → 8) while watching
   `nvidia-smi` (and a 30 s memwatch sampler like
   `while true; do date -u +%H:%M:%S; nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader; sleep 30; done > /data/kylesayrs/hub/ergo-gpu-memwatch.log`).
   Stop at the largest packing that keeps every GPU ≥10 GB below capacity.
6. Negotiate calibration budget with the user (2048×2048 default vs smaller)
   based on measured s/batch and the ~19 h estimate.
7. Launch for real with 6 GPUs:
   `chg run --gpus 6 -- torchrun --standalone --nproc_per_node=6 examples/quantization_w4a4_fp4/ergo_nvfp4_moe_gptq_example.py`
   (adjust to available GPUs). Log to `/data/kylesayrs/hub/ergo-nvfp4-moe-gptq-ddp6.log`.
8. On completion, verify `SAVE_DIR` exists and contains the compressed
   weights (`model*.safetensors` + per-file or single `config.json` with
   `quantization_config` listing NVFP4/FP8_BLOCK), and that it loads with
   `load_context`/`device_map="disk"` for a short sanity forward.
9. Commit all library/example changes needed (user requirement 8). Update
   this notes file; do not push unless asked.

## Environment

- Repo: `/home/kylesayrs/llm-compressor`, branch above. Use
  `env/bin/python` (`/home/kylesayrs/llm-compressor/env/bin/python`) — the
  venv has editable `llmcompressor` plus PyPI pre-release
  `compressed-tensors==0.20.2a20261130` (llm-compressor requires
  `compressed-tensors>=0.20.2a2`). **Do not modify the user's
  `compressed-tensors` checkout at `/home/kylesayrs/compressed-tensors`.**
- Model cache: `/data/kylesayrs/hub/models--Amazon-FMR--Ergo-bf16` (2.1 TB,
  65 safetensors). Env: `HF_HUB_CACHE=/data/kylesayrs/hub/`,
  `HF_HOME=/data/kylesayrs/`.
- `ErgoForCausalLM` exists in transformers 5.26 (installed). Ergo MoE
  linearization happens only via this branch's generic `LinearExperts2D`
  path — there is no Ergo-registered class; the `load_context` fallback path
  in `modeling/moe/linearize.py` is what linearizes/repacks.
- Ergo config quirks: no `hidden_act` (relu² hardcoded), `moe_latent_size=0`,
  sigmoid routing (softmax default in linearization is fine),
  `num_experts_per_tok=8`.
- Launch logs: `/data/kylesayrs/hub/ergo-nvfp4-moe-gptq-ddp5.log` (launch 5),
  `...-ddp6.log`, `...-ddp5.log` earlier attempts; memwatch at
  `/data/kylesayrs/hub/ergo-gpu-memwatch.log`.

## Known test-suite state (pre-existing; not regressions)

- `tests/llmcompressor/modeling/test_moe_context.py` +
  `test_linearize.py::test_load_quantizable_moe[Qwen3-1.6B-A0.9B-exp_keys1]`
  fail order-dependently; reproduces on the pristine branch.
- `tests/llmcompressor/modeling/test_ergo_linearize.py` (untracked, user WIP)
  fails on this branch — it pins `post_expert_norm` support that is not
  implemented here. Deliberately not committed; don't fix it casually.
- `fix_mapping_prompt.md` (untracked) is an unrelated GLM mapping task on a
  different branch — do not touch or commit.

## Definition of done

`save_pretrained(..., save_compressed=True)` completes; save dir under
`/data/kylesayrs/hub/` contains a loadable compressed-tensors checkpoint with
NVFP4 (routed experts, GPTQ) and FP8_BLOCK (shared experts + attention);
changes committed on `kylesayrs/ergo-nvfp4-moe-gptq-example`; this file
updated with final measured numbers (samples, packing, wall-clock, disk use,
peak GPU memory per rank).
