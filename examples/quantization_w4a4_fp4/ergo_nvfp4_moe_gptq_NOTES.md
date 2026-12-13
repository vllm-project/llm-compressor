# Ergo NVFP4 MoE GPTQ — handoff notes

Goal: quantize `Amazon-FMR/Ergo-bf16` (~1.1T-param MoE: 64 layers, 256 experts,
8 active, layer 0 dense, vocab 262144) to NVFP4 on the routed experts (GPTQ,
`nvfp4_expanded_imatrix`) + FP8_BLOCK (RTN) on shared experts and attention
qkv/o_proj, then save a compressed-tensors checkpoint.

Status as of 2026-12-13: the example runs end to end (load → calibrate → save)
on `inference-optimization/Ergo-9B-A7B-small` with 8x H200 DDP in ~3.3 min.
The full model has **not** been run yet; the estimate below is extrapolated
from the small model, which has the same hidden/intermediate sizes (only the
number of layers and experts differ), so per-expert cost and memory carry over.

Branch: `kylesayrs/ergo-nvfp4-moe-gptq-example` (local only, not pushed).

## Environment (changed since earlier notes)

- 8x H200 (141 GB), 1.7 TB RAM. Reserve with `chg reserve --gpus 8 -d <dur>`
  and export `CUDA_VISIBLE_DEVICES=0,...,7`, or `chg run --gpus 8 -- ...`.
- `/data` is root-owned and empty; `/data/kylesayrs/hub` cannot be created.
  The example now defaults to `/scratch/kylesayrs/hub` (55 TB free) for the
  offload and save dirs (`ERGO_HUB_DIR`, `ERGO_OFFLOAD_DIR`, `ERGO_SAVE_DIR`).
- The full bf16 checkpoint is in `~/.cache/huggingface/hub` (2.1 TB, on /home,
  which is 96% full — never write outputs there).
- `ERGO_MODEL_ID=inference-optimization/Ergo-9B-A7B-small` smoke tests the
  example (4 layers, 16 experts, same widths).

## Bugs fixed

1. **Per-expert output norm dropped by linearization** (correctness).
   `ErgoExperts` applies `post_expert_norm` (a per-expert RMSNorm,
   `moe_expert_output_rms_norm=true`) to each expert's output before routing
   weights. `LinearExperts2D` ignored it, so calibration ran a different
   model and the norm weights (`feed_forward.expert_output_norm.scale`) were
   missing from the saved checkpoint. `LinearExperts2D` now keeps the module
   (`has_post_expert_norm`) in both dispatch paths and restores it on repack.
   Test: `tests/llmcompressor/modeling/test_post_expert_norm.py`.
2. **Sequential partitioning cached every expert's output** (the main
   slowdown). `topological_partition` visited ready nodes breadth first, so
   all experts of a layer (which share one input) were placed before any of
   their users and every expert output (1 GB per batch) crossed a subgraph
   boundary: ~2 TB of cached activations per layer per rank on the full
   model. Ready nodes are now visited in traced order; MoE boundaries now
   carry ~7.5 GB per batch regardless of the number of experts.
3. **DDP did not shard the calibration set.** `_is_dist_and_same_ds` compared
   `Dataset._fingerprint`, which is random per process when a transform is not
   hashable (perfectblend's), with a fallback on Python's salted `hash`. It now
   compares a sha256 of the length and first/last samples. Shards are also
   length-balanced (sorted by length, dealt round-robin): contiguous shards
   made some ranks ~4x slower, and every rank waits on the slowest after each
   subgraph. Test: `tests/llmcompressor/datasets/test_ddp_partition.py`.
4. **Save hung under DDP.** `save_pretrained` was only called on rank 0, but
   compression is distributed and synchronizes all ranks. All ranks call it now.
5. **GPTQ Hessian accumulation in FP32 matmuls** dominated calibration compute.
   For 16-bit CUDA inputs it now uses `torch.mm(..., out_dtype=float32)`
   (bf16 tensor cores, FP32 accumulation): 13x faster per update, relative
   error vs float64 5e-5 (FP32 path: 1e-5).
6. The calibration-mode experts dispatch now does one weighted add per expert
   (instead of one per expert x slot) and accumulates in FP32.

## Performance settings (example)

- `sequential_offload_device="cuda"`: keeps ~60 GB/rank of cached activations
  on the GPU. CPU offload made calibration host-transfer bound (~5x slower).
- `sequential_targets_per_subgraph=64` (~4 subgraphs per MoE layer). Measured
  on the small model: peak ~80 GB (K=18), ~94 GB (K=54); ~0.36 GB per extra
  target, so K=64 should peak around ~100 GB on the full model. If it OOMs,
  use 32. Calibration time is flat in K once K >= ~18.
- `batch_size=32`, `shuffle_calibration_samples=False` (length-sorted batches,
  little padding). Calibration is compute bound: bs 16/32/64 took 38/41/43 s
  on the small model; bs 64 added ~12 GB peak memory.
- 2048 samples / 8 ranks = 256 samples = 8 batches per rank.

## Small-model measurements (8x H200, final config)

| phase | time |
|---|---|
| load + linearize + disk offload + tokenize | ~95 s |
| sequential GPTQ (3 MoE layers, 48 experts) | 41 s |
| FP8_BLOCK data-free pass | 29 s |
| save | 16 s |

Sequential breakdown per rank: calibration ~17 s, weight write-back to disk
offload 14 s, onload 5.5 s, observers/sync/GPTQ ~4.5 s.

## Full model estimate (8x H200): ~5.5 h (range 5–7 h)

Scaling the small model by experts (336x) / bytes:

- load: copy 2.2 TB into the disk offload + linearize 63 layers: ~1–1.5 h
- sequential GPTQ: calibration ~1.6 h, offload write-back ~1 h, onload
  ~0.4 h, observers/sync/GPTQ ~0.4 h: ~3.5 h
- FP8_BLOCK data-free pass: ~10 min
- save (compress 2.2 TB, write ~0.65 TB): ~0.5 h

Previously (1 target per subgraph, unsharded data, CPU offload, expert outputs
cached) this was estimated at weeks.

## Open issues

- **Checkpoint layout for routed experts.** Linearized experts are saved as
  `layers.N.mlp.experts.{i}.{up,down}_proj.weight_packed` etc. Plain
  transformers cannot load them into the fused `ErgoExperts` (missing
  `mlp.experts.{up,down}_proj`), and it is unverified what layout vLLM's Ergo
  loader expects (the RedHatAI FP8-BLOCK reference uses
  `layers.N.feed_forward.{i}.up_proj.weight`). Either rename keys after save
  or `repack_moe` before saving. Attention, shared experts and
  `expert_output_norm.scale` load correctly with transformers.
- Writing back bf16 weights to the disk offload is ~30% of the sequential
  time. `layerwise_compression=True` cut it by ~1/3 on the small model but
  requires the FP8_BLOCK `QuantizationModifier` to run before GPTQ; otherwise
  GPTQ compresses the FP8 targets before they are observed and the data-free
  pass crashes on fp8 weights. Not enabled.
- The `nvfp4_expanded_imatrix` weight observer runs on every rank for every
  module of a subgraph (~11 min total on the full model, redundant per rank).

## Running

```bash
chg reserve --gpus 8 -d 9h
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export PYTORCH_ALLOC_CONF=expandable_segments:True
rm -rf /scratch/kylesayrs/hub/ergo-nvfp4-moe-gptq-offload  # not reusable
torchrun --standalone --nproc_per_node=8 \
    examples/quantization_w4a4_fp4/ergo_nvfp4_moe_gptq_example.py \
    > /scratch/kylesayrs/hub/ergo-nvfp4-moe-gptq.log 2>&1
```

Launch in the background with a large timeout; killing a background shell
does not release a `chg run` reservation (`chg release` / `chg status`).
