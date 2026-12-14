# Ergo NVFP4 MoE GPTQ — handoff notes

Goal: quantize `Amazon-FMR/Ergo-bf16` (~1.1T-param MoE: 64 layers, 256 experts,
8 active, layer 0 dense, vocab 262144) to NVFP4 on the routed experts (GPTQ,
`nvfp4_expanded_imatrix`) + FP8_BLOCK (RTN) on shared experts and attention
qkv/o_proj, then save a compressed-tensors checkpoint.

Status as of 2026-12-14: **done.** The full model was quantized on 8x H200 in
5.1 h. Output: `/scratch/kylesayrs/hub/Ergo-bf16-NVFP4-MoE-GPTQ-FP8BLOCK-DDP8`
(598 GB, 33 shards). GPTQ succeeded on all 32256 routed expert linears (no
RTN fallbacks). Routed experts are saved per expert
(`layers.N.mlp.experts.{i}.*`); merging them into the checkpoint's fused layout
is left for later.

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

7. **Unguarded second Cholesky in GPTQ.** The upper Cholesky of the inverse
   Hessian raised instead of falling back to RTN (crashed launch 1 at layer 27).
8. **Indefinite Hessians.** Ergo's MoE inputs have outlier channels (Hessian
   diagonal spans 1e-8..3e8). fp32 accumulation (or full-length bf16 tensor
   core products) leaves rounding errors larger than the 1% dampening, so
   36-85% of experts fell back to RTN (launch 3). Hessians are now accumulated
   in fp64 from fp32 products over 1024-token chunks: zero fallbacks, and still
   faster than the original fp32 matmul. This replaces fix 5's full-length
   bf16 product.
9. **Data-free FP8_BLOCK pass onloaded the whole model to the GPU** and OOMed
   after GPTQ finished (launch 2). The example now uses `pipeline="sequential"`
   so both modifiers share one pass; `QuantizationModifier` now only observes
   the modules it targets when sharing a pipeline.

## Performance settings (example)

- `sequential_offload_device="cuda"`: keeps ~60 GB/rank of cached activations
  on the GPU. CPU offload made calibration host-transfer bound (~5x slower).
- `sequential_targets_per_subgraph=48` (340 subgraphs). With fp64 Hessians
  the full model peaked at 113 GB per GPU. Calibration time is flat in K once
  K >= ~18.
- `batch_size=32`, `shuffle_calibration_samples=False` (length-sorted batches,
  little padding). Calibration is compute bound: bs 16/32/64 took 38/41/43 s
  on the small model; bs 64 added ~12 GB peak memory.
- 2048 samples / 8 ranks = 256 samples = 8 batches per rank.

## Full-model run (8x H200, 2026-12-14, final config)

| phase | wall clock |
|---|---|
| load + 2.2 TB disk offload + linearize + tokenize | 09:01 → 10:28 (1.45 h) |
| sequential GPTQ + FP8_BLOCK (340 subgraphs, ~37 s each) | 10:28 → 13:55 (3.45 h) |
| save (compress + write 598 GB) | 13:55 → 14:07 (0.2 h) |
| total | 18347 s (5.1 h) |

Peak GPU memory 113 GB/GPU, peak RAM ~130 GB, peak /scratch use ~5 TB
(offload 2.2 TB + output 0.6 TB; the offload dir was deleted afterwards).
Logs: `/scratch/kylesayrs/hub/ergo-nvfp4-moe-gptq-full.log` (+ `-attemptN.log`
for the failed launches) and `ergo-nvfp4-moe-gptq-full.mem` (GPU/RAM sampler).

## Repacked checkpoint and upload (2026-12-14)

`compressed-tensors`' `MoEExpertPacker` already supports quantized (NVFP4)
checkpoints: it stacks every per-expert tensor (`weight_packed`,
`weight_scale`, `weight_global_scale`, `input_global_scale`) into
`[256, ...]` tensors and leaves the quantization config unchanged (regex
targets still match). No changes were needed. Repacked with:

```python
from compressed_tensors.entrypoints.convert import MoEExpertPacker, convert_checkpoint
SRC = "/scratch/kylesayrs/hub/Ergo-bf16-NVFP4-MoE-GPTQ-FP8BLOCK-DDP8"  # per-expert, kept
DST = "/scratch/kylesayrs/hub/Ergo-NVFP4"                               # stacked
convert_checkpoint(SRC, DST, MoEExpertPacker.from_pretrained(SRC), max_workers=16, device="cpu")
```

5 min on CPU. Verified bit-exact against the per-expert checkpoint (all
global scales of all layers, all tensors of layers 1/2/32/63, all 1277
non-expert tensors carried over). Experts are now
`layers.N.mlp.experts.{up,down}_proj.*` with shape `[256, ...]`. The rewritten
config drops the empty `sparsity_config` / `transform_config` keys.
Uploaded (private) to `RedHatAI/Ergo-NVFP4` with a model card; evaluation and
vLLM validation are pending.

## Open issues

- **Checkpoint layout for routed experts.** Stacked with `MoEExpertPacker`
  (see above), but still under transformers module names
  (`mlp.experts.*`, `mlp.shared_experts.*.weight_scale`) next to original
  checkpoint names (`feed_forward.*`, `attention.*`). Not validated in vLLM.
- `tests/llmcompressor/modifiers/quantization/test_sequential_targets_activation_qparams.py::test_kv_cache_scales_with_linear_sequential_targets`
  fails on this branch independently of these changes.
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
