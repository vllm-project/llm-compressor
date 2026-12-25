# MoNe expert pruning of Qwen3.6-35B-A3B with flattened calibration

These scripts produced the six `RedHatAI/Qwen3.6-35B-A3B{,-NVFP4,-FP8}-MoNe-{20,25}-1222`
checkpoints. They calibrate MoNe expert pruning with `data_collator="flattening"`, which
concatenates calibration samples without padding or truncation. The sequential pipeline
packs them into the largest token budget that its memory planner says fits on the GPU.

Requires the LLM Compressor branches for
[#3678](https://github.com/vllm-project/llm-compressor/pull/3678) (memory planning and token
budgets) and [#3730](https://github.com/vllm-project/llm-compressor/pull/3730) (flattening
collator). The quantized bases also need the compressed-tensors branch
`kylesayrs/compressed-forward-merge` for compressed forward passes.

## Quick check

```bash
python validate_packing.py                  # PASS: packed matches unpacked calibration
python validate_packing.py --no-conv-patch  # FAIL: fallback conv leaks across samples
```

This runs MoNe on a tiny random Qwen3.5-MoE twice in fp32, once with one sample per batch
and once packed into token-budget batches. It then compares the per-expert routing counts
and saliencies.

## Full reproduction

```bash
WORK_DIR=/path/to/storage PYTHON=python ./run_all.sh
```

The script needs two 80GB GPUs, one sparsity per GPU. Each calibration takes ~21 minutes on an A100.

| script | purpose |
|---|---|
| `prepare_data.py` | ~2.5M tokens of RazorCal (all 2.23M available) + ~2.5M tokens of SWE-smith traces, whole samples only |
| `convert_fp8.py` | converts the transformers-native `fp8` base to compressed-tensors, plus a view without MTP for calibration |
| `run_mone.py` | MoNe calibration with the flattening collator and planned token budget |
| `repack_quantized_experts.py` | restores the original quantized expert tensors (bit-exact) and MTP weights |
| `verify_upload.py` | compares uploaded file sizes and SHA-256 against a local directory |
| `model_cards/` | model cards of the uploaded checkpoints |

## Run-script patches

These two patches fix upstream issues that are not part of LLM Compressor:

- `packed_conv_patch.py`: transformers' torch fallback for `causal_conv1d_fn`, used when
  the `causal_conv1d` package is not installed, ignores `cu_seq_lens`. It leaks
  `kernel_size - 1` tokens across packed samples. The patch routes packed calls through
  `fla`'s segment-aware causal conv instead.
- `hf_ct_experts_patch.py`: transformers 5.24's `CompressedTensorsDequantize` fuses per-expert
  checkpoint tensors into 3D experts at load and dequantizes them incorrectly. For NVFP4 it
  drops `weight_global_scale`, so the experts silently come out ~44000x too large. For FP8 block
  it crashes, because it multiplies by the block scales without expanding them. The patch uses
  compressed-tensors' own decompression instead.

`run_mone.py` also stops with an error if a Gated DeltaNet layer runs on real data
without `cu_seq_lens_q`. This would mean that sample boundaries were dropped somewhere
between the dataloader and the model.

## Notes

- Load the model with `attn_implementation="kernels-community/flash-attn2"` (requires the
  `kernels` package; `kernels==0.18.2` was used). With sdpa or eager attention, packed batches
  materialize a `[tokens, tokens]` attention mask, which memory planning doesn't account for.
- Use `shuffle_calibration_samples=False` so that samples are packed longest-first (best-fit
  decreasing), which gives the tightest packing.
- MoE linearization decompresses experts, so the MoNe output of a quantized base saves the
  retained experts in bf16. `repack_quantized_experts.py` matches each retained expert to the
  original expert whose decompressed weights are bit-identical, and restores its quantized tensors.
- Token budgets planned on one A100 80GB: bf16 437,927 tokens (11 batches), NVFP4 283,077
  (17 batches), FP8 401,388 (12 batches), for 4.73M calibration tokens in total.
