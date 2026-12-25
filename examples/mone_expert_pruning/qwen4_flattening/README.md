# MoNe expert pruning of Qwen4-35B-A3B with flattened calibration

These scripts produce the `RedHatAI/Qwen4-35B-A3B{,-NVFP4,-FP8}-MoNe-{20,25}-1225`
checkpoints. They follow the [Qwen3.6 example](../qwen3_6_flattening): MoNe calibration with
`data_collator="flattening"`, where whole samples are packed into token-budget batches without
padding or truncation. Qwen4-specific changes are described below.

Requires transformers>=5.26 (5.27.1 was used), `kernels>=0.19.1` and `tiktoken`, plus the
LLM Compressor branches for [#3678](https://github.com/vllm-project/llm-compressor/pull/3678)
and [#3730](https://github.com/vllm-project/llm-compressor/pull/3730). The quantized bases also
need the compressed-tensors branch `kylesayrs/compressed-forward-merge`.

## Quick check

```bash
python validate_packing.py                  # PASS: packed matches unpacked calibration
python validate_packing.py --no-conv-patch  # fails: transformers refuses packed seq_idx
```

This runs MoNe twice in fp32 on a tiny random Qwen4-MoE, once with one sample per batch and once
packed. The tiny model has Gated DeltaNet and indexed attention layers, hyper-connections, PLE
n-gram embeddings and a short convolution. The script compares per-expert routing counts and
saliencies, which must agree exactly.

## Full reproduction

```bash
WORK_DIR=/path/to/storage PYTHON=python ./run_all.sh
```

| script | purpose |
|---|---|
| `prepare_data.py` | RazorCal (all 2.22M tokens) + ~2.5M tokens of Qwen4 SWE-smith traces, last turn of each task |
| `convert_fp8.py` | converts `Qwen/Qwen4-35B-A3B-FP8` to compressed-tensors, describing its FP8 n-gram embedding |
| `make_nomtp_view.py` | a view without MTP for calibrating checkpoints with quantized MTP layers |
| `run_mone.py` | MoNe calibration with the flattening collator, 20 layers per subgraph |
| `repack_quantized_experts.py` | restores the original quantized experts (bit-exact) and every unmodified tensor |
| `write_cards.py` | model cards, with token budgets read from the calibration logs |
| `verify_upload.py` | checks uploaded repos against local files (sizes, SHA-256) |

`hf_ct_experts_patch.py` is shared with the Qwen3.6 example.

## What is different for Qwen4

- **Sample boundaries:** the PLE n-gram embeddings separate packed samples with `seq_idx`, which
  the flattening collator now returns along with `cu_seq_lens`. Both the Gated DeltaNet and the
  PLE (dilated) short convolutions go through transformers' `causal_conv1d_fn`, whose torch
  fallback can't separate packed samples. `qwen4_packed_conv_patch.py` replaces it with a
  segment-aware depthwise convolution.
- **Attention memory:** Qwen4 only supports sdpa and eager attention. Its indexed (sparse)
  attention builds dense `[tokens, tokens]` masks and indexer scores, about 9 bytes per token²
  (22 GiB at 49,152 tokens). Memory planning doesn't account for these.
- **Subgraphs:** calibration onloads 20 decoder layers per subgraph (`TARGETS_PER_SUBGRAPH`),
  so the 40 layers run in two subgraphs rather than one at a time. `run_mone.py` overrides
  the planned token budget with `TOKENS_PER_BATCH` (default 49,152), chosen from measured
  peak memory (55.6 GiB on an A100 80GB).
- **dtype:** the configs only set `dtype` on `text_config`, so models are loaded with an
  explicit `dtype=torch.bfloat16`; otherwise they load in fp32, doubling weight memory.
  Decompressed quantized experts are cast to bf16 too, since compressed-tensors dequantizes
  into the (float32) scale dtype.
- **N-gram embedding table:** the PLE embedding is a single ~160M x 128 table (41 GB in bf16),
  which doesn't fit on the GPU alongside its decoder layer. `qwen4_cpu_ngram.py` keeps it in CPU
  memory for lookups and registers it again before saving.
- **Tokenizer:** Qwen4's tokenizer uses remote code. The scripts use the `tokenizer-compat`
  serialization from `Qwen/Qwen4-35B-A3B` for every variant (override with `TOKENIZER_ID`), which decodes all trace rows to their exact text and re-tokenizes first-turn
  prompts exactly. The saved checkpoints get copies of the original tokenizer and processor files.
- **MTP:** calibration forward passes don't run the MTP layer, so it is ignored by the
  modifier and left unpruned.
- **Quantized bases:** MTP layers are quantized in both quantized bases, so calibration runs
  from a view without MTP (`make_nomtp_view.py`). The repack copies every tensor that MoNe
  doesn't modify from the original checkpoint. MoNe only modifies routed experts, router rows
  and `experts.novices`.
- **Data:** the trace dataset has one row per assistant turn, each repeating the conversation so
  far. Using only each task's last turn weights every conversation once.

## Run-script patches

These address issues in upstream libraries, not in LLM Compressor:

- `qwen4_packed_conv_patch.py`: segment-aware causal convolutions, described above.
- `../qwen3_6_flattening/hf_ct_experts_patch.py`: transformers (5.24 through 5.27.1)
  dequantizes compressed-tensors MoE experts incorrectly at load. NVFP4 drops
  `weight_global_scale`, and FP8 block skips block expansion.

`run_mone.py` also stops with an error if a Gated DeltaNet layer runs on real data without
`cu_seq_lens_q` or `seq_idx`, or if an n-gram embedding runs without `seq_idx`.
