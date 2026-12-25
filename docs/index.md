# What is LLM Compressor?

**LLM Compressor** is an easy-to-use library for optimizing large language models for deployment with vLLM. It provides a comprehensive toolkit for applying state-of-the-art compression algorithms to reduce model size, lower hardware requirements, and improve inference performance.

<p align="center">
   <img alt="LLM Compressor Flow" src="assets/llmcompressor-user-flows.png" width="100%" style="max-width: 100%;"/>
</p>

## Which challenges does LLM Compressor address?

Model optimization through quantization and pruning addresses the key challenges of deploying AI at scale:

| Challenge | How LLM Compressor helps |
|-----------|--------------------------|
| GPU and infrastructure costs | Reduces memory requirements by 50-75%, enabling deployment on fewer GPUs |
| Response latency | Reduces data movement overhead because quantized weights load faster |
| Request throughput | Utilizes lower-precision tensor cores for faster computation |
| Energy consumption | Smaller models consume less power during inference |

For more information, see [Why use LLM Compressor?](./steps/why-llmcompressor.md)

## New in this release

Review the [LLM Compressor release notes](https://github.com/vllm-project/llm-compressor/releases) for details about new features. Since the v0.15.0 release, new features to be aware of include:

- **Three new expert pruning algorithms**: HOPE is a second-order pruner that minimizes pairwise expert-interaction mass rather than first-order saliency, which matters most at 40-50% sparsity. AIMER is a calibration-free pruner that ranks experts from their weights alone and runs directly on the safetensors checkpoint. RAZOR scores experts by the damage their deletion would do to the layer's routed mixture output, accounting for the experts and router-promoted replacements that compensate. All three build on the new `ExpertPruningModifierBase` framework alongside REAP and MoNe.

- **Token-masked calibration**: GPTQ's Hessian, REAP's saliency statistics, and MoNe's fusion statistics now all honor `use_loss_mask=True`, restricting calibration to selected tokens such as assistant responses instead of the full sequence. Shared helpers keep the masking behavior consistent across algorithms.

- **iMatrix as the default weight observer**: When a calibration dataset is available, the iMatrix observer is now selected by default, with centralized defaults tuned from ablations (norm 2.8, magnitude normalization, 200-point grid, and `maxshrink=0.95`). Block-wise QAD keeps the RTN observer because it must reobserve, and the observer Triton kernels now also run on Intel XPU and support the FP8 grid search on SM80.

- **MTP quantization support**: Multi-token prediction layers can now be quantized and exported across more architectures, including Qwen3.5/Qwen3.8, Qwen4 MoE, and GLM-MoE-DSA, with the corresponding MTP weight remappings and examples.

- **Automatic sequential partitioning**: `sequential_targets_per_subgraph="auto"` groups consecutive sequential targets into subgraphs that fit in GPU memory, using per-modifier memory estimates for the Hessian, quantization scratch, and cached activations. It accounts for `gpu_memory_utilization`, offloaded calibration caches, DDP, and layerwise compression, and falls back to one target per subgraph when memory cannot be measured.

- **Experimental LUT-B quantization**: Lookup-table (codebook) quantization is now available under `llmcompressor.modifiers.experimental.lutb`. Codebook observers fit the lookup tables with dynamic programming for single-scale and coordinate descent for block32 scales, and both GPTQ and delayed GPTQ variants are supported. Delayed GPTQ postpones codebook fitting until after GPTQ shifts the weights, improving accuracy.

## Supported algorithms and techniques

| Algorithm | Description | Use Case |
|-----------|-------------|----------|
| **RTN** (Round-to-Nearest) | Fast baseline quantization | Quick compression with minimal setup |
| **GPTQ** | Weighted quantization with calibration | High-accuracy 4 and 8 bit weight quantization |
| **AWQ** | Activation-aware weight quantization | Preserves accuracy for important weights |
| **SmoothQuant** | Outlier handling for W8A8 | Improved activation quantization |
| **IterSmooth** | Calibration-based channel scaling and outlier suppression | Preprocessing for W8A8 weight and activation quantization |
| **SpinQuant** | Rotation-based transforms | Improved low-bit accuracy |
| **QuIP** | Incoherence processing | Advanced quantization preprocessing |
| **REAP** | Router-weighted expert activation pruning | Reduce the memory footprint of MoE models by removing low-saliency experts |
| **HOPE** | Higher-order expert pruning | MoE expert pruning which accounts for pairwise expert interactions, for aggressive pruning rates |
| **FP8 KV Cache** | KV cache quantization | Long context inference on Hopper-class and newer GPUs |
| **AutoRound** | Optimizes rounding and clipping ranges via sign-gradient descent | Broad compatibility |

Trying something that is not listed here, such as a new algorithm or an
unusual combination of techniques? The [Open Research Hub](./research/index.md)
collects community field reports on exactly that, and it accepts submissions by
pull request.

## Supported quantization schemes

LLM Compressor supports applying multiple formats in a given model.

| Format | Targets | Compute Capability | Use Case |
|--------|---------|-------------------|----------|
| **W4A16/W8A16** | Weights | 7.5 (Turing and up) | Optimize for latency on older hardware |
| **W8A8-INT8** | Weights and activations | 7.5 (Turing and up) | Balanced performance and compatibility |
| **W8A8-FP8** | Weights and activations | 8.9 (Ada Lovelace and up) | High throughput on modern GPUs |
| **MXFP8** | Weights and activations | 10.0 (Blackwell) | Microscale FP8 |
| **NVFP4** | Weights and activations | 10.0 (Blackwell) | Maximum compression on latest hardware |
| **MXFP4** | Weights and activations | 10.0 (Blackwell) | Maximum compression; MoE experts also run on 9.0 (Hopper) with 16-bit activations |
| **MXFP4xFP8** | Weights and activations | 9.0 (Hopper and up) | MXFP4 weights with dynamic FP8 activations, typically for MoE experts |
| **NVFP4A16/MXFP4A16/MXFP8A16** | Weights | 7.5 (Turing and up) | Weight-only microscale compression |
| **W4AFP8** | Weights and activations  | 9.0 (Hopper and up) | Low-bit weights with dynamic FP8 activations |
| **W4AINT8** | Weights and activations  | — (Arm CPU) | Low-bit weights with dynamic INT8 activations |

!!! warning
    Sparse compression (including 2of4 sparsity) is no longer supported by LLM Compressor due to lack of hardware support and user interest. Please see https://github.com/vllm-project/vllm/pull/36799 for more information.
