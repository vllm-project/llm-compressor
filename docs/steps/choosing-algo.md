# Choosing the right compression algorithm

After you've [chosen a compression scheme](choosing-scheme.md), you're ready to choose an algorithm to apply that scheme to your model.

LLM Compressor supports multiple quantization, pruning, and transform-based compression algorithms for different use cases.

!!! info
    Selecting the right compression algorithm depends on your chosen quantization scheme, accuracy requirements, and compatibility between the model, hardware, and algorithm.
    LLM Compressor provides a range of algorithms, from simple round-to-nearest quantization to advanced transform-based methods; each suited to different deployment scenarios.

## Weight and activation quantization

Weight and activation quantization is best for maximum throughput on modern hardware:

| Algorithm | Best for | Description | Accuracy Recovery vs. Time |
|-----------|----------|-------------| ---------------------------|
| SmoothQuant | Balanced compression | Balances weight and activation quantization for outlier handling | Good accuracy recovery with minimal calibration time; composable with other methods |
| AWQ | General purpose | AWQ (Activation-aware Weight Quantization) uses a small calibration set to identify the most important weights based on activation statistics. It preserves accuracy by rescaling the weights most coupled to these activations. | High accuracy recovery but can be expensive to run |
| GPTQ | Broad compatibility | Established weight quantization with calibration.  Utilizes second-order layer-wise optimizations to prioritize important weights/activations and enables updates to remaining weights |  High accuracy recovery but can be expensive to run |
| AutoRound | Broad compatibility  | Optimizes rounding and clipping ranges via sign-gradient descent | High accuracy recovery but can be expensive to run |
| RTN | Simple, data-free quantization |Simple quantization technique that rounds each value to the nearest representable level in the target precision. | Provides moderate accuracy recovery in most scenarios with good recovery for FP8/FP4. Computationally cheap and fast to implement, making it suitable for real-time or resource-constrained environments | 


!!! note
    AWQ and GPTQ are typically used for weight-only quantization but can also be applied to weight and activation quantization workflows.

## MoE expert pruning

| Algorithm | Best for | Description |
|-----------|----------|-------------|
| REAP | Reducing the memory footprint of MoE models | Uses calibration data to score experts by router-weighted activation saliency, then structurally removes the least-salient experts from each MoE layer |
| AIMER | Pruning MoE models without calibration data | Scores experts from their weights alone and prunes them directly from the checkpoint, without loading the model |
| HOPE | Expert pruning at aggressive sparsities | Second-order extension of REAP which also accounts for pairwise expert co-selection when choosing which experts to remove per MoE layer |
| RAZOR | Pruning MoE models while better preserving model behavior | Uses calibration data to score experts by the damage their deletion would do to the routed mixture output (accounting for survivor renormalization and router refill), then structurally removes the least replaceable experts from each MoE layer |

REAP (`REAPPruningModifier`) is intended for Mixture-of-Experts models. Its
`sparsity` value is the fraction of experts to remove per MoE layer; it does
not create a dense-model 2:4 or unstructured sparsity pattern. Because the
pruning decision depends on routed activations, use a representative
calibration dataset and validate the resulting model on the workloads that
matter to you. Excessive pruning can remove experts that are important for
your domain.

```python
from llmcompressor import oneshot
from llmcompressor.modifiers.pruning import REAPPruningModifier

oneshot(
    model=model,
    dataset="perfectblend",
    recipe=REAPPruningModifier(sparsity=0.25, report_path="reap.json"),
    num_calibration_samples=512,
    max_seq_length=2048,
    moe_calibrate_all_experts=False,
    output_dir="./compressed-model",
)
```

REAP can be combined with quantization in the same `oneshot` recipe. See the
[REAP examples](../../examples/reap_expert_pruning/README.md), including the
combined REAP + FP8/NVFP4 example.

AIMER (`AIMERExpertPruner`) needs no calibration data: it ranks experts by a
statistic of their weights and prunes them directly from the safetensors
checkpoint. See the [AIMER example](../../examples/aimer_expert_pruning/README.md).

HOPE (`HOPEPruningModifier`) prunes the same fraction of experts per layer,
but scores experts jointly rather than independently: during calibration it
accumulates each layer's pairwise expert interaction matrix and selects the
prune-set which minimizes the interaction mass it removes, solved as a small
quadratic program per layer. This preserves cooperative expert structure
that first-order methods like REAP ignore, with the largest gains at high
pruning rates (40-50%) and on complex agentic workloads. It requires the
`scipy` package, collects the same routed-activation statistics as REAP
(same calibration data and `moe_calibrate_all_experts=False` setting), and
composes with quantization the same way.

```python
from llmcompressor import oneshot
from llmcompressor.modifiers.pruning import HOPEPruningModifier

oneshot(
    model=model,
    dataset="perfectblend",
    recipe=HOPEPruningModifier(sparsity=0.5, report_path="hope.json"),
    num_calibration_samples=512,
    max_seq_length=2048,
    moe_calibrate_all_experts=False,
    output_dir="./compressed-model",
)
```

RAZOR (`RazorPruningModifier`) takes the same `sparsity` (and supports the
same report / checkpoint-space pruning workflow) but scores each expert by
the output change its deletion would cause, which depends on how the
surviving experts and the router-promoted replacement compensate for the
removed contribution. Its `criterion` argument selects the token-level
damage quantity: `"refill"` (the default, which credits the replacement
expert), `"rcs_loo"` (leave-one-out, without replacement), or `"rcs"` (the
plain routing-weighted consensus residual).

```python
from llmcompressor import oneshot
from llmcompressor.modifiers.pruning import RazorPruningModifier

oneshot(
    model=model,
    dataset="perfectblend",
    recipe=RazorPruningModifier(sparsity=0.25),
    num_calibration_samples=512,
    max_seq_length=2048,
    moe_calibrate_all_experts=False,
    output_dir="./compressed-model",
)
```

See the [RAZOR examples](../../examples/razor_expert_pruning/README.md) for
details, including how the router's native score function is read from the
model config.

## KV cache and attention quantization

KV cache quantization reduces memory usage for long context inference:

| Algorithm | Best for | Description |
|-----------|----------|-------------|
| FP8 KV Cache | Long context inference | Reduces KV cache memory footprint on Hopper-class and newer NVIDIA GPUs |

## Transform-based algorithms

The following algorithms provide additional optimization beyond standard quantization, enabling further performance gains or improved accuracy recovery at low bit-widths.

| Algorithm | Best for | Description |
|-----------|----------|-------------|
| SpinQuant | Low-bit quantization accuracy | Rotation-based transform that reduces quantization errors |
| QuIP | Research-grade quantization | Incoherence-based transforms for robust low-bit weight quantization |

## Compression algorithms

LLM Compressor provides multiple compression algorithms, each optimized for different goals.
Use the table below to select the algorithm that best matches your deployment requirements and hardware capabilities.

| Algorithm | Best for |
|----------|-----------|
| RTN | Fast and simple compression |
| GPTQ or AWQ | Better accuracy at 4-bit (Int4 or FP4)|
| SmoothQuant | Smooths outliers in activations by folding them into weights and vice versa, ensuring better accuracy for weight+activation quantization |
| REAP | Lower VRAM requirements for MoE models by pruning low-saliency experts |
| AIMER | Lower VRAM requirements for MoE models by pruning experts without calibration data |
| HOPE | Lower VRAM requirements for MoE models at aggressive pruning rates by accounting for expert interactions |
| SpinQuant or QuIP + GPTQ | Best low-bit accuracy |
| FP8 KV Cache | Target KV Cache or attention activations |

!!! warning
    Sparse compression (including 2of4 sparsity) is no longer supported by LLM Compressor due lack of hardware support and user interest. Please see https://github.com/vllm-project/vllm/pull/36799 for more information.

### Mixed-precision quantization for accuracy recovery

For advanced use cases, LLM Compressor supports applying different quantization schemes to different model layers.
For example, you can combine FP4 for most layers with FP8 for sensitive layers to optimize the accuracy-effort tradeoff.

Not all model layers respond equally to quantization, some are more sensitive and require higher precision to maintain accuracy.
LLM Compressor supports non-uniform quantization, allowing you to apply different quantization schemes to different model layers within a single compression run.

You can also combine different quantization algorithms for different model layers, for example, applying AWQ to some layers and GPTQ to others within a single model.

With LLM Compressor, you can:

- Quantize most layers with FP4 for maximum compression
- Preserve sensitive layers (for example, attention blocks or first/last layers) at FP8
- Assign precision selectively by module type or layer group

This approach delivers better accuracy than uniform low-bit quantization while achieving smaller model sizes than uniform high-precision schemes.
See [the non-uniform quantization examples](https://github.com/vllm-project/llm-compressor/tree/main/examples/quantization_non_uniform) for further details.

## Next steps

- [Choosing your dataset](./choosing-dataset.md)
- [Compress your first model](compress.md)
- [Deploy with vLLM](deploy.md)
