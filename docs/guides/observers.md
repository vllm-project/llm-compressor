# Observers Overview

An `Observer` in `llm-compressor` is a utility class responsible for analyzing weight and activation tensors during calibration. Observers work in two phases:

1. **Observe**: accumulate statistics from tensors via `forward()` / `update_statistics_from_observed()`. Most built-in observers accumulate `min_vals`/`max_vals`, but observers can track any statistics they need (e.g., `imatrix_mse` tracks `_imatrix_sum`/`_imatrix_count`).
2. **Compute**: derive quantization parameters (`scale`, `zero_point`, and optionally `global_scale`) from accumulated statistics via `get_qparams()`.

The default `get_qparams` passes `min_vals`/`max_vals` to `compressed-tensors` — specifically `calculate_qparams` for standard quantization and `generate_gparam` for FP4 global scales — to produce the final quantization parameters. Observers with custom statistics can override this method.

This two-phase design enables correct handling of fused layers (e.g., Q/K/V projections) that must share a `global_scale`: all observers accumulate statistics first, then `global_scale` is computed from the combined statistics of all fused observers.

Observers are designed to be flexible and support a variety of quantization strategies, including per-tensor, per-group, per-channel, and per-token quantization.

## Base Class

### [Observer](https://github.com/vllm-project/llm-compressor/blob/main/src/llmcompressor/observers/base.py)
Base class for all observers. Subclasses must implement `update_statistics_from_observed` to define how statistics are accumulated. Subclasses that use statistics other than `min_vals`/`max_vals` must also override `get_qparams` and `has_statistics`.

The base class handles:
- Reshaping and slicing tensors according to the quantization strategy (group, channel, token, etc.) via `flatten_for_calibration`
- Computing `scale` and `zero_point` from accumulated statistics via `get_qparams` (default implementation uses `min_vals`/`max_vals` with `calculate_qparams` in `compressed-tensors`)
- Computing `global_scale` for FP4 schemes (e.g., NVFP4, MXFP4) from the combined statistics of all fused observers via `generate_gparam` in `compressed-tensors`
- Fusing observers across layer groups (Q/K/V, gate/up) via `Observer.fuse()` for shared `global_scale`
- DDP synchronization of accumulated statistics via `sync_activation_stats()` using the declarative `_act_sync_dict`

This class is not used directly but provides the scaffolding for all custom observers.

### Key Methods

| Method | Description |
|--------|-------------|
| `forward(observed)` | Accumulates statistics from the observed tensor. Returns `self` (for chaining). Does **not** compute qparams. |
| `update_statistics_from_observed(observed)` | Abstract. Subclasses implement this to accumulate statistics from a pre-shaped tensor. |
| `get_qparams()` | Converts accumulated statistics into a `QParamsDict` with keys `scale`, `zero_point`, and `global_scale`. For TENSOR_GROUP, auto-observes any fused observers without statistics before computing shared `global_scale`. Default implementation uses `min_vals`/`max_vals`. Override for custom statistics. |
| `Observer.fuse(observers_and_modules)` | Static method. Takes an iterable of `(observer, module)` tuples. Links observers with weak module references so they share `global_scale` computed from combined statistics. |
| `sync_activation_stats()` | All-reduces accumulated statistics across DDP ranks using `_act_sync_dict`. |
| `has_statistics` | Property. Returns `True` if the observer has been called at least once. Default checks for `min_vals`; override for custom statistics. |

### QParamsDict

Observers return a `QParamsDict` (a `TypedDict`) from `get_qparams()`:

```python
class QParamsDict(TypedDict, total=False):
    scale: torch.Tensor
    zero_point: torch.Tensor
    global_scale: Optional[torch.Tensor]  # only set for TENSOR_GROUP
```

## Implemented Observers

### MinMax Observers

All MinMax observers compute min/max values by tracking the minimum and maximum of the observed tensor. They differ in how they handle state across multiple observations.

#### [memoryless_minmax](https://github.com/vllm-project/llm-compressor/blob/main/src/llmcompressor/observers/min_max.py)
Computes min/max from each observed tensor independently, with no memory of past observations. Each observation is handled in isolation.

This is the default for FP8 weights and most weights without calibration data.
NVFP4 and MXFP4 weights without calibration data default to `memoryless_mse`.

Best used when:
- Only a single observation e.g. for weight quantization
- You want the most recent observation to fully determine the range

#### [static_minmax](https://github.com/vllm-project/llm-compressor/blob/main/src/llmcompressor/observers/min_max.py) *(default)*
Tracks the running global min/max across all observations. The final range is the union of all observed ranges — the smallest min and largest max seen across all batches.

Best used for:
- Scenarios where the range must encompass all possible observed values
- Most standard activation quantization scenarios with static/local quantization (FP8, NVFP4)

#### [minmax](https://github.com/vllm-project/llm-compressor/blob/main/src/llmcompressor/observers/min_max.py)
Computes min/max using an exponential moving average across observations, controlled by `averaging_constant`. This smooths out batch-to-batch variance while still adapting to new observations.

Best used for:
- Scenarios with static/local activation quantization where there are infrequent outliers we'd like to average out but MSE observers are too slow.
- Scenarios where the activations change over time and we want to gradually update the statistics over time.

### MSE Observers

MSE observers use a grid search over candidate scaled min/max factors to
minimize a powered QDQ-error objective, optionally with magnitude normalization.
With `norm=2` and magnitude normalization disabled, the objective is squared
error. MSE observers are more expensive than MinMax observers but can yield
better accuracy, particularly for integer and low-bit floating point
quantization.

#### [memoryless_mse](https://github.com/vllm-project/llm-compressor/blob/main/src/llmcompressor/observers/mse.py)
Performs an MSE grid search on each observed tensor independently, with no memory of past observations.

Best used when:
- A single calibration batch is used
- Minimizing quantization error is more important than calibration speed

#### [mse](https://github.com/vllm-project/llm-compressor/blob/main/src/llmcompressor/observers/mse.py)
Performs an MSE grid search and maintains a moving average of the resulting min/max values across observations, controlled by `averaging_constant`.

Best used when:
- Calibration accuracy is critical across multiple batches
- Quantization error needs to be tightly controlled (e.g., 4-bit weight quantization)
- You are doing NVFP4 or integer quantization

#### NVFP4 range-search defaults

There is no separate NVFP4 observer implementation. The legacy names
`nvfp4_expanded_mse` and `nvfp4_expanded_imatrix` remain supported as aliases for
`memoryless_mse` and `imatrix_mse`, respectively. Use the standard names in new
recipes; quantization modifiers and `model_free_ptq` apply the NVFP4 search
defaults to either name. With calibration data,
weights default to `imatrix_mse`; without calibration data, NVFP4 defaults to
`memoryless_mse` with the same range and objective settings.

The NVFP4 search uses `grid=200`, `grid_type="linear"`, `expand=1.8`,
`maxshrink=1 - 0.8 / 1.8`, and `patience=0`. This searches candidate ranges from
1.8x down to approximately 0.81x of the observed range. The default objective
uses `norm=3` with magnitude normalization; GPTQ uses `norm=2` without magnitude
normalization.

##### FourOverSix comparison

FourOverSix, introduced in the [Four Over Six paper](https://arxiv.org/pdf/2512.02010),
is an NVFP4 quantization approach that attempts to mitigate for the fact that FP4 has a relatively large gap between representable values near 4 and 6. In some cases quantizing the max to 4 (a 1.5x decrease in range) rather than 6 (1x decrease) can be beneficial. The historical experiment searched a range that included both values. That range search is now configured on the standard MSE observers instead of a dedicated observer.

The following results are from [PR #2950](https://github.com/vllm-project/llm-compressor/pull/2950) and describe the historical expanded-range MSE configuration.
The table preserves the PR's reported `+delta` values i.e. increase in PPL above the baseline bf16 eval;

| Configuration | Llama-8B | Qwen3-8B | Qwen3-14B | Qwen3-32B | Llama-70B | MoE-30B | Avg Delta |
|---|---:|---:|---:|---:|---:|---:|---:|
| minimax (RTN) | +0.333 | +0.284 | +0.138 | **+0.099** | +0.201 | +0.208 | +0.211 |
| FourOverSix | **+0.230** | +0.098 | +0.128 | +0.183 | +0.261 | +0.300 | +0.200 |
| Expanded-range MSE (historical) | +0.242 | **+0.028** | **+0.093** | +0.171 | **+0.149** | **+0.149** | **+0.139** |

### MXFP4 ceil_x Observer

#### MXFP4 ceil_x (`mxfp4_ceil_x`)

`mxfp4_ceil_x` is an observer for MXFP4 weight quantization, implemented in
`src/llmcompressor/observers/ceil_x.py`. It accepts only MXFP4 weight arguments:
`type="float"`, `num_bits=4`, symmetric `GROUP` quantization with `group_size=32` and
`scale_dtype=uint8`.

In MXFP4, each block of 32 values is stored relative to a shared power-of-two exponent.
`mxfp4_ceil_x` sets the shared exponent of every block to `ceil(log2(absmax / 7.25))`,
where `absmax` is the largest absolute value in the block. The divisor `7.25` is fixed
and is not a configurable option: it is the boundary derived for Universal Optimal
Scaling (UOS) in the [MXAttention paper](https://arxiv.org/abs/2607.24377), and an
offline sweep over `[6.0, 12.0]` confirmed it for MXFP4 weights. This exponent
keeps a finer quantization step for most values in a block while clipping a few large
outliers. The observer runs no grid search and takes no configuration options, so it
needs a single pass over the weights.

Best used when:
- Quantizing weights to MXFP4 without calibration data (RTN)
- `memoryless_minmax` loses too much accuracy for the target model

**Results** (MXFP4A16 RTN on Qwen3-14B, mean accuracy over 10 rounds; details in the
[Open Research Hub entry](../research/mxfp4-ceilx-qwen3-14b-yzmkbk.md)):

| Configuration | GPQA Diamond | AIME |
|---|---:|---:|
| BF16 baseline | 62.83% | 71.67% |
| RTN `memoryless_minmax` | 55.91% | 60.33% |
| RTN `mxfp4_ceil_x` | **57.43%** | **63.33%** |

### IMatrix Observer

The IMatrix observer weights quantization error by per-input-channel activation importance (E[x²]), so channels that carry more signal get more careful range optimization.

Supports CHANNEL, GROUP, and TENSOR_GROUP strategies for weight-only `Linear` modules. Falls back silently to uniform MSE (i.e., standard `memoryless_mse` behavior) whenever importance data is unavailable.

This observer (`imatrix_mse`) is the default weight observer when calibration
data is available, except FP8 weights, which use `memoryless_minmax`. Without
calibration data, NVFP4 and MXFP4 weights use `memoryless_mse`; other weight
formats use `memoryless_minmax`.

`imatrix_mse` uses the NVFP4 and MX search ranges described above. For MXFP4,
the default search uses `grid=200`, `maxshrink=1 - 1 / 64`, and an exponential
grid. For NVFP4,
the default objective uses `norm=3` with magnitude normalization; GPTQ uses
`norm=2` without magnitude normalization. For MXFP4 with input activations of
8 bits or fewer, non-GPTQ `imatrix_mse` uses `norm=2` without magnitude
normalization, while GPTQ uses `norm=3` with magnitude normalization. MX scale
formats use the exponential search grid by default.

Best used when:
- 4-bit weight quantization accuracy is critical
- You want to combine with GPTQ for further improvement

#### NVFP4 iMatrix search

The `imatrix_mse` observer uses the NVFP4 candidate range and grid by default,
while weighting quantization error by per-input-channel importance and using
magnitude normalization.

**Results** (W4A16, Llama-3.1-8B, group_size=128, WikiText-2 PPL):

| Config | PPL |
|---|---|
| FP16 baseline | 6.24 |
| RTN `memoryless_minmax` | 6.96 |
| GPTQ | 6.92 |
| AWQ | 6.89 |
| RTN `imatrix_mse` | 6.85 |
| GPTQ + `imatrix_mse` | 6.83 |

## Observer Fusion (global_scale)

For TENSOR_GROUP quantization schemes (e.g., NVFP4), layers that are fused at inference time (Q/K/V projections, gate/up MLP projections) must share the same `global_scale`. This is handled automatically by observer fusion:

1. `fuse_weight_observers(model)` scans the model for known fused layer groups and calls `Observer.fuse(observers_and_modules)` with `(observer, module)` tuples
2. Each observer stores weak references to its fused partners' modules in `_fusions: dict[Observer, ref[Module]]`
3. When `get_qparams()` is called on any fused observer:
   - It automatically observes any fused observers that don't have statistics yet by calling them with their stored module references
   - It computes `global_scale` from the absmax across its own statistics **and** all fused observers' statistics

This design eliminates the need to explicitly observe all fused modules before calling `get_qparams()` - unobserved fused modules are handled on-demand. The weak references prevent circular reference cycles between observers and modules. It also handles situations where the subgraphs being quantized at the same time don't include all fused modules.

The fused layer groups are defined in `FUSED_MODULE_MAPPINGS` (`llmcompressor.observers.fused_mappings`), which `model_free_ptq` and HIGGS use as well. A group applies to a parent module when all of its required layers are present, and its optional layers join when present:
- `gate_proj` / `up_proj`, `w1` / `w3` (MLP and MoE expert layers)
- `c_fc_0` / `c_fc_1` (EXAONE 3 and 3.5 MLP)
- `q_proj` / `k_proj`, optional `v_proj` (attention; Gemma 4 `attention_k_eq_v` layers have no `v_proj`)
- `q_proj` / `k_proj` / `v_proj` / `b_proj` / `f_a_proj`, optional `g_proj` (Kimi delta attention)
- `in_proj_qkv` / `in_proj_z` and `in_proj_b` / `in_proj_a` (Qwen3.5 gated delta net)
- `q_proj` / `k_proj` / `v_proj` / `g_proj`, when unpacked `a_proj` and `b_proj` are also present (OLMo-Hybrid gated delta net)
- `q_proj` / `k_proj` / `v_proj` / `b_proj`, when unpacked `f_proj` (transformers: `forget_gate.f_proj`) is also present (Bailing MoE V3 delta attention)
- `q_a_proj` / `kv_a_proj_with_mqa`, optional `g_proj` (multi-latent attention; Kimi MLA output gate)
- `wq_a` / `wkv_a_with_mqa` (multi-latent attention, Mistral checkpoint names)
- `q_a_proj` / `kv_proj` and `kv_proj` / `gate_proj` (DeepSeek V4 attention and compressors; checkpoint names `wq_a` / `wkv` and `wkv` / `wgate`)
- `wk` / `weights_proj` (DeepSeek sparse attention indexer)

`model_free_ptq` and HIGGS resolve these groups on all weight names of the checkpoint, so a layer that decides a group counts even when it is ignored or stored in another shard. Only a group's quantized layers are fused: `model_free_ptq` gives them one global scale, and HIGGS measures them with one global scale and assigns them one scheme. Weights created during conversion, such as experts split from a fused `gate_up_proj` tensor, are grouped among the tensors loaded with them.

## DDP Synchronization

Each observer subclass declares an `_act_sync_dict` mapping attribute names to DDP reduce operations. The base class `sync_activation_stats()` iterates this dict to all-reduce accumulated statistics across ranks:

| Observer | Synced Attributes | Reduce Op |
|----------|-------------------|-----------|
| `static_minmax` | `min_vals`, `max_vals` | MIN, MAX |
| `minmax` / `mse` | `min_vals`, `max_vals` | AVG |
| `memoryless_minmax` / `memoryless_mse` / `mxfp4_ceil_x` | *(none)* | — |
| `imatrix_mse` | `_imatrix_sum`, `_imatrix_count` | SUM |

## Quantization Strategies

Observers support multiple quantization strategies via the `QuantizationArgs.strategy` field:

- `TENSOR`: Statistics computed across the entire tensor.
- `GROUP`, `TENSOR_GROUP`: Tensor sliced into equal-sized groups along columns. `TENSOR_GROUP` additionally computes a `global_scale`.
- `CHANNEL`: Per-channel statistics (e.g., across output dimensions).
- `TOKEN`: Per-token statistics along token or sequence dimensions.
- `BLOCK`: Block-wise quantization with configurable block structure.

### GPTQ Activation Ordering (`actorder`)

Column reordering for GPTQ `actorder` is handled at compression time, after
observer statistics have been collected; it does not change observer ranges or
the statistics accumulated during calibration. When enabled, GPTQ sorts the
working weight columns by descending Hessian diagonal (activation importance),
reorders both axes of the working Hessian, performs the solve, and restores the
original column order before saving. The resulting checkpoint keeps the normal
column order and runtime quantization format; any `g_idx` used to select group
scales is an internal GPTQ work tensor, not a runtime activation-ordering
requirement.

The currently supported GPTQ values are:

- `static`: the default for `GPTQModifier`; an alias for `weight`.
- `weight`: activation ordering during the GPTQ solve only. It keeps the normal
  runtime quantization format and typically gives a small accuracy improvement
  over no activation ordering without adding runtime latency.
- `None`: disables activation ordering.

The older `group` and `dynamic` activation-ordering modes have been removed,
and `actorder=true` is rejected. Set `actorder` on `GPTQModifier` or on the
weight `QuantizationArgs`; conflicting values at both levels raise an error.

## Observer Configuration Parameters

Observers can be configured with optional keyword arguments via `QuantizationArgs.observer_kwargs`.

### MinMax observers (`minmax`, `static_minmax`, `memoryless_minmax`)

| Argument             | Default | Description |
|----------------------|---------|-------------|
| `averaging_constant` | `0.01`  | EMA weight for moving average observers. Only applies to `minmax`. Higher values weight recent observations more heavily. |

### MSE observers (`mse`, `memoryless_mse`)

Both observers use the same search options described in the
[`MemorylessMSEObserver` docstring](https://github.com/vllm-project/llm-compressor/blob/main/src/llmcompressor/observers/mse.py).
`mse` additionally smooths successive ranges with `averaging_constant`;
`memoryless_mse` processes each observed tensor independently. Quantization
modifiers supply format-specific defaults where needed.

| Argument             | Default | Description |
|----------------------|---------|-------------|
| `maxshrink`          | `0.95`  | Maximum shrink amount in grid steps. Number of search steps is `int(maxshrink * grid)`. |
| `patience`           | `0`     | Number of consecutive steps without strict improvement before early stopping in the eager implementation. Triton always evaluates the full grid. |
| `grid`               | `200.0` | Resolution of the shrink search. Higher values give finer granularity. |
| `norm`               | `2.8`   | Exponent used when computing the error. `norm=2` approximates MSE. |
| `expand`             | `1.0`   | Multiplier for the initial min/max range. Must be at least `1.0`; NVFP4 defaults to `1.8`. |
| `averaging_constant` | `0.01`  | EMA weight for moving average. Only applies to `mse`. |
| `grid_type` | Format-dependent | Exponential when MX scales are generated (E8M0), linear otherwise. Exponential candidates are `1, 1/2, 1/4, ...`. |
| `magnitude_normalization` | `True` | Multiply each powered error by `sqrt(w² + group_absmax²)`, where `group_absmax` is the maximum absolute observed weight in the quantization group. |

For NVFP4, MSE uses `grid=200`, `patience=0`, `expand=1.8`, and
`maxshrink=1 - 0.8 / 1.8`. MX scale formats use `grid=200`, `patience=0`,
`expand=1.0`, and `maxshrink=1 - 1 / 64`; their grid is exponential.

MSE and iMatrix grid searches run with `global_scale=None` — the shrink search optimizes using FP32 scales, since `global_scale` cancels out when comparing quantization error across shrink candidates. The actual `global_scale` is computed later in `get_qparams()` from the final min/max values.

### IMatrix observer (`imatrix_mse`)

The search options and objective are documented once in the
[`IMatrixMSEObserver` docstring](https://github.com/vllm-project/llm-compressor/blob/main/src/llmcompressor/observers/imatrix.py).
`imatrix_mse` uses format-specific NVFP4 and MX search ranges automatically.

| Argument      | Default | Description |
|---------------|---------|-------------|
| `maxshrink`   | `0.95`  | Maximum shrink factor for the grid search. The search evaluates `int(maxshrink * grid)` shrink steps. |
| `patience`    | `0`     | Number of consecutive steps without strict improvement before early stopping in the eager implementation. Triton always evaluates the full grid. |
| `grid`        | `200`   | Number of grid steps. Higher values give finer granularity at the cost of speed. |
| `norm`        | `2.8`   | Exponent used when computing the importance-weighted error; quantization modifiers may set a format-specific value. |
| `expand`      | `1.0`   | Multiplier for the initial min/max range. Must be at least `1.0`; NVFP4 defaults to `1.8`. |
| `strict`      | `False` | If `True`, raise an error instead of falling back to uniform MSE when importance data is unavailable. |
| `grid_type` | Format-dependent | Exponential when MX scales are generated (E8M0), linear otherwise. |
| `magnitude_normalization` | `True` | Multiply each importance-weighted error by `sqrt(w² + group_absmax²)`. |

## DDP (Distributed) Support

Observers support distributed data-parallel calibration. When activation quantization runs across multiple ranks (each rank processing a disjoint partition of the calibration dataset), observer statistics must be synchronized before quantization parameters are computed so all ranks produce identical results.

### How it works

Each observer class declares a `_act_sync_dict` class attribute mapping statistic attribute names to their `torch.distributed.ReduceOp`. The base class `sync_activation_stats()` method iterates this dict and issues async `dist.all_reduce` calls:

```python
# Called by QuantizationMixin.sync_obs_act_stats() at each layer boundary
pending_comms = observer.sync_activation_stats()
# ... wait_for_comms(pending_comms) once all observers in the subgraph are queued
```

Only **activation** statistics are synchronized. Weight statistics are never synced because weights are identical across all ranks (broadcast during model load).

### Per-observer sync behavior

| Observer | Synced statistics | Reduce op | Notes |
|----------|-------------------|-----------|-------|
| `static_minmax` | `min_vals`, `max_vals` | MIN, MAX | Global min/max across all ranks |
| `minmax` (EMA) | `min_vals`, `max_vals` | AVG | Global min/max across all ranks |
| `memoryless_minmax` | *(none)* | — | Stateless; each rank's data is independent |
| `mse` (EMA) | `min_vals`, `max_vals` | AVG | Averages the per-rank MSE-optimal ranges |
| `memoryless_mse` / `mxfp4_ceil_x` | *(none)* | — | Stateless; each rank's data is independent |
| `imatrix_mse` | `_imatrix_sum`, `_imatrix_count` | SUM | Accumulates importance scores across ranks before normalization |

For more information on the distributed oneshot workflow, see [Distributed Oneshot](./big_models_and_distributed/distributed_oneshot.md).

## Example Usage

```python
import torch
from llmcompressor.observers import Observer
from compressed_tensors.quantization import QuantizationArgs

args = QuantizationArgs(num_bits=4, strategy="group", group_size=128)
observer = Observer.load_from_registry(
    "minmax",
    base_name="weight",
    args=args,
)

# Phase 1: accumulate statistics
x = torch.randn(64, 512)
observer(x)

# Phase 2: compute quantization parameters
qparams = observer.get_qparams()
scale = qparams["scale"]
zero_point = qparams["zero_point"]
```

## Example YAML Usage

```yaml
quantization_stage:
  quantization_modifiers:
    GPTQModifier:
      weights:
        observer: mse
        observer_kwargs:
          maxshrink: 0.1
          patience: 10
          averaging_constant: 0.05
          grid: 128.0
          norm: 2.0
        num_bits: 4
        type: int
        symmetric: true
        strategy: channel
      targets:
        - Linear
```
