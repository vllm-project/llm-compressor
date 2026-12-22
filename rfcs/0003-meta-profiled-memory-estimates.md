# [RFC] Empirical memory estimates: meta-tensor profiling with `TensorProfiler`

> **Status:** implemented on the planning branch; see the update section.
> **Context:** follow-up to [RFC 0002](0002-sequential-memory-estimate-accuracy.md),
> which measured the analytic estimates (as of `refactor-auto-memory`) under-
> predicting real subgraph peaks by ~2.4x. This RFC investigates the
> alternative suggested there: instead of hand-derived formulas, run each
> module/subgraph forward on **meta tensors** under
> `compressed_tensors.entrypoints.convert.memory.TensorProfiler(catch_exception=True)`
> and read off the peak.
> **Question:** is meta-tensor profiling accurate enough to replace the
> analytic activation estimates, and what does it take to make it work?

## TL;DR

**Yes.** With three small shims, meta-tensor profiling reproduces real GPU
allocation peaks almost exactly, while the analytic estimates are off by
2-3x. Final validation, with profiles run under `torch.no_grad()` like the
real calibration pipeline (earlier numbers in the wild were inflated by
autograd-saved activations):

| unit (Qwen3-0.6B, fp16, 4096 tokens) | analytic estimate | meta profile | real (TensorProfiler on cuda) |
|---|---|---|---|
| decoder layer scratch | 92 MB | **119.5 MB** | 119.5 MB (exact) |
| end-to-end planner peak vs measured | | 0.47 GB | 0.46 GB |

The meta profile captures everything the analytic model misses — RMSNorm fp32
upcasts, fp32 rotary promotion of q/k, SiLU temporaries, FX-frame locals that
stay alive until `return`, weight views — because it observes the *same Python
code with the same liveness semantics*, just on a device where allocation is
free. The remaining ~7% is real-device kernel workspace (cuBLAS, flash-attention
lse) that no storage-tracking profiler sees.

Crucially, this also **subsumes the held term**: `TensorProfiler` counts a
module's weight storage the first time an op exposes it (e.g. the `weight.t()`
view feeding an `mm`), so a single subgraph-level profile number already
includes that subgraph's weights — no separate `module_size` addition (and no
risk of double-counting; see *Design*).

## Method

The profiling recipe that produced the numbers above:

1. **Meta copy of the model.** The traced `subgraphs` bind modules by name
   against the model, so profiling uses a structurally identical copy whose
   parameters/buffers live on `torch.device("meta")`
   (`copy.deepcopy` + `to_empty("meta")`, or deepcopy under
   `with torch.device("meta"):` to avoid copying real weight data).
2. **Meta activations.** Feed each subgraph meta inputs shaped for the
   candidate `num_tokens`, preserving real dtypes (see shim 3).
3. **Run under `TensorProfiler(catch_exception=True)`**, call
   `subgraph.forward(meta_model, **inputs)`, read `profiler.memory_peak`.
   Repeat for every subgraph; take the max as the planning estimate.

### The three shims

**1. `scaled_dot_product_attention` must be intercepted (sdpa/flash only).**
On meta, no flash/mem-efficient kernel exists, so `F.scaled_dot_product_attention`
silently decomposes into the math path (bmm + softmax) and materializes the
`[B, H, L, L]` score matrix — 427+ MB at 3654 tokens, 5x *over*-estimating a
layer whose real peak is 318 MB. Monkeypatching it to fabricate the
flash-shaped output restores the O(tokens) cost model:

```python
def fake_sdpa(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, ...):
    return query.new_empty((*query.shape[:-1], value.shape[-1]))
```

Only patch when `config._attn_implementation` is sdpa/flash. For `"eager"`
the math-path decomposition is *correct* — eager attention really does
allocate the score matrix — so let it run through.

**2. Data-dependent mask utilities must be short-circuited.**
`create_causal_mask` internally does `torch.all(...)`-style checks that cannot
execute on meta (`NotImplementedError: Cannot copy out of meta tensor`).
Patch the *modeling module's* binding (the compiled FX code and the layer
forwards resolve `create_causal_mask` from their module globals, so patching
`transformers.masking_utils` alone is not enough) to return `None` when any
input is on meta. This matches reality: with an ignorable all-ones mask and
sdpa, transformers returns `None` and flash runs `is_causal` — verified in the
real runs (`aten._scaled_dot_product_flash_attention`, no mask tensor).

**3. Meta inputs must reproduce real dtypes, not just shapes.** An early run
passed fp32 rotary cos/sin to the meta profile and "gained" 40% of phantom
peak — but rotary embeddings return cos/sin in the *activation* dtype
(`cos.to(dtype=x.dtype)`), so the real forward never promotes q/k to fp32.
(The apparent match of the fp32 run against a "real" 196.8 MB attention peak
was an artifact: the real run had crashed mid-forward on a dtype mismatch and
`catch_exception=True` measured only the partial profile.) The fix is simply
to build `position_embeddings` in the model dtype. RMSNorm's fp32 upcast, by
contrast, *is* real and is captured automatically by the profile.

A related trap: validation forwards must run under `torch.no_grad()`, like
the pipeline's `calibration_forward_context`. Without it, autograd-saved
activations inflate both sides of the comparison (~2.7x on the decoder
layer), since parameters loaded via `from_pretrained` require grad.

## Validation detail

- **Decoder layer**: meta 317.7 MB vs real 318.3 MB. The real peak was
  confirmed op-by-op: identical storages are allocated on both devices; the
  difference is within noise.
- **Tail subgraph**: meta 1619.5 MB vs real 1747.3 MB (7% under). The gap is
  kernel workspace invisible to storage tracking. Note the tail subgraph's
  composition matters: with `targets_per_subgraph=1` the last subgraph is the
  final layer's MLP tail + norm + lm_head (the partition boundary is not the
  layer edge), and FX-compiled frames keep locals alive until return — the
  meta profile reproduces this automatically because liveness is Python
  refcounting, identical on meta.
- **Speed**: a full 29-subgraph meta pass takes well under a second on
  CPU-only execution; there is no GPU cost at all, and it can run during
  planning on the same process that traced the model.

## Design (proposed)

Replace the analytic scratch path in
`_estimate_node_scratch_memory` / `_get_token_budget` with subgraph-level
meta profiling:

1. After `_trace_graph` + `_partition_subgraphs`, build the meta model copy
   once.
2. Define `profiled_peak(subgraph, num_tokens) -> int`:
   - build meta inputs for `subgraph.input_names` from the config (dtype =
     `config.dtype`, fp32 rotary/position embeddings, `None` masks under the
     create_causal_mask patch);
   - run under `TensorProfiler(catch_exception=True)`;
   - if `profiler.exception is not None`, **fall back to the current analytic
     estimate** for that subgraph (this is the `catch_exception=True` escape
     hatch for exotic models whose forwards touch data on meta).
3. Per-subgraph planning memory = `profiled_peak + modifier_estimates +
   residual_stream`. Note what is *not* added: `module_size` weights are
   already inside `profiled_peak` via first-seen weight storages. Modifier
   memory (`estimate_sequential_memory`) stays analytic — observer and Hessian
   scratch is not exercised by a plain forward — and the per-descendant fix
   from RFC 0002 #1 still applies to it.
4. Token search: memory is affine in `num_tokens` for sdpa/flash models
   (all tracked terms are O(tokens)), so profile at two token counts and
   solve, or profile per binary-search step (each costs milliseconds). For
   eager attention the quadratic term means profiling per candidate budget is
   the safe default.
5. Run the profiles under `calibration_forward_context`-equivalent state —
   in particular `disable_lm_head`, which makes lm_head return meta outputs
   during real calibration (RFC 0002 #3). A meta profile that *includes*
   lm_head would re-introduce the phantom 1.1 GB logits term; a meta profile
   under `disable_lm_head` reproduces the real (empty) cost for free.

Hybrid fallback: keep `_estimate_module_act_memory` for modules whose
forwards fail on meta (covered by `catch_exception`) and for the
`hidden_states`-less leaves (plain `Linear`/`Embedding`) where the analytic
output-size formula is exact.

## Update: implemented

The design above is now implemented on the planning branch, in
`src/llmcompressor/pipelines/sequential/memory.py`:

- `_estimate_node_scratch_memory` walks a node's module tree and profiles each
  unit on meta tensors (`_profile_module_scratch`), caching by module
  shape so identical decoder layers profile once. Analytic estimates remain
  the fallback for modules which fail to execute on meta.
- The sdpa stub (`_stubbed_sdpa`) applies to all profiles; eager attention
  runs through untouched (its score materialization is real).
- Weight storages are pre-registered with the profiler, so profiles measure
  activations only and the held/scratch/residual decomposition is unchanged.
- Profiles run under `torch.no_grad()`, with hooks disabled, with
  `quantization_enabled = False` on quantized modules, and skip observer
  submodules entirely — otherwise profiled forwards poison real calibration
  state with meta statistics (found via the fused-observer tests).
- Output embeddings (`lm_head`) contribute no scratch, matching
  `disable_lm_head`'s meta outputs during calibration.
- The walk profiles containers of attention directly (the stub makes that
  exact) rather than summing per-part peaks, whose peaks do not coincide and
  overcount ~1.8x; the attention-atomic special case survives as the
  *fallback* when a container profile fails (exotic attention backends).
- Beyond a token cap (2^22), profiles are taken at the reference count and
  scaled linearly; eager attention instead falls back to the analytic
  quadratic term.

The accuracy test
(`tests/llmcompressor/pipelines/sequential/test_memory_estimate_accuracy.py`)
asserts estimated/measured within 1.5x; measured ratios are ~1.0-1.06.

## Remaining gaps / open questions

- **Kernel workspace (~7%):** flash-attn lse, cuBLAS workspaces. Could add a
  blanket 1.1x multiplier to profiled peaks; measure across architectures
  before hardcoding.
- **The rotary on meta:** running `model_rotary_emb` on the meta copy fails
  (`inv_freq.to(device=meta, dtype=float)` — copy out of meta). Either keep
  small non-parameter buffers on their real device in the meta copy, or
  construct `(cos, sin)` meta tensors directly in fp32. The latter is what
  the validation above did; it needs a per-architecture notion of "what the
  pipeline's activations cache holds for `position_embeddings`".
- **Where to patch `create_causal_mask`:** patching every modeling module that
  imports it is fragile. A dispatch-level equivalent (intercept the
  `torch.all`/`.item()`-producing ops and return a canned `True`) would be
  generic but invasive; the pragmatic version is patching
  `transformers.masking_utils` plus the specific modeling modules of the
  model being traced.
- **Nested meta shims for other attention backends** (flash-attn 2/3 package,
  FlexAttention) need the same treatment as sdpa.
- **Is subgraph-level or module-level profiling better?** The original
  suggestion was module-level: for each node root whose `forward` signature
  contains `hidden_states`, build meta activations and profile that module.
  This matches the validation above (317.7 vs 318.3) and deduplicates nicely
  (profile one representative per module class, since all decoder layers are
  identical). Subgraph-level profiling is simpler wrt inputs (the FX graph
  tells you exactly what to feed) but re-profiles every layer. Both work;
  module-level with a per-class cache is the cheaper default.

## Appendix: minimal reproduction

```python
# decoder layer: meta profile vs real peak
import torch, torch.nn.functional as F, copy
from transformers import AutoModelForCausalLM
from compressed_tensors.entrypoints.convert.memory import TensorProfiler
from llmcompressor.utils.dev import skip_weights_download

real_sdpa = F.scaled_dot_product_attention
F.scaled_dot_product_attention = lambda q, k, v, **kw: q.new_empty(
    (*q.shape[:-1], v.shape[-1]))

with skip_weights_download():
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B", dtype=torch.float16)
meta_model = copy.deepcopy(model).to_empty(device="meta").eval()
meta = torch.device("meta")
N, hidden, hd = 3654, meta_model.config.hidden_size, meta_model.config.head_dim

with TensorProfiler(catch_exception=True) as prof:
    meta_model.model.layers[0](
        torch.randn(1, N, hidden, dtype=torch.float16, device=meta),
        attention_mask=None,
        position_embeddings=(torch.randn(1, N, hd, dtype=torch.float32, device=meta),)*2,
    )
print(prof.memory_peak[meta] / 1e6, "MB")  # 317.7 vs 318.3 measured on cuda
F.scaled_dot_product_attention = real_sdpa
```

The cuda-side ground truth comes from running the traced subgraphs on the
real model under `TensorProfiler` (see
`tests/llmcompressor/pipelines/sequential/test_memory_estimate_accuracy.py`
on `worktree-memory-estimate-accuracy-test`, which logs per-subgraph
estimated vs measured breakdowns).
