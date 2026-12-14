# Model Restructuring Lifecycle

Model restructuring prepares the module structure before modifiers initialize,
while deferring work on real weights until calibration needs them. This lets
modifiers resolve targets and install hooks on their final calibration modules.
Materializing a subgraph fills those same objects with real tensors; it does not
replace them and reinitialize their modifiers.

## Code organization

All restructuring implementations and their tensor residency helpers live in
`src/llmcompressor/modeling/restructures/`:

```text
restructures/
├── __init__.py       # handler and restructure class exports
├── base.py           # ModuleRestructure and direct tensor transfer
├── handler.py        # meta conversion and pending source ownership
├── offload.py        # staging, onloading/conversion, and offloading
├── decompression.py  # compressed checkpoint → calibration weights
├── offset_norm.py    # native offset norm ↔ calibration norm
└── moe/
    ├── linearize.py          # MoE restructure, loading context, repacking
    ├── linear_experts.py     # calibration-friendly 2D expert modules
    ├── conversion_mappings.py
    ├── context.py           # calibration routing context
    ├── helpers.py
    ├── pack_helpers.py
    └── ...                  # architecture adapters
```

| Component | Responsibility |
| --- | --- |
| `RestructureHandler` | Convert registered model state to meta, own the pending target-to-source mapping, and run ordered restructures. |
| `ModuleRestructure` implementations | Change the meta structure, repeat the conversion on selected real sources, and optionally restore native modules. |
| `offload.py` | Stage source caches, onload weights, invoke source conversions, initialize new qparams, and offload calibrated modules. |
| Pipelines | Select the modules for each calibration step and order calibration, restoration, and offloading. |

Import the classes from the package:

```python
from llmcompressor.modeling.restructures import (
    ModuleRestructure,
    RestructureHandler,
)
from llmcompressor.modeling.restructures.offload import (
    onload_and_restructure_modules,
    subgraph_offload_modules,
    subgraph_stage_modules,
)
```

## Preparation and ownership

`convert_model_to_meta()` visits each module once, including the root. It makes a
shallow source holder with the original direct parameters and buffers, then puts
meta placeholders on the live module. Existing offload caches stay on the source.
Ordinary Python attributes, including unregistered tensor attributes, stay as they
were. This is not a second executable model: source children still point to live
children, and source forward methods are not used.

The handler owns one pending entry per live target:

```python
handler.mapping[target] = {
    "source": source_holder,
    "restructures": [],  # ordered operations registered during meta restructuring
}
```

`apply_restructuring()` then invokes each operation's `restructure_targets()`.
An operation may change a module in place or replace it. Replacements update the
model and the shared mapping; MoE conversion also accounts for its generated
children. No restructuring metadata is attached to live modules.

The current order is:

1. **MoE linearization:** build calibration-friendly 2D experts. Its real-weight
   conversion also decompresses experts when necessary, independently of recipe
   targets and `layerwise_decompression`.
2. **Checkpoint decompression:** remove the checkpoint quantization representation
   from modules targeted by recipe modifiers. With `layerwise_decompression=True`,
   also decompress the other compressed modules.
3. **Offset norms:** replace supported native offset norms with temporary
   calibration norms.

Only after these meta conversions do modifiers initialize. Their hooks, target
resolution, observers, and mappings therefore refer to the calibration structure.
Restructures operate on meta tensor metadata at this stage; operations that need
weight values belong in source conversion.

## Sequential lifecycle

The following pseudocode omits activation caching, error propagation, and recipe
details, but preserves the lifecycle order:

```python
# Oneshot preparation: configure source caches before making meta placeholders.
set_onload_device(model, onload_device)
handler = RestructureHandler(
    model, modifiers=recipe.modifiers, layerwise_decompression=enabled
)
handler.convert_model_to_meta()
handler.apply_restructuring()
model = handler.model
initialize_modifiers(model)

# Trace the calibration structure, keeping registered state on meta.
graph, targets = trace_graph(model, ...)
persistent = find_modules_outside_graph(model, graph)
persistent_offload = onload_and_restructure_modules(persistent, handler, device)
calibration_start()
subgraphs = partition_subgraphs(model, graph, targets, ...)
validate_subgraphs(model, subgraphs, handler)

for subgraph in subgraphs:
    modules = subgraph.submodule_dict(model)
    subgraph_stage_modules(modules, handler)  # may be prefetched
    offload_settings = onload_and_restructure_modules(modules, handler, device)
    calibrate(subgraph)
    sequential_epoch_end(modules)
    propagate_if_requested(subgraph)
    compress_if_requested(modules)
    handler.restore_modules(modules)
    subgraph_offload_modules(modules, offload_settings)

handler.restore_modules(persistent)
subgraph_offload_modules(persistent, persistent_offload)
calibration_end()
```

Outside MoE linearization, `layerwise_decompression=False` retains checkpoint tensors
and quantization schemes for untargeted modules. Calibration forwards use a temporary
decompressed copy where needed, since compressed-tensors does not execute packed
weights directly. `layerwise_compression=True` skips modules that are already
compressed. Saving mixed checkpoint and recipe schemes writes precise module targets
so overlapping original patterns cannot select the wrong scheme on reload.
Saving with `save_compressed=False` materializes dense weights for the output.
When `oneshot` loads a compressed checkpoint from a model path, it retains the
packed weights until this restructuring step.

Persistent modules supply state outside traced subgraphs, such as direct root
parameters and buffers. They are materialized before partitioning so the automatic
planner can account for their memory. A whole-model subgraph can own the root
itself. Staging may overlap with calibration of a different subgraph; overlapping
live modules or source holders disable that prefetch.

### Materializing one subgraph

`onload_and_restructure_modules()` consumes the same FQN-to-module dictionary that
the pipeline uses for calibration and offloading:

1. Resolve pending live targets to their source holders. Already materialized
   targets resolve to themselves.
2. Read source state through compressed-tensors' `OffloadCache`, which coordinates
   shared source tensors. Save cache settings for offloading and remove source
   dispatch wrappers after obtaining the onloaded tensors.
3. Invoke each registered operation's `restructure_and_transfer_sources()` on
   the pending entries that selected it.
4. Transfer unchanged modules' state and remove the consumed handler entries.
5. Materialize newly initialized quantization parameters that have no checkpoint
   source. This is separate from moving checkpoint tensors.

`transfer_module_state()` moves only direct parameters and buffers. Its caller
handles descendants. It assigns source tensor objects to the initialized live
module, preserving the module's identity and hooks, but replacing meta tensor
objects. It leaves already-real target state and state absent from the source
alone, checks compatible shapes, and empties the source state dictionaries.

Permanent conversions release their source after transfer. Offset-norm conversion
keeps the original native norm in its own `original_modules` mapping until restore;
it is no longer pending in the handler. Restoration converts the calibrated weight
back to the native representation, replaces module references, and updates the
caller's module dictionary so the following offload sees the restored modules.
Restoration does not explicitly onload or offload modules; a weight access can
trigger the existing cache dispatch.

## Other pipeline modes

- **Basic** uses the sequential lifecycle with a whole-model subgraph.
- **Independent** reuses the handler across modifier pipelines. Permanent
  conversions happen on the first materialization. Restored native offset norms
  remain native on later passes; the handler does not replay meta conversion.
- **Data-free** materializes the full model, offloads it, and runs callbacks with
  cache-backed weights. It then restores temporary modules and offloads newly
  restored modules. Unlike sequential calibration, its initial materialization
  can hold all weights at once.

## Adding a restructure

Subclass `ModuleRestructure` and add an instance to the handler's ordered list.
Implement these contracts:

| Method | Contract |
| --- | --- |
| `restructure_targets(model, mapping)` | Operate on meta tensors, register affected entries, update replacement references and mappings, and return the model. |
| `restructure_and_transfer_sources(targets, device, offload_kwargs)` | Convert onloaded source values, transfer into existing targets, and remove consumed `source` entries. Update offload settings if generating children. |
| `restore(model, modules)` | Optional; undo temporary conversions only for supplied modules, update both model and dictionary references, and return the model. The default is a no-op. |

For a conversion that preserves each module's children and edits its direct
tensors in place, the shape is:

```python
from llmcompressor.modeling.restructures.base import transfer_module_state


class ExampleRestructure(ModuleRestructure):
    def restructure_targets(self, model, mapping):
        for module in model.modules():
            if matches(module):
                mapping[module]["restructures"].append(self)
                convert(module)  # must also work on meta
        return model

    def restructure_and_transfer_sources(self, targets, device, offload_kwargs):
        for target, entry in targets.items():
            convert(entry["source"])
            transfer_module_state(target, entry["source"])
            del entry["source"]
```

This is a template, not a composable transformation engine: the current source
hooks consume their entries. Adding multiple operations for the same source
requires deciding which operation transfers and releases it. Do not assume that
appending operations alone makes arbitrary overlaps safe.

Tests should cover meta structure before initialization, value parity after
conversion, source release, and offload settings. For temporary conversions,
also check restoration updates all aliases and the caller's module dictionary.
Existing coverage is in `tests/llmcompressor/modeling/test_module_restructure.py`,
`test_decompression.py`, the MoE tests in the same directory, and
`tests/llmcompressor/pipelines/sequential/test_restructure*.py`.

Modifiers with explicit `targets` and `ignore` fields use the base modifier's target
resolution for decompression. A modifier that infers targets or modifies partners of
another modifier's targets should implement `get_decompression_targets()` or
`get_decompression_dependencies()` so those modules are prepared before modifier
initialization.

## Boundaries to preserve

- A lazily linearized MoE must belong to a single sequential subgraph. Individual
  expert targets that split it require upfront linearization instead. The
  post-partition validator also rejects fused observer groups split across
  subgraphs.
- Offload caches coordinate loading shared sources. Assigning tensors during
  transfer does not preserve references to old meta tensor objects, and general
  propagation of mutations through tied tensors across offload cycles needs
  separate consideration.
- This lifecycle prepares registered state on meta; it does not make arbitrary
  value-dependent modifier initialization or model code meta-compatible.
- MoE repacking is a separate saving operation. It is not a subgraph restore hook.

## Import locations

The internal modules formerly at `modeling.module_restructure`,
`modeling.decompression`, `modeling.offset_norm`, `modeling.moe`, and
`pipelines.sequential.{restructure,offload}` now live in this package. Use
`modeling.restructures.base`, `.decompression`, `.offset_norm`, `.moe`, and
`.offload`, or import `RestructureHandler` from `modeling.restructures`.
The existing `llmcompressor.modeling` exports, including `patch_moe_mappings` and
`repack_moe`, remain available.
