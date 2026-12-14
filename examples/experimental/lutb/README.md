# Experimental LUT-B examples

These recipes demonstrate the compressed-tensors codebook presets with GPTQ:

- `qwen3_30b_a3b_moe_gptq.py` uses `LUTB`, with one E8M0 scale per 8×64 tile.
- `qwen3_30b_a3b_moe_gptq_block32_imatrix.py` uses `LUTB_BLOCK32`, with one
  E8M0 scale per output channel per 32 K values inside each tile.

Both use 3-bit packed indices and E4M3 codebooks, stored as
`weight_packed`, `weight_codebook`, and `weight_scale`.

The delayed GPTQ examples compare ordinary activation ordering with an ordering
that balances per-column activation magnitude against the mean activation
magnitude of each original LUT-B column tile. Set
`LUTB_GROUP_ACTIVATION_WEIGHT` to control the balance (`0` is activation-only,
`1` is tile-mean-only); delayed examples default to `0.001`.

`GPTQLutBModifier(use_imatrix=False)` fits codebooks using unweighted weight
error. Set `use_imatrix=True` to weight the fit with the normalized diagonal of
the calibration Hessian, which estimates per-input activation energy. GPTQ
requires calibration data in either mode. Set `scale_fit_iterations` on the
modifier to override the default scale-refinement count.

For observer-based codebook fitting, the `codebook_mse` observer fits unweighted
codebooks and `codebook_imatrix` collects input importance before fitting. Their
fit options can be passed through `weight_observer_kwargs`, for example
`scale_fit_iterations: 0` disables exponent refinement. These observers are
available for standard quantization flows that update codebook qparams before
packing.

The other scripts cover delayed and ordinary GPTQ, plus RTN, for Qwen3-30B-A3B
expert-only and attention-plus-experts scopes and Qwen3-8B/27B attention-plus-MLP
scopes. Scripts can be run from the repository root, for example:

```bash
LUTB_GROUP_ACTIVATION_WEIGHT=0.75 \
python examples/experimental/lutb/qwen3_30b_a3b_moe_gptq_delayed.py
```
