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

For RTN, set `weight_observer="codebook_mse"` to fit unweighted codebooks or
`weight_observer="codebook_imatrix"` to use collected input importance. Set
fitting options such as `scale_fit_iterations` in the weight quantization args'
`observer_kwargs`, following the normal observer configuration path. Observer
selection is explicit for this experimental format.

The other scripts cover delayed and ordinary GPTQ, plus RTN, for Qwen3-30B-A3B
expert-only and attention-plus-experts scopes and Qwen3-8B/27B attention-plus-MLP
scopes. Scripts can be run from the repository root, for example:

```bash
LUTB_GROUP_ACTIVATION_WEIGHT=0.75 \
python \
  src/llmcompressor/modifiers/experimental/lutb/examples/qwen3_30b_a3b_moe_gptq_delayed.py
```
