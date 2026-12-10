# LUT-B GPTQ examples

These recipes demonstrate the two compressed-tensors codebook presets with
GPTQ:

- `qwen3_30b_a3b_moe_gptq.py` uses `LUTB`, with one E8M0 scale per 8×64 tile.
- `qwen3_30b_a3b_moe_gptq_block32_imatrix.py` uses `LUTB_BLOCK32`, with one
  E8M0 scale per output channel per 32 K values inside each tile.

Both use 3-bit packed indices and E4M3 codebooks, stored as
`weight_packed`, `weight_codebook`, and `weight_scale`.

`GPTQLutBModifier(use_imatrix=False)` fits codebooks using unweighted weight
error. Set `use_imatrix=True` to weight the fit with the normalized diagonal of
the calibration Hessian, which estimates per-input activation energy. GPTQ
requires calibration data in either mode.

For observer-based codebook fitting, the `codebook_mse` observer fits unweighted
codebooks and `codebook_imatrix` collects input importance before fitting. Their
fit options can be passed through `weight_observer_kwargs`, for example
`scale_fit_iterations: 0` disables exponent refinement. These observers are
available for standard quantization flows that update codebook qparams before
packing.
