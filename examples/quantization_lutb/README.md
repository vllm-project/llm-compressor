# LUT-B Qwen examples

These recipes use compressed-tensors' `LUTB_BLOCK32` preset to produce the
current vLLM LUT-B layout: one 3-bit codebook per 8×64 weight tile and E8M0
scales per output channel per 32 K values (`sub_block_structure: [1, 32]`).
The packed indices, E4M3 codebooks, and scales are saved as the standard
`weight_packed`, `weight_codebook`, and `weight_scale` tensors.

The CT `LUTB` preset remains available for the earlier single-scale-per-tile
format. Use `LUTB_BLOCK32` when producing checkpoints for vLLM's LUT-B MoE or
compressed-tensors linear support.

LLM Compressor fits the codebooks with a weight observer. The default
`codebook_mse` observer uses unweighted reconstruction error and can fit without
calibration data. Select `codebook_imatrix` to weight the fit with input
activation importance; that observer requires calibration data. Both observers
run the LUT-B fitting kernels in LLM Compressor and attach `weight_codebook`
and `weight_scale` to each module. CT owns the serialized format and the
encode/decode operations; it does not choose or fit codebooks.

For example, set `weight_observer: codebook_mse` or
`weight_observer: codebook_imatrix` on `QuantizationModifier` while using a
LUT-B preset. Scale fitting options belong in
`weight_observer_kwargs`; for example, `scale_fit_iterations: 0` disables the
multi-scale exponent refinement. The default is zero updates for one scale per
tile and one ±2 update for multiple scales.
