# LUT-B Qwen examples

These recipes use compressed-tensors' `LUTB_BLOCK32` preset to produce the
current vLLM LUT-B layout: one 3-bit codebook per 8×64 weight tile and E8M0
scales per output channel per 32 K values (`sub_block_structure: [1, 32]`).
The packed indices, E4M3 codebooks, and scales are saved as the standard
`weight_packed`, `weight_codebook`, and `weight_scale` tensors.

The CT `LUTB` preset remains available for the earlier single-scale-per-tile
format. Use `LUTB_BLOCK32` when producing checkpoints for vLLM's LUT-B MoE or
compressed-tensors linear support.

The block32 preset defaults to one scale-coordinate update: it searches scale
exponents within ±2, then refits codebooks with exact DP. The fit count is an
algorithm option on CT's `codebook_quantize` API, not serialized format
metadata. For example, pass `scale_fit_iterations=0` to
`codebook_quantize(weight, scheme.weights, scale_fit_iterations=0)` for a single
DP fit with initialized scales, or a larger value for more scale-search and DP
rounds.
