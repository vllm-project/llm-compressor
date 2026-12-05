# Mixture of Experts (MoE) Compression with MoNe Expert Pruning

## Algorithm

MoNe (Mixture of Novices) was introduced in
[arXiv:2507.00390](https://arxiv.org/abs/2507.00390).
Like REAP (see
[`examples/reap_expert_pruning`](../reap_expert_pruning)), it selects the
lowest-saliency experts per layer, but instead of pruning them, it
*collapses* them into constant "novice" vectors, leaving the router
untouched so the novices keep receiving their original routing weights.

Each expert `j` is scored with the fusion saliency

```
S_j = ||std_tokens(f_j)||_2 * E_tokens[g_j * 1(j in top-k)]
```

the product of the expert's output fluctuation (the L2 norm of the
per-dimension standard deviation of its output `f_j`) and its routing score
(the frequency-weighted mean router gate weight `g_j`, averaged over all
tokens and zero when `j` is not in the top-k). The lowest-saliency experts
per layer are collapsed: their mean output over the calibration tokens, an
unbiased estimator of each expert's contribution, becomes its constant
novice vector. Retained experts are left-shifted, and the router is kept at
its original width so novices continue to receive their routing weights.

## Usage

MoNe is useful for reducing the VRAM footprint of MoE models without
sacrificing model quality. As with any calibration-based method, excess
pruning degrades quality, and the calibration data should cover the domains
the collapsed model will be used for.

`MoNePruningModifier` runs during the sequential calibration pipeline:

```python
recipe = MoNePruningModifier(sparsity=0.25)
```

`sparsity` is the fraction of experts to collapse in every MoE layer.
Group-limited routers (`n_group > 1`, e.g. DeepSeek-V3) are not supported.

`MoNePruningModifier` supports report-only mode with `sparsity=0.0`, which
writes the per-expert `count` and `saliency` statistics to a `.json` report
(`report_path`) without touching the model, in the layout
`tools/plot_reap_report.py` reads, and data-parallel calibration.

Calibration runs with `moe_calibrate_all_experts=False` (each expert runs
only on the tokens routed to it) or `True` (every expert runs on every
token, as a quantizer combined with MoNe may need for its statistics).
Both execution paths produce the same statistics.

### Token masking

When the calibration data provides a `loss_mask` field and is loaded with
`use_loss_mask=True`, only tokens where the mask is nonzero contribute to
the fusion statistics -- e.g. only assistant responses, excluding user
prompts and role headers (see `mone_moonlight_16b_with_masking.py`).
Masked-out tokens still flow through the model; they are simply excluded
from the accumulated statistics, exactly like the masking applied to the
AWQ activation statistics, the GPTQ Hessian and the REAP saliency statistics.

A masked-out token adds nothing to `sum_gates`, `token_count`, `sum_output`,
`sum_sq_output` or `count`, so both terms of `S_j` are computed over the
kept tokens only. The mask must cover exactly the tokens of the batch a
MoE layer saw; anything else raises an error instead of misaligning the
statistics. A layer whose tokens are all masked out is skipped with a
`Failed to calibrate` warning and left uncollapsed. An expert the kept
tokens never routed has zero count: when it is collapsed anyway, its novice
is a zero vector (with a warning).

## Moonlight-16B example

`mone_moonlight_16b_with_masking.py` calibrates
[`moonshotai/Moonlight-16B-A3B-Instruct`](https://huggingface.co/moonshotai/Moonlight-16B-A3B-Instruct)
on the first 512 samples of `mlabonne/open-perfectblend` with token
masking, and collapses 25% of the experts in each MoE layer (64 -> 48
retained experts + 16 novices). `loss_mask` is 1 only on
assistant-response tokens, so the saliency statistics ignore user prompts
and role headers.
