# LUT-B Qwen quantization examples

These scripts compare RTN, ordinary GPTQ, and delayed-codebook GPTQ for the
Qwen3-30B-A3B expert-only and attention-plus-experts scopes, and the Qwen3.8-27B
attention-plus-MLP scope. The GPTQ examples use the `perfectblend` calibration
split.

Delayed GPTQ waits until a column tile is first reached to fit that tile's
E8M0 range and E4M3 codebook. When activation ordering is enabled, it ranks
column `j` with

```text
score[j] = (1 - lambda) * activation[j]
           + lambda * mean_activation[original_tile(j)]
```

`lambda=0` is ordinary activation ordering; `lambda=1` orders by each tile's
mean activation. The delayed examples default to `lambda=0.001`. Set
`LUTB_GROUP_ACTIVATION_WEIGHT` to try another value and
`LUTB_FIRST_TOUCH_STATS=/path/to/stats.jsonl` to record when each tile's
qparams are first selected, plus the normalized activation-rank metric.

For example:

```bash
LUTB_GROUP_ACTIVATION_WEIGHT=0.5 \
LUTB_FIRST_TOUCH_STATS=/tmp/lutb-first-touch.jsonl \
python examples/quantization_lutb/qwen3_30b_a3b_moe_gptq_delayed.py
```
