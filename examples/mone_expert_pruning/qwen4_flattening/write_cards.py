# ruff: noqa: E501
"""Write model cards for the finished Qwen4-35B-A3B MoNe checkpoints.

Token budgets and batch counts are read from the calibration logs in $WORK_DIR.
usage: COMMIT=<llm-compressor commit> SUFFIX=<MMDD> python write_cards.py
"""

import os
import re

WORK_DIR = os.environ.get("WORK_DIR", "mone_qwen4")
COMMIT = os.environ["COMMIT"]
SUFFIX = os.environ.get("SUFFIX", "1225")
DATE = os.environ.get("DATE", "2026-12-25")
BRANCH = "kylesayrs/qwen4-mone-flattening-example"
EXAMPLE = (
    f"https://github.com/vllm-project/llm-compressor/tree/{BRANCH}/"
    "examples/mone_expert_pruning/qwen4_flattening"
)

VARIANTS = {
    "bf16": {
        "name": "Qwen4-35B-A3B",
        "base": "Qwen/Qwen4-35B-A3B",
        "tags": "",
        "dir": "",
        "format": (
            "Weights are otherwise unmodified bf16; the vision encoder, shared experts, "
            "attention, PLE n-gram embeddings and MTP layer are unchanged."
        ),
    },
    "nvfp4": {
        "name": "Qwen4-35B-A3B-NVFP4",
        "base": "RedHatAI/Qwen4-35B-A3B-NVFP4",
        "tags": "- nvfp4\n",
        "dir": "repacked",
        "format": (
            "The retained experts keep their **original NVFP4 tensors from the base "
            "checkpoint, unchanged bit for bit**. Every other tensor (FP8 dense layers, the "
            "FP8 PLE n-gram embedding, shared experts, vision encoder and MTP layer) is "
            "copied unchanged from the base checkpoint, along with its quantization config."
        ),
    },
    "fp8": {
        "name": "Qwen4-35B-A3B-FP8",
        "base": "Qwen/Qwen4-35B-A3B-FP8",
        "tags": "- fp8\n",
        "dir": "repacked",
        "format": (
            "The base checkpoint uses transformers' native `fp8` format, so it was first "
            "converted losslessly to compressed-tensors (`weight_scale_inv` was renamed to "
            "`weight_scale`; the FP8 weights are unchanged). Its FP8 PLE n-gram embedding is "
            "described by a `ple_fp8_weights` config group, as in RedHatAI's Qwen4 "
            "checkpoints, with its per-tensor scale stored in float32. The retained experts "
            "keep their **original FP8 weights and 128x128 block scales, unchanged bit for "
            "bit**, and every other tensor (including the MTP layer) is copied unchanged."
        ),
    },
}

CARD = """---
base_model: {base}
library_name: transformers
tags:
- llm-compressor
- moe
- expert-pruning
- mone
- compressed-tensors
{tags}datasets:
- inference-optimization/RazorCal
- inference-optimization/qwen4-35b-a3b-swesmith-traces
---

# {name}-MoNe-{pct}-{suffix}

[{base}](https://huggingface.co/{base}) with **{pct}% MoNe expert sparsity**,
created on {date} with [LLM Compressor](https://github.com/vllm-project/llm-compressor).

In each of the 40 MoE layers, the {dropped} least salient of 256 routed experts are collapsed into
constant "novice" vectors (their mean output over the calibration tokens). **{kept} experts are retained
per layer.** The router keeps its original width, so novices still receive their routing weights.
Per-layer retained counts are recorded in `quantization_config.moe_sparsity_config` (`method: novice`).

{format}

## Method

`MoNePruningModifier(sparsity={sparsity})`. Expert saliency is
`S_j = ||std_tokens(f_j)||_2 * E_tokens[g_j * 1(j in top-k)]`, the product of expert `j`'s output
fluctuation and its mean routing score. Statistics were gathered with the sequential
pipeline (`moe_calibrate_all_experts=False`, so experts only saw tokens routed to them) in two subgraphs of
20 decoder layers each. Layers are pruned at the end of their subgraph, so the second subgraph was calibrated
on the outputs of the pruned first subgraph, while layers within a subgraph saw the outputs of unpruned
preceding layers.

## Calibration data

~4.72M tokens, 2,416 samples:

| Source | Samples | Tokens |
|---|---|---|
| [inference-optimization/RazorCal](https://huggingface.co/datasets/inference-optimization/RazorCal) (all samples; rendered with the Qwen4 chat template, tools included) | 2,048 | 2,218,318 |
| [inference-optimization/qwen4-35b-a3b-swesmith-traces](https://huggingface.co/datasets/inference-optimization/qwen4-35b-a3b-swesmith-traces) (last turn of each task, random subset, seed 0) | 368 | 2,501,424 |

RazorCal contains only 2.22M tokens in total, so all of it was used. The Qwen4 trace dataset has one row
per assistant turn, each repeating the conversation so far, so only the last turn of each task was used:
it contains the whole conversation the model saw. No `loss_mask` was applied: every token contributed to
the statistics. No sample was truncated (the longest is 32,744 tokens).

Samples were packed with the flattening data collator (`data_collator="flattening"`): whole samples were
concatenated into {batches} batches of at most {budget:,} tokens, with no padding or truncation. Calibration
ran 20 decoder layers per subgraph on an A100 80GB. The token budget was set from measured peak memory rather
than LLM Compressor's memory planner (which chose {planned:,} tokens), since the planner does not account for
the indexed attention masks that Qwen4's sdpa attention materializes.
Sequence boundaries were passed to the model through `position_ids`, `cu_seq_lens` and `seq_idx`:
indexed attention and Gated DeltaNet layers use `cu_seq_lens`, the PLE n-gram embeddings use `seq_idx`,
and the Gated DeltaNet and PLE short convolutions were patched to be segment-aware, so no sample saw
another.

## Reproduction

See the [example scripts]({example}) (`run_all.sh`). Created with LLM Compressor branch `{branch}`
(commit `{commit}`), the compressed-tensors branch `kylesayrs/compressed-forward-merge` and
transformers 5.27.1.

## Evaluation

Not yet evaluated.
"""


def read_log(tag: str, pct: int) -> dict:
    log = open(os.path.join(WORK_DIR, f"run_{tag}_mone{pct}.log")).read()
    planned = int(re.search(r"Overriding token budget of (\d+)", log)[1])
    batches, budget = re.search(
        r"into (\d+) batches of at most (\d+) tokens", log
    ).groups()
    return {"planned": planned, "batches": int(batches), "budget": int(budget)}


for tag, variant in VARIANTS.items():
    for pct, sparsity, dropped, kept in ((20, "0.20", 51, 205), (25, "0.25", 64, 192)):
        out = os.path.join(WORK_DIR, variant["dir"], f"{variant['name']}-MoNe-{pct}")
        if not os.path.exists(os.path.join(out, "model.safetensors.index.json")):
            print("skipping unfinished", out)
            continue
        card = CARD.format(
            pct=pct,
            sparsity=sparsity,
            dropped=dropped,
            kept=kept,
            suffix=SUFFIX,
            date=DATE,
            example=EXAMPLE,
            branch=BRANCH,
            commit=COMMIT,
            **variant,
            **read_log(tag, pct),
        )
        with open(os.path.join(out, "README.md"), "w") as file:
            file.write(card)
        print("wrote", out)
