"""Check that flattened (packed) calibration matches unpacked calibration for MoNe.

Builds a tiny random Qwen4-MoE (3 Gated DeltaNet layers + 1 indexed sparse attention
layer, with hyper-connections, PLE n-gram embeddings and a short convolution),
then runs MoNe calibration through `oneshot` twice in fp32 with sdpa attention:

- reference: `batch_size=1`, one sample per batch, no truncation
- packed: `data_collator="flattening"`, with a small `gpu_memory_utilization` so that
  samples are packed into many token-budget batches

If sample boundaries reach every layer, the per-expert routing counts are identical and
saliencies agree to float rounding. Pass `--no-conv-patch` to see what happens without
the segment-aware convolution: transformers' fallback refuses packed `seq_idx` inputs.

usage: python validate_packing.py [--no-conv-patch]
"""

import json
import os
import subprocess
import sys
import tempfile

import torch

NUM_SAMPLES = 64
TOP_K = 4


def build_model(path: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.models.qwen4_moe.configuration_qwen4_moe import (
        Qwen4MoeTextConfig,
    )

    config = Qwen4MoeTextConfig(
        hidden_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        num_experts=16,
        num_experts_per_tok=TOP_K,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
        vocab_size=1000,
        eos_token_id=999,
        pad_token_id=998,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        layer_types=["linear_attention"] * 3 + ["full_attention"],
        hc_count=4,
        hc_lowrank=32,
        ngram_size=3,
        heads_per_ngram=2,
        ngram_vocab_size_base=1000,
        make_ngram_vocab_size_divisible_by=64,
        ple_embed_dim=64,
        ple_conv_kernel_size=4,
        ple_layer_ids=[2],
        # small enough that attention is sparse for most samples
        indexer_budget=32,
        indexer_compress_ratio=4,
        indexer_head_dim=32,
        indexer_kv_heads=1,
        indexer_n_heads=2,
        mtp_num_hidden_layers=0,
    )
    torch.manual_seed(0)
    AutoModelForCausalLM.from_config(config, dtype=torch.float32).save_pretrained(path)
    AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B").save_pretrained(path)


def calibrate(model_path: str, report_path: str, packed: bool, conv_patch: bool):
    if conv_patch:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import qwen4_packed_conv_patch  # noqa: F401

    from datasets import Dataset
    from transformers import AutoModelForCausalLM

    from llmcompressor import oneshot
    from llmcompressor.modifiers.pruning import MoNePruningModifier

    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=torch.float32, attn_implementation="sdpa"
    )
    generator = torch.Generator().manual_seed(1)
    lengths = torch.randint(16, 512, (NUM_SAMPLES,), generator=generator).tolist()
    dataset = Dataset.from_dict(
        {
            "input_ids": [
                torch.randint(0, 990, (n,), generator=generator).tolist()
                for n in lengths
            ]
        }
    )
    if packed:
        kwargs = dict(data_collator="flattening", gpu_memory_utilization=0.0003)
    else:
        kwargs = dict(data_collator="truncation", batch_size=1)

    oneshot(
        model=model,
        dataset=dataset,
        recipe=MoNePruningModifier(sparsity=0.25, report_path=report_path),
        num_calibration_samples=NUM_SAMPLES,
        moe_calibrate_all_experts=False,
        shuffle_calibration_samples=False,
        **kwargs,
    )
    with open(report_path) as file:
        report = json.load(file)
    report["num_tokens"] = sum(lengths)
    with open(report_path, "w") as file:
        json.dump(report, file)


def main():
    conv_patch = "--no-conv-patch" not in sys.argv
    work_dir = tempfile.mkdtemp(prefix="validate_packing_")
    model_path = os.path.join(work_dir, "tiny_qwen4_moe")
    build_model(model_path)

    # separate processes, so that each oneshot call starts from a fresh session
    reports = {}
    for name, packed in (("reference", False), ("packed", True)):
        reports[name] = os.path.join(work_dir, f"{name}.json")
        args = [model_path, reports[name], str(int(packed)), str(int(conv_patch))]
        subprocess.run(
            [sys.executable, __file__, "--calibrate", *args],
            check=True,
        )

    reference, packed = (json.load(open(reports[n])) for n in ("reference", "packed"))
    count_ref, count_packed = (torch.tensor(r["count"]) for r in (reference, packed))
    sal_ref, sal_packed = (torch.tensor(r["saliency"]) for r in (reference, packed))

    expected = reference["num_tokens"] * TOP_K
    assert (count_ref.sum(dim=1) == expected).all(), "reference lost tokens"
    assert (count_packed.sum(dim=1) == expected).all(), "packing lost tokens"
    mismatches = (count_ref != count_packed).sum().item()
    rel_diff = ((sal_ref - sal_packed).abs() / sal_ref.abs().clamp_min(1e-12)).max()
    print(f"routed tokens per layer: {expected} (reference and packed)")
    print(f"routing count mismatches: {mismatches}/{count_ref.numel()}")
    print(f"max relative saliency difference: {rel_diff.item():.2e}")
    if mismatches == 0 and rel_diff < 1e-4:
        print("PASS: packed calibration matches unpacked calibration")
    else:
        print("FAIL: packed samples are not isolated from each other")
        sys.exit(1)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--calibrate":
        model_path, report_path, packed, conv_patch = sys.argv[2:6]
        calibrate(model_path, report_path, packed == "1", conv_patch == "1")
    else:
        main()
