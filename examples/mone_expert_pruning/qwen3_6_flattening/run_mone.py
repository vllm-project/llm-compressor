"""MoNe expert sparsity (sparsity from argv) on Qwen3.6-35B-A3B, using the flattening
collator and the planned token budget.

Saves the compressed model; no report is written.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hf_ct_experts_patch  # noqa: F401  correct dequantization of quantized MoE experts at load
import packed_conv_patch  # noqa: F401  segment-aware causal conv for packed GatedDeltaNet

# guard: every real Gated DeltaNet call on packed inputs must receive sample boundaries
import transformers.models.qwen3_5_moe.modeling_qwen3_5_moe as _q35

_GDN_CALLS = {"with_cu_seq_lens": 0}
_gdn_forward = _q35.Qwen3_5MoeGatedDeltaNet.forward


def _checked_gdn_forward(self, hidden_states, *args, **kwargs):
    if hidden_states.device.type != "meta":
        if kwargs.get("cu_seq_lens_q") is None:
            raise RuntimeError(
                "Gated DeltaNet called without cu_seq_lens_q on packed inputs"
            )
        _GDN_CALLS["with_cu_seq_lens"] += 1
    return _gdn_forward(self, hidden_states, *args, **kwargs)


_q35.Qwen3_5MoeGatedDeltaNet.forward = _checked_gdn_forward

from datasets import load_from_disk  # noqa: E402
from transformers import (  # noqa: E402
    AutoProcessor,
    AutoTokenizer,
    Qwen3_5MoeForConditionalGeneration,
)

from llmcompressor import oneshot  # noqa: E402
from llmcompressor.modifiers.pruning import MoNePruningModifier  # noqa: E402
from llmcompressor.utils import load_context  # noqa: E402

OUT_DIR = os.environ.get("WORK_DIR", "mone_qwen36")
SPARSITY = float(sys.argv[1])
MODEL_ID = (
    sys.argv[2] if len(sys.argv) > 2 else "Qwen/Qwen3.6-35B-A3B"
)  # checkpoint to load
PROCESSOR_ID = (
    sys.argv[3] if len(sys.argv) > 3 else MODEL_ID
)  # tokenizer/processor source
NAME = sys.argv[4] if len(sys.argv) > 4 else "Qwen3.6-35B-A3B"
SAVE_DIR = f"{OUT_DIR}/{NAME}-MoNe-{round(SPARSITY * 100)}"

with load_context(Qwen3_5MoeForConditionalGeneration):
    model = Qwen3_5MoeForConditionalGeneration.from_pretrained(
        MODEL_ID, attn_implementation="kernels-community/flash-attn2"
    )
tokenizer = AutoTokenizer.from_pretrained(PROCESSOR_ID)
ds = load_from_disk(f"{OUT_DIR}/calib_mix")

recipe = MoNePruningModifier(sparsity=SPARSITY)

oneshot(
    model=model,
    processor=tokenizer,
    dataset=ds,
    recipe=recipe,
    data_collator="flattening",  # batch_size ignored; token budget planned from memory
    num_calibration_samples=len(ds),
    shuffle_calibration_samples=False,  # best-fit decreasing packing
    moe_calibrate_all_experts=False,
)
print("GDN calls with cu_seq_lens:", _GDN_CALLS["with_cu_seq_lens"])
model.save_pretrained(SAVE_DIR, save_compressed=True)
AutoProcessor.from_pretrained(PROCESSOR_ID).save_pretrained(SAVE_DIR)
print("DONE: saved to", SAVE_DIR)
