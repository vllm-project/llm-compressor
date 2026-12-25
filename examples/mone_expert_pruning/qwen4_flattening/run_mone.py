"""MoNe expert sparsity (sparsity from argv) on Qwen4-35B-A3B, using the flattening
collator and the planned token budget, capped for Qwen4's sdpa attention masks.

usage: run_mone.py <sparsity> [model] [processor] [name]
Saves the compressed model; no report is written.
"""

import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "qwen3_6_flattening"))
import hf_ct_experts_patch  # noqa: E402, F401  correct dequantization of quantized MoE experts
import qwen4_packed_conv_patch  # noqa: E402, F401  segment-aware convs for packed samples

# guard: real (non-meta) calls on packed inputs must receive sample boundaries.
# Gated DeltaNet layers need `cu_seq_lens_q`, n-gram embeddings need `seq_idx`
import transformers.models.qwen4_moe.modeling_qwen4_moe as _q4  # noqa: E402
from qwen4_cpu_ngram import detach_ngram_tables, restore_ngram_tables  # noqa: E402

_CALLS = {"linear_attn": 0, "ngram": 0}
_gdn_forward = _q4.Qwen4MoeTextGatedDeltaNet.forward
_ngram_forward = _q4.Qwen4MoeTextNGramEmbedding.forward


def _checked_gdn_forward(self, hidden_states, *args, **kwargs):
    if hidden_states.device.type != "meta":
        if kwargs.get("cu_seq_lens_q") is None or kwargs.get("seq_idx") is None:
            raise RuntimeError("Gated DeltaNet called without packed sample boundaries")
        _CALLS["linear_attn"] += 1
    return _gdn_forward(self, hidden_states, *args, **kwargs)


def _checked_ngram_forward(self, input_ids, *args, **kwargs):
    if input_ids.device.type != "meta":
        if kwargs.get("seq_idx") is None:
            raise RuntimeError("N-gram embedding called without seq_idx")
        _CALLS["ngram"] += 1
    return _ngram_forward(self, input_ids, *args, **kwargs)


_q4.Qwen4MoeTextGatedDeltaNet.forward = _checked_gdn_forward
_q4.Qwen4MoeTextNGramEmbedding.forward = _checked_ngram_forward

# Qwen4 only supports sdpa/eager attention, whose indexed attention masks and indexer
# scores take ~9 bytes per token^2 (22 GiB at 49,152 tokens), which memory planning
# does not account for. Override the planned token budget with one chosen from
# measured peak memory (55.6 GiB with 20 decoder layers per subgraph)
from llmcompressor.datasets.utils import TokenBudgetSampler  # noqa: E402

TOKENS_PER_BATCH = int(os.environ.get("TOKENS_PER_BATCH", 49_152))


def _set_token_budget(self, value):
    if value is not None and value != TOKENS_PER_BATCH:
        print(f"Overriding token budget of {value} with {TOKENS_PER_BATCH} tokens")
        value = TOKENS_PER_BATCH
    self.__dict__["_token_budget"] = value


TokenBudgetSampler.token_budget = property(
    lambda self: self.__dict__.get("_token_budget"), _set_token_budget
)

# compressed-tensors dequantizes into the dtype of the quantization scales, which are
# float32 in the quantized bases. Cast decompressed weights to the model dtype so
# linearized experts are not held as dense float32 weights
import torch  # noqa: E402
from compressed_tensors.quantization import QuantizationStatus  # noqa: E402

from llmcompressor.modeling.restructures.decompression import (  # noqa: E402
    DecompressionRestructure,
)

_decompress = DecompressionRestructure._decompress


def _decompress_to_bf16(module):
    compressed = (
        getattr(module, "quantization_status", None) == QuantizationStatus.COMPRESSED
    )
    _decompress(module)
    weight = getattr(module, "weight", None)
    if compressed and weight is not None and weight.dtype == torch.float32:
        module.weight = torch.nn.Parameter(
            weight.to(torch.bfloat16), requires_grad=weight.requires_grad
        )


DecompressionRestructure._decompress = staticmethod(_decompress_to_bf16)

from datasets import load_from_disk  # noqa: E402
from huggingface_hub import snapshot_download  # noqa: E402
from transformers import (  # noqa: E402
    AutoConfig,
    AutoTokenizer,
    Qwen4MoeForCausalLM,
    Qwen4MoeForConditionalGeneration,
)

from llmcompressor import oneshot  # noqa: E402
from llmcompressor.modifiers.pruning import MoNePruningModifier  # noqa: E402
from llmcompressor.utils import load_context  # noqa: E402

OUT_DIR = os.environ.get("WORK_DIR", "mone_qwen4")
SPARSITY = float(sys.argv[1])
MODEL_ID = sys.argv[2] if len(sys.argv) > 2 else "Qwen/Qwen4-35B-A3B"
PROCESSOR_ID = sys.argv[3] if len(sys.argv) > 3 else MODEL_ID
NAME = sys.argv[4] if len(sys.argv) > 4 else "Qwen4-35B-A3B"
# only the bf16 repo ships the `tokenizer-compat` serialization; all variants share it
TOKENIZER_ID = os.environ.get("TOKENIZER_ID", "Qwen/Qwen4-35B-A3B")
SAVE_DIR = f"{OUT_DIR}/{NAME}-MoNe-{round(SPARSITY * 100)}"

# multimodal checkpoints (`qwen4_moe`) vs text-only checkpoints (`qwen4_moe_text`)
model_type = AutoConfig.from_pretrained(MODEL_ID).model_type
model_cls = (
    Qwen4MoeForConditionalGeneration
    if model_type == "qwen4_moe"
    else Qwen4MoeForCausalLM
)
with load_context(model_cls):
    # the configs only set a dtype on `text_config`, so loading would default to fp32
    model = model_cls.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, attn_implementation="sdpa"
    )
# the 41 GB n-gram embedding table is only used for lookups: keep it on CPU
detach_ngram_tables(model, MODEL_ID)
# standard tokenizers serialization of Qwen4's remote-code tokenizer
tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_ID, subfolder="tokenizer-compat")
ds = load_from_disk(f"{OUT_DIR}/calib_mix")
if "NUM_SAMPLES" in os.environ:  # quick end-to-end checks
    ds = ds.select(range(int(os.environ["NUM_SAMPLES"])))

oneshot(
    model=model,
    processor=tokenizer,
    dataset=ds,
    # MTP layers are not run by calibration forward passes, so they are left unpruned
    recipe=MoNePruningModifier(sparsity=SPARSITY, ignore=["re:^mtp\\..*"]),
    data_collator="flattening",  # batch_size ignored; token budget planned from memory
    num_calibration_samples=len(ds),
    shuffle_calibration_samples=False,  # best-fit decreasing packing
    moe_calibrate_all_experts=False,
    # 20 of 40 decoder layers per subgraph: fewer, larger subgraphs calibrate faster
    sequential_targets_per_subgraph=int(os.environ.get("TARGETS_PER_SUBGRAPH", 20)),
)
print("linear attention calls with sample boundaries:", _CALLS["linear_attn"])
print("n-gram embedding calls with seq_idx:", _CALLS["ngram"])
restore_ngram_tables()
model.save_pretrained(SAVE_DIR, save_compressed=True)

# Qwen4's tokenizer and processor use remote code, so copy their files unchanged
# rather than re-serializing them
if os.path.isdir(PROCESSOR_ID):
    source = PROCESSOR_ID
else:
    source = snapshot_download(PROCESSOR_ID, ignore_patterns=["*.safetensors"])
skip = {"config.json", "model.safetensors.index.json", "README.md", ".gitattributes"}
for root, _, files in os.walk(source):
    for file in files:
        relative = os.path.relpath(os.path.join(root, file), source)
        # offline, snapshot_download returns the whole cached snapshot with weights
        if (
            relative in skip
            or relative.startswith(".")
            or file.endswith(".safetensors")
        ):
            continue
        target = os.path.join(SAVE_DIR, relative)
        if not os.path.exists(target):
            os.makedirs(os.path.dirname(target), exist_ok=True)
            shutil.copy(os.path.join(root, file), target)
print("DONE: saved to", SAVE_DIR)
