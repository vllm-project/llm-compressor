"""Quantize the Qwen4-35B-A3B text backbone and MTP decoder to dynamic FP8."""

import torch
from huggingface_hub import snapshot_download
from transformers import AutoProcessor, Qwen4MoeForConditionalGeneration

from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import QuantizationModifier
from llmcompressor.utils import load_context

MODEL_ID = "Qwen/Qwen4-35B-A3B"
REVISION = "849378c8db0d4537b7c6731738147378729d8920"
SAVE_DIR = "Qwen4-35B-A3B-FP8-Dynamic-MTP"

# MtpModel opens the checkpoint separately. Give both loaders the same revision.
checkpoint = snapshot_download(MODEL_ID, revision=REVISION)
# The release's reference processor uses tiktoken and xgrammar on Transformers 5.26.
processor = AutoProcessor.from_pretrained(checkpoint, trust_remote_code=True)
with load_context(Qwen4MoeForConditionalGeneration, load_mtp=True):
    model = Qwen4MoeForConditionalGeneration.from_pretrained(
        checkpoint,
        dtype=torch.bfloat16,
        device_map="auto_offload",
        offload_folder="qwen4_offload",
        use_kernels=False,
    )
assert hasattr(model, "mtp"), "This recipe requires Qwen4 MoE MTP loading support."

# Match the backbone in Transformers and vLLM, and the loaded and saved MTP names.
layer = (
    r"re:^(?:(?:model\.language_model|language_model\.model)\.layers\.\d+"
    r"|mtp\.layers\.\d+(?:\.mtp_block)?)\."
)
recipe = QuantizationModifier(
    scheme="FP8_DYNAMIC",
    targets=[
        layer + r"self_attn\.(?:q|k|v|o)_proj$",
        layer + r"mlp\.(?:experts\.\d+|shared_expert)\.(?:gate|up|down)_proj$",
    ],
)
oneshot(model=model, processor=processor, recipe=recipe, output_dir=SAVE_DIR)
