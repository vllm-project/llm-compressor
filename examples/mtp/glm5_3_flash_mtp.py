"""Quantize the GLM-5.3-Flash text backbone and its MTP draft layer to dynamic FP8.

`FP8_DYNAMIC` needs no calibration data. GLM-5.3-Flash is a vision-language MoE
model, so it is loaded with its `Glm5NextForConditionalGeneration` class to keep
the vision tower.
"""

import torch
from transformers import AutoProcessor, Glm5NextForConditionalGeneration

from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import QuantizationModifier
from llmcompressor.utils import load_context

MODEL_ID = "zai-org/GLM-5.3-Flash"
SAVE_DIR = "GLM-5.3-Flash-FP8-Dynamic-MTP"

with load_context(Glm5NextForConditionalGeneration, load_mtp=True):
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = Glm5NextForConditionalGeneration.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16,
        device_map="auto_offload",
        offload_folder="glm5_3_flash_offload",
        use_kernels=False,
    )
assert hasattr(model, "mtp"), "This recipe requires GLM-5.3-Flash MTP loading support."

# The source sets top_p without enabling sampling; clear it before saving.
model.generation_config.top_p = None

# The draft layer is attached as `mtp.layers.0.mtp_block`, next to the backbone
# under `model.language_model.layers`. The ignore patterns below match both.
recipe = QuantizationModifier(
    scheme="FP8_DYNAMIC",
    targets=["Linear"],
    ignore=[
        r"re:.*visual.*",  # the vision tower stays in high precision
        "lm_head",
        r"re:.*embed_tokens$",
        r"re:.*mlp\.gate$",  # MoE router
        r"re:.*eh_proj$",  # MTP input projection, used unquantized by vLLM
        # Sensitive attention projections: the linear-attention projections, the
        # MLA projection that builds the BF16 decoding weights, and the indexer.
        r"re:.*self_attn\.(?:q_proj|k_proj|v_proj|b_proj|g_a_proj|g_b_proj)$",
        r"re:.*self_attn\.forget_gate\.(?:f_a_proj|f_b_proj)$",
        r"re:.*self_attn\.kv_b_proj$",
        # `weights_proj` sits directly under the indexer, or under a `selector`
        # module on newer Transformers versions.
        r"re:.*self_attn\.indexer\.(?:wk|(?:selector\.)?weights_proj)$",
    ],
)

oneshot(model=model, processor=processor, recipe=recipe, output_dir=SAVE_DIR)
