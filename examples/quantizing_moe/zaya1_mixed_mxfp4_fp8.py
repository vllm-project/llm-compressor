# NOTE: to use a custom dataset, see examples/custom_dataset_example.py
import torch
from compressed_tensors.quantization.quant_scheme import (
    FP8_BLOCK,
    MXFP4xFP8,
    QuantizationScheme,
)
from transformers import AutoTokenizer

from llmcompressor import oneshot
from llmcompressor.modeling.zaya import ZayaForCausalLM
from llmcompressor.modifiers.quantization import GPTQModifier
from llmcompressor.utils import load_context

# Select model and load it.
# ZAYA1 is a hybrid MoE decoder whose modeling ships inside llmcompressor as a
# Custom Modeling Package (see src/llmcompressor/modeling/zaya), so it must be
# loaded explicitly rather than through AutoModelForCausalLM. load_context
# linearizes the fused 3D top-1 experts into per-expert Linear layers so that
# each expert can be calibrated and quantized independently.
MODEL_ID = "Zyphra-staging/Zaya1.5-8B-Diffusion-Final"

with load_context(ZayaForCausalLM):
    model = ZayaForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, device_map="auto"
    )
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

# Configure the quantization recipe to run, applying GPTQ to two module groups:
#   * attention: the CCA q/k/v projections and o_proj quantize to FP8 with
#     128x128 block weight scales
#   * experts: the MoE expert gate/up/down projections quantize to MXFP4,
#     with dynamic FP8 activations
# The top-1 router (`mlp.gate.*`) and the tied `lm_head` stay in BF16, as
# quantizing them degrades routing and generation quality.
recipe = GPTQModifier(
    config_groups={
        "attention": QuantizationScheme(
            targets=[
                r"re:.*self_attn\.qkv_proj\.(q_proj|k_proj|v_proj_current|v_proj_delayed)$",
                r"re:.*self_attn\.o_proj$",
            ],
            **FP8_BLOCK,
        ),
        "experts": QuantizationScheme(
            targets=[r"re:.*mlp\.experts\..*(gate|up|down)_proj$"],
            **MXFP4xFP8,
        ),
    },
    ignore=["lm_head", r"re:.*mlp\.gate\..*$"],
)

# Apply algorithms.
# sequential_targets quantizes one hybrid layer at a time (attention + 16
# experts), bounding GPTQ Hessian memory to a single layer.
oneshot(
    model=model,
    processor=tokenizer,
    dataset="perfectblend",
    splits="train[:2048]",
    recipe=recipe,
    max_seq_length=2048,
    num_calibration_samples=2048,
    batch_size=1,
    sequential_targets=["ZayaDecoderLayer"],
)

# Save to disk in compressed-tensors format.
SAVE_DIR = MODEL_ID.rstrip("/").split("/")[-1] + "-MXFP4-FP8"
model.save_pretrained(SAVE_DIR)
tokenizer.save_pretrained(SAVE_DIR)
