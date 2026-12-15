import tempfile

import torch
from compressed_tensors.compressors import ModelCompressor
from compressed_tensors.quantization import QuantizationArgs, QuantizationScheme
from transformers import AutoModelForCausalLM, AutoTokenizer, Mxfp4Config

from llmcompressor import oneshot
from llmcompressor.modeling.moe.linearize import linearize_moe, repack_moe
from llmcompressor.modifiers.quantization import QuantizationModifier

# Load the MXFP4 checkpoint dequantized to BF16.
model_id = "openai/gpt-oss-20b"
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    dtype=torch.bfloat16,
    quantization_config=Mxfp4Config(dequantize=True),
)
tokenizer = AutoTokenizer.from_pretrained(model_id)

# The weights are plain BF16 now: drop the MXFP4 weight renames recorded at
# load time, so they are not reversed when saving.
model._weight_conversions = []

# oneshot validates the config.json at `name_or_path`, which still describes
# MXFP4. Point it at a copy of the dequantized BF16 config.
config_dir = tempfile.mkdtemp()
model.config.save_pretrained(config_dir)
model.config._name_or_path = config_dir
model.name_or_path = config_dir

# Unfuse the 3D expert weights into per-expert nn.Linear modules, so the
# "Linear" target covers them.
linearize_moe(model)

# W4A8 scheme: 4-bit symmetric integer weights (group 64) + int8 dynamic
# per-token activations. The intermediate size 2880 is not divisible by 128,
# so group 64 is used instead of the W4A8 preset's 128.
scheme = QuantizationScheme(
    targets=["Linear"],
    weights=QuantizationArgs(
        num_bits=4,
        type="int",
        strategy="group",
        group_size=64,
        symmetric=True,
        observer="minmax",
    ),
    input_activations=QuantizationArgs(
        num_bits=8,
        type="int",
        strategy="token",
        symmetric=True,
        dynamic=True,
    ),
)

# Data-free round-to-nearest quantization. The MoE router stays in full
# precision.
recipe = QuantizationModifier(
    config_groups={"group_0": scheme},
    ignore=["lm_head", "re:.*router.*"],
)
oneshot(model=model, recipe=recipe)

# Compress the experts, then repack them into gpt-oss's fused 3D layout, which
# is what vLLM expects.
ModelCompressor.from_pretrained_model(model).compress_model(model)
repack_moe(model)

# Save to disk compressed.
SAVE_DIR = model_id.rstrip("/").split("/")[-1] + "-W4A8-G64"
model.save_pretrained(SAVE_DIR, save_compressed=True)
tokenizer.save_pretrained(SAVE_DIR)
