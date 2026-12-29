"""
NOTE: Models produced by this example will not be runnable in vLLM without
the following changes: https://github.com/vllm-project/vllm/pull/22486
"""

from compressed_tensors.offload import dispatch_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import QuantizationModifier
from llmcompressor.modifiers.transform import QuIPModifier
from llmcompressor.utils import load_context

# Select model and load it.
# NOTE: because the datafree pipeline is being used in this
# example, you can use additional GPUs to support larger models
MODEL_ID = "meta-llama/Llama-3.1-8B-Instruct"
with load_context():
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

# Configure the quantization algorithm to run.
#   * apply quip transforms to model in order to make quantization easier
#   * quantize the weights to 4 bit with a group size 128
#   * NOTE: if a model has activation shapes not divisble by 2^N, consider using
#           `random-hadamard` (random hadamard kernels will be added in the future)
#   * NOTE: output rotations (u) are not performant and do not increase accuracy,
#           so only input rotations (v) are used by default
recipe = [
    QuIPModifier(transform_block_size=128, transform_type="hadamard"),
    QuantizationModifier(targets="Linear", scheme="W4A16", ignore=["lm_head"]),
]

# Apply algorithms.
SAVE_DIR = MODEL_ID.split("/")[1] + "-quip-w4a16"
oneshot(
    model=model,
    recipe=recipe,
    pipeline="datafree",
    processor=tokenizer,
    output_dir=SAVE_DIR,
)

# Confirm generations of the quantized model look sane.
print("\n\n")
print("========== SAMPLE GENERATION ==============")
dispatch_model(model)
input_ids = tokenizer("Hello my name is", return_tensors="pt").input_ids.to(
    model.device
)
output = model.generate(input_ids, max_new_tokens=50)
print(tokenizer.decode(output[0]))
print("==========================================\n\n")
