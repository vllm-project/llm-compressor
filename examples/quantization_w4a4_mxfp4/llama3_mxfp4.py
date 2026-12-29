from compressed_tensors.offload import dispatch_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import QuantizationModifier
from llmcompressor.utils import load_context

MODEL_ID = "meta-llama/Meta-Llama-3-8B-Instruct"

# Load model.
with load_context():
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

# Configure the quantization algorithm and scheme.
# In this case, we:
#   * quantize the weights to fp4 with per group 32 via ptq
recipe = QuantizationModifier(targets="Linear", scheme="MXFP4", ignore=["lm_head"])

# Apply quantization.
SAVE_DIR = MODEL_ID.rstrip("/").split("/")[-1] + "-MXFP4"
oneshot(model=model, recipe=recipe, processor=tokenizer, output_dir=SAVE_DIR)

print("\n\n")
print("========== SAMPLE GENERATION ==============")
dispatch_model(model)
input_ids = tokenizer("Hello my name is", return_tensors="pt").input_ids.to(
    model.device
)
output = model.generate(input_ids, max_new_tokens=100)
print(tokenizer.decode(output[0]))
print("==========================================\n\n")
