# NOTE: to use a custom dataset, see examples/custom_dataset_example.py
#############################################################################
# Distributed W8A8 quantization example with activation observer sync.
# run this with `torchrun --nproc_per_node=2 llama3_8b_w8a8_distributed.py`
# or change nproc_per_node to your desired configuration
#############################################################################

import torch
from compressed_tensors.offload import dispatch_model, init_dist
from transformers import AutoModelForCausalLM, AutoTokenizer

from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import QuantizationModifier
from llmcompressor.utils import load_context

MODEL_ID = "meta-llama/Meta-Llama-3-8B-Instruct"

init_dist()
with load_context():
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, device_map="auto_offload")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)


# QuantizationModifier automatically detects torch.distributed and
# all-reduces activation observer statistics at layer boundaries
recipe = [
    QuantizationModifier(targets="Linear", scheme="W8A8", ignore=["lm_head"]),
]

oneshot(
    model=model,
    dataset="perfectblend",
    splits="train[:512]",
    recipe=recipe,
    max_seq_length=2048,
    num_calibration_samples=256,
)

# Confirm generations of the quantized model look sane.
print("\n\n")
print("========== SAMPLE GENERATION ==============")
dispatch_model(model)
sample = tokenizer("Hello my name is", return_tensors="pt")
sample = {key: value.to(model.device) for key, value in sample.items()}
output = model.generate(**sample, max_new_tokens=100)
print(tokenizer.decode(output[0]))
print("==========================================\n\n")

print("Saving...")
SAVE_DIR = (
    MODEL_ID.rstrip("/").split("/")[-1]
    + "-W8A8-DDP"
    + str(torch.distributed.get_world_size())
)
model.save_pretrained(SAVE_DIR, save_compressed=True)
tokenizer.save_pretrained(SAVE_DIR)

torch.distributed.destroy_process_group()
