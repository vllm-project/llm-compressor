# Compress Amazon-FMR/Ergo-bf16 to NVFP4 on the routed MoE experts only.
#
# Scheme:   NVFP4 (W4A4, fp4 weights per-group-16 + calibrated fp4 activations)
# Algorithm: GPTQ with the `nvfp4_expanded_imatrix` weight observer
# Targets:   routed experts only -- NOT the first-layer dense MLP, NOT the
#            per-layer shared experts, NOT the router/gate, NOT attention.
#
# Ergo is a ~1.1 TB MoE (256 experts, 8 active, 64 layers; layer 0 is dense).
# `ErgoForCausalLM` requires transformers >= 5.26. The routed experts are stored
# as fused 3D Parameters and are linearized to per-expert `nn.Linear` layers by
# `load_context` so each expert becomes individually targetable.
import os

from compressed_tensors.offload import dispatch_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import GPTQModifier
from llmcompressor.utils import load_context

MODEL_ID = "Amazon-FMR/Ergo-bf16"

# Large-model scratch space. Point HF cache and the offload folder at the big
# volume so the ~1.1 TB of weights and any disk spill do not fill /home.
SCRATCH = os.environ.get("ERGO_SCRATCH", "/data/kylesayrs/ergo")
OFFLOAD_FOLDER = os.path.join(SCRATCH, "offload_folder")
os.makedirs(OFFLOAD_FOLDER, exist_ok=True)

# Load model. `load_context` linearizes the fused 3D experts into per-expert
# `nn.Linear` layers (restored on save) and sets up offloaded loading.
with load_context(AutoModelForCausalLM):
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        device_map="auto_offload",
        offload_folder=OFFLOAD_FOLDER,
    )
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

# Configure the quantization algorithm and scheme.
#   * NVFP4: fp4 weights per group of 16, activations quantized to fp4 on the
#     fly against a calibrated global scale.
#   * GPTQ with the `nvfp4_expanded_imatrix` observer, which weights
#     quantization error by per-input-channel activation importance (E[x^2])
#     gathered during calibration and searches NVFP4 range expansions.
#
# `targets` matches ONLY the routed experts. After linearization these are named
# `model.layers.{N}.mlp.experts.{i}.{up_proj,down_proj}`. The regex
# `.*mlp\.experts\..*` deliberately does not match:
#   * the layer-0 dense MLP        (`model.layers.0.mlp.{up,down}_proj`)
#   * the per-layer shared experts (`...mlp.shared_experts.{up,down}_proj`)
#   * the router / gate            (`...mlp.gate.linear`)
# Everything outside the routed experts is listed in `ignore` to document intent
# and keep it in the original precision.
recipe = GPTQModifier(
    targets=[r"re:.*mlp\.experts\..*"],
    scheme="NVFP4",
    weight_observer="nvfp4_expanded_imatrix",
    ignore=[
        "lm_head",
        "re:.*embed_tokens.*",
        # first-layer dense MLP
        r"re:.*layers\.0\.mlp\.(up|down)_proj$",
        # shared experts (every token passes through them)
        r"re:.*shared_experts.*",
        # router / gate (quantizing it degrades routing)
        r"re:.*mlp\.gate.*",
        # attention stays in high precision
        r"re:.*self_attn.*",
        # norms
        r"re:.*norm.*",
    ],
)

# Apply quantization over the perfect-blend calibration set.
#   * 2048 calibration samples
#   * sample batching via `batch_size=8` with a padding collator so uneven
#     sequence lengths are padded (not truncated) within each batch
#   * `moe_calibrate_all_experts=True` (default) routes every token through
#     every expert so all 256 experts per layer get calibration statistics.
oneshot(
    model=model,
    dataset="perfectblend",
    splits="train[:4096]",
    recipe=recipe,
    max_seq_length=2048,
    num_calibration_samples=2048,
    batch_size=8,
    data_collator="padding",
    moe_calibrate_all_experts=True,
)

# Confirm generations of the quantized model look sane.
print("\n\n")
print("========== SAMPLE GENERATION ==============")
dispatch_model(model)
input_ids = tokenizer("Hello my name is", return_tensors="pt").input_ids.to(
    model.device
)
output = model.generate(input_ids, max_new_tokens=100)
print(tokenizer.decode(output[0]))
print("==========================================\n\n")

# Save to disk in compressed-tensors format on the big volume.
SAVE_DIR = os.path.join(SCRATCH, "Ergo-bf16-NVFP4-MoE-GPTQ")
model.save_pretrained(SAVE_DIR, save_compressed=True)
tokenizer.save_pretrained(SAVE_DIR)
print(f"Saved compressed checkpoint to {SAVE_DIR}")
