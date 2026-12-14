# Compress Amazon-FMR/Ergo-bf16 to NVFP4 on the routed MoE experts only.
#
# Scheme:   NVFP4 (W4A4, fp4 weights per-group-16 + calibrated fp4 activations)
#           for the routed experts, FP8_BLOCK for the shared experts and the
#           attention linear layers.
# Algorithm: GPTQ with the `nvfp4_expanded_imatrix` weight observer
# Targets:   routed experts -> NVFP4 via GPTQ; shared experts + attention
#            (qkv_proj/o_proj) -> FP8_BLOCK via RTN
#
# Ergo is a ~1.1T-parameter MoE (256 experts, 8 active, 64 layers; layer 0 is
# dense). `ErgoForCausalLM` requires transformers >= 5.26. The routed experts
# are stored as fused 3D Parameters and are linearized to per-expert
# `nn.Linear` layers by `load_context` so each expert becomes individually
# targetable.
#
# DDP: run with torchrun, one process per GPU:
#   chg run --gpus 8 -- torchrun --standalone --nproc_per_node=8 \
#       examples/quantization_w4a4_fp4/ergo_nvfp4_moe_gptq_example.py
# Each rank calibrates on a disjoint shard of the dataset; observer statistics
# are all-reduced across ranks. The full model is NOT replicated: rank 0 loads
# from the hub and every rank shares the same disk-offload folder (weights are
# read from disk as needed), so per-rank GPU memory stays small.
import os

import torch.distributed as dist
from compressed_tensors.offload import init_dist
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.ergo import modeling_ergo

from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import GPTQModifier, QuantizationModifier
from llmcompressor.utils import load_context

# ERGO_MODEL_ID allows smoke testing with a small variant, for example
# `inference-optimization/Ergo-9B-A7B-small`
MODEL_ID = os.environ.get("ERGO_MODEL_ID", "Amazon-FMR/Ergo-bf16")


# ErgoMoE.forward's experts call is glued to `.view(*orig_shape)` on one
# statement, which trips llm-compressor's FX tracer (starred args are wrapped
# into opaque functions). The experts become invisible to the sequential
# pipeline and are kept as persistent modules, OOMing the GPUs. Rebind an
# identical forward with the experts call in its own statement. Numerically
# identical; load-time only (no code is saved in the checkpoint).
# NOTE: this must be named `forward` — the sequential pipeline's FX autowrapper
# recompiles patched forwards from source and looks up `forward` by name.
def forward(self, hidden_states):
    residuals = hidden_states
    orig_shape = hidden_states.shape
    _, topk_weights, topk_indices = self.gate(hidden_states)
    hidden_states = hidden_states.view(-1, hidden_states.shape[-1])
    hidden_states = self.experts(hidden_states, topk_indices, topk_weights)
    hidden_states = hidden_states.view(orig_shape)
    hidden_states = hidden_states + self.shared_experts(residuals)
    return hidden_states


modeling_ergo.ErgoMoE.forward = forward

# Directories must live on a large volume. The offload folder keeps the full
# ~2.2 TB of weights on disk; the save directory receives the compressed
# checkpoint.
HUB_DIR = os.environ.get("ERGO_HUB_DIR", "/scratch/kylesayrs/hub")
OFFLOAD_FOLDER = os.environ.get(
    "ERGO_OFFLOAD_DIR", os.path.join(HUB_DIR, "ergo-nvfp4-moe-gptq-offload")
)
os.makedirs(OFFLOAD_FOLDER, exist_ok=True)

# DDP init must happen before loading so that non-source ranks construct the
# model on the meta device and share rank 0's disk-offload folder.
init_dist()
rank = dist.get_rank() if dist.is_initialized() else 0
world_size = dist.get_world_size() if dist.is_initialized() else 1

# Load model. `load_context` linearizes the fused 3D experts into per-expert
# `nn.Linear` layers (restored on save) and sets up offloaded loading.
# `device_map="disk"` loads the WHOLE model onto disk (via an empty
# `max_memory`); nothing is placed on the CPU or GPU up front.
with load_context(AutoModelForCausalLM):
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        device_map="disk",
        offload_folder=OFFLOAD_FOLDER,
    )
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

# Configure the quantization algorithms and schemes.
#   * NVFP4: fp4 weights per group of 16, activations quantized to fp4 on the
#     fly against a calibrated global scale.
#   * GPTQ with the `nvfp4_expanded_imatrix` observer, which weights
#     quantization error by per-input-channel activation importance (E[x^2])
#     gathered during calibration and searches NVFP4 range expansions.
#   * FP8_BLOCK (via RTN, no calibration required) for the shared experts and
#     the attention linear layers: fp8 weights in 128x128 blocks, dynamic fp8
#     activations in groups of 128.
#
# The GPTQ `targets` regex matches ONLY the routed experts. After linearization
# these are named `model.layers.{N}.mlp.experts.{i}.{up_proj,down_proj}`. The
# regex `.*mlp\.experts\..*` deliberately does not match:
#   * the layer-0 dense MLP        (`model.layers.0.mlp.{up,down}_proj`)
#   * the per-layer shared experts (`...mlp.shared_experts.{up,down}_proj`)
#   * the router / gate            (`...mlp.gate.linear`)
#   * attention                    (`...self_attn.{qkv_proj,o_proj}`)
# Everything outside the routed experts is listed in `ignore` to document
# intent and keep it out of the NVFP4 pass. The shared experts and attention
# linears are quantized to FP8_BLOCK by the second modifier instead.
recipe = [
    GPTQModifier(
        targets=[r"re:.*mlp\.experts\..*"],
        scheme="NVFP4",
        weight_observer="nvfp4_expanded_imatrix",
        ignore=[
            "lm_head",
            "re:.*embed_tokens.*",
            # first-layer dense MLP
            r"re:.*layers\.0\.mlp\.(up|down)_proj$",
            # shared experts -> FP8_BLOCK (second modifier)
            r"re:.*shared_experts.*",
            # router / gate (quantizing it degrades routing)
            r"re:.*mlp\.gate.*",
            # attention -> FP8_BLOCK (second modifier)
            r"re:.*self_attn.*",
            # norms
            r"re:.*norm.*",
        ],
    ),
    QuantizationModifier(
        # shared experts (every token passes through them) and the attention
        # linear layers (qkv_proj, o_proj)
        targets=[
            r"re:.*shared_experts\.(up_proj|down_proj)$",
            r"re:.*self_attn\.(qkv_proj|o_proj)$",
        ],
        scheme="FP8_BLOCK",
    ),
]

# Apply quantization over the perfect-blend calibration set.
#   * 2048 calibration samples. With DDP, each rank calibrates on a disjoint,
#     length-balanced shard (2048 / 8 ranks = 256 samples = 8 batches per rank);
#     observer statistics and Hessians are reduced across ranks.
#   * `batch_size=32` with a padding collator. Samples are sorted by length
#     (`shuffle_calibration_samples=False`), so batches contain little padding.
#     Calibration is compute bound, so larger batches do not speed it up and
#     only raise peak memory.
#   * `propagate_error=False`: each sequential subgraph consumes the
#     unquantized activations
#   * `moe_calibrate_all_experts=True` routes every token through every expert
#     so all 256 experts per layer get calibration statistics.
#   * `sequential_offload_device="cuda"`: activations cached between subgraphs
#     (~7.5 GB per batch, ~60 GB per rank) stay on the GPU. Offloading them to
#     the CPU makes calibration bound by host transfers (~5x slower).
#   * `sequential_targets` splits calibration into attention, shared-expert,
#     and per-expert targets instead of whole decoder layers: a decoder layer
#     holds ~34 GB of experts plus 512 GPTQ Hessians (~85 GB fp32).
#     `sequential_targets_per_subgraph=48` packs 48 targets (~0.8 GB of weights
#     and fp64 Hessians each) per subgraph, about five subgraphs per MoE layer.
#     This keeps peak memory near 120 GB of 141 GB per H200 while giving every
#     rank 12 GPTQ problems per subgraph. One target per subgraph instead
#     serializes GPTQ onto 2 ranks and pays per-subgraph overheads ~16k times.
#     Do not use "auto", which overestimates how many targets fit.
#     (Norms, the router, residual gates and embeddings stay on the GPU as
#     persistent modules.)
oneshot(
    model=model,
    dataset="perfectblend",
    # run both modifiers in one sequential pass. The default independent pipeline
    # gives the FP8_BLOCK modifier a data-free pass, which onloads the whole
    # (~2.2 TB) model onto the GPU at once
    pipeline="sequential",
    splits="train[:4096]",
    recipe=recipe,
    max_seq_length=2048,
    num_calibration_samples=2048,
    batch_size=32,
    data_collator="padding",
    shuffle_calibration_samples=False,
    propagate_error=False,
    sequential_offload_device="cuda",
    moe_calibrate_all_experts=True,
    sequential_targets=[
        "ErgoAttention",
        "ErgoSharedExpert",
        "ErgoMLP",
        "ExpertMLPWithoutGate",
        "ExpertMLPWithGate",
    ],
    sequential_targets_per_subgraph=48,
)

# Sample generation is intentionally omitted: the model is disk-offloaded
# (~2.2 TB), so onloading it for generation is infeasible even across 6 GPUs.
# Proceed straight to saving the compressed checkpoint.

# Save to disk in compressed-tensors format on the big volume. Every rank must
# call save_pretrained: compression is distributed across ranks, and only the
# source rank writes files.
SAVE_DIR = os.environ.get(
    "ERGO_SAVE_DIR",
    os.path.join(HUB_DIR, f"Ergo-bf16-NVFP4-MoE-GPTQ-FP8BLOCK-DDP{world_size}"),
)
model.save_pretrained(SAVE_DIR, save_compressed=True)
if rank == 0:
    tokenizer.save_pretrained(SAVE_DIR)
    print(f"Saved compressed checkpoint to {SAVE_DIR}")

if dist.is_initialized():
    dist.destroy_process_group()
