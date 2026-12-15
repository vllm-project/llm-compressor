import math

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from llmcompressor.utils.dev import skip_weights_download

model_id = "Qwen/Qwen3-30B-A3B"

config = AutoConfig.from_pretrained(model_id)
original_num_layers = config.num_hidden_layers

# Reduce the number of layers, keeping at least one layer of every attention and
# mlp type found in the original model. Do NOT modify hidden dimensions such as
# `hidden_size`, `intermediate_size`, `moe_intermediate_size`, `head_dim`,
# `num_attention_heads`, or `num_key_value_heads`
config.num_hidden_layers = 2

# Reduce the number of experts. Keep `num_experts_per_tok` <= `num_experts`, and keep
# the number of experts divisible by any expert grouping (e.g. `n_group`)
config.num_experts = 16

# Truncate per-layer config fields so that they match the new number of layers.
# Check the config for other per-layer fields (e.g. `mlp_only_layers`,
# `first_k_dense_replace`, `full_attention_interval`) and update them so that
# every layer type is still represented
if getattr(config, "layer_types", None) is not None:
    config.layer_types = config.layer_types[: config.num_hidden_layers]
if getattr(config, "mlp_only_layers", None):
    config.mlp_only_layers = [
        idx for idx in config.mlp_only_layers if idx < config.num_hidden_layers
    ]

# Check if the model is multimodal.
# If so, change `AutoModelForCausalLM` to `...ForConditionalGeneration`
# and change `AutoTokenizer` to `AutoProcessor`
with skip_weights_download(AutoModelForCausalLM):
    model = AutoModelForCausalLM.from_pretrained(model_id, config=config, dtype="auto")
    tokenizer = AutoTokenizer.from_pretrained(model_id)

# Initialize weights
for m in model.modules():
    m._is_hf_initialized = False
model.init_weights()

# Fix initialization of weights which were not properly implemented by `init_weights`
with torch.no_grad():
    for name, param in model.named_parameters():
        if param.is_floating_point() and (not torch.isfinite(param).all() or param.abs().max() > 1e6):
            if "norm" in name.lower() and "weight" in name:
                param.fill_(1.0)
            elif "bias" in name:
                param.zero_()
            else:
                if param.ndim >= 2:
                    torch.nn.init.kaiming_uniform_(param, a=math.sqrt(5))
                else:
                    torch.nn.init.normal_(param, std=0.02)

num_parameters = model.num_parameters()
num_parameters_b = num_parameters / 1e9
print(f"Layers: {original_num_layers} -> {config.num_hidden_layers}")
print(f"Parameters: {num_parameters_b:.2f}B")

# the save path should reflect the number of parameters in the small model and must end
# with the `-small` suffix. For moe models, an estimate of the number of activated
# parameters should be included
save_path = f"Qwen3-{num_parameters_b:.1f}B-A{num_parameters_b / 4:.1f}B-small"
model.save_pretrained(save_path)
tokenizer.save_pretrained(save_path)
