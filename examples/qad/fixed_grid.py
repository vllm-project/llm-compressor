"""Distill a packed Qwen3 student on its original integer quantization grid."""

import argparse
import json
import shutil
from pathlib import Path

import torch
from compressed_tensors.compressors.pack_quantized.helpers import (
    pack_to_int32,
    unpack_from_int32,
)
from compressed_tensors.quantization import QuantizationScheme
from compressed_tensors.quantization.lifecycle.forward import dequantize, quantize
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, CompressedTensorsConfig


def weight_args(source):
    config = json.loads((source / "config.json").read_text())["quantization_config"]
    groups = config["config_groups"]
    if len(groups) != 1 or config["format"] != "pack-quantized":
        raise ValueError("Expected one pack-quantized group")
    scheme = QuantizationScheme.model_validate(next(iter(groups.values())))
    args = scheme.weights
    if not (
        args is not None
        and args.type == "int"
        and args.symmetric
        and not args.dynamic
        and scheme.input_activations is None
        and scheme.output_activations is None
        and (
            (args.num_bits == 4 and args.strategy == "group" and args.group_size == 128)
            or (args.num_bits == 8 and args.strategy == "channel")
        )
    ):
        raise ValueError("Expected symmetric group-128 W4A16 or channel-wise W8A16")
    return args


def load_model(path, device, *, packed=False):
    options = (
        {"quantization_config": CompressedTensorsConfig(dequantize=True)}
        if packed
        else {}
    )
    model, info = AutoModelForCausalLM.from_pretrained(
        path,
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="eager",
        device_map={"": device},
        output_loading_info=True,
        **options,
    )
    if any(
        info.get(k)
        for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
    ):
        raise ValueError(f"Incomplete checkpoint load: {info}")
    return model.eval().requires_grad_(False)


class FixedGridLinear(nn.Module):
    """Keep the scale fixed and optimize a floating-point copy of the weight."""

    def __init__(self, linear, scale, args, codes):
        super().__init__()
        self.args = args
        self.register_buffer("scale", scale)
        self.bias = linear.bias
        self.shadow = nn.Parameter(
            dequantize(codes, scale, args=args, dtype=torch.float32)
        )

    @torch.no_grad()
    def codes(self):
        return quantize(self.shadow, self.scale, None, self.args, dtype=torch.int8)

    def forward(self, x):
        decoded = dequantize(self.codes(), self.scale, args=self.args)
        # Straight-through gradient with the exact dequantized forward value.
        weight = decoded + (self.shadow - self.shadow.detach())
        return F.linear(x, weight.to(x.dtype), self.bias)


def prepare_student(source, device):
    args = weight_args(source)
    tensors = load_file(source / "model.safetensors")
    student = load_model(source, device, packed=True)
    layers = {}
    for key, packed in tensors.items():
        if not key.endswith(".weight_packed"):
            continue
        name = key.removesuffix(".weight_packed")
        linear = student.get_submodule(name)
        if type(linear) is not nn.Linear or any(
            f"{name}.{field}" in tensors
            for field in ("weight_zero_point", "weight_global_scale", "weight_g_idx")
        ):
            raise ValueError(f"Unsupported packed layout for {name}")
        scale = tensors[f"{name}.weight_scale"].to(device)
        codes = unpack_from_int32(packed.to(device), args.num_bits, linear.weight.shape)
        layer = FixedGridLinear(linear, scale, args, codes)
        if not torch.equal(layer.codes(), codes) or not torch.equal(
            dequantize(codes, scale, args=args), linear.weight
        ):
            raise ValueError(
                f"Cannot reproduce the original codes and weights for {name}"
            )
        student.set_submodule(name, layer)
        layers[key] = layer
    if not layers:
        raise ValueError("No packed linear weights found")
    return student, layers


def log_probs(model, ids):
    logits = model(ids, use_cache=False).logits[:, :-1].float()
    return logits.flatten(0, 1).log_softmax(-1)


def train_step(teacher, student, ids, optimizer):
    optimizer.zero_grad(set_to_none=True)
    with torch.no_grad():
        target = log_probs(teacher, ids)
    loss = F.kl_div(
        log_probs(student, ids), target, log_target=True, reduction="batchmean"
    )
    if not torch.isfinite(loss):
        raise FloatingPointError("Non-finite distillation loss")
    loss.backward()
    optimizer.step()
    return loss.item()


@torch.no_grad()
def export(source, output, layers):
    tensors = load_file(source / "model.safetensors")
    for key, layer in layers.items():
        if not torch.isfinite(layer.shadow).all():
            raise FloatingPointError(f"Non-finite weight for {key}")
        tensors[key] = pack_to_int32(layer.codes().cpu(), layer.args.num_bits)
    output.mkdir(parents=True, exist_ok=False)
    for path in source.iterdir():
        if path.name in {
            "config.json",
            "generation_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "vocab.json",
            "added_tokens.json",
            "merges.txt",
            "chat_template.jinja",
        }:
            shutil.copy2(path, output)
    save_file(tensors, output / "model.safetensors", metadata={"format": "pt"})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("teacher", "student", "text", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    opts = parser.parse_args(argv)
    if opts.output.exists():
        parser.error("Choose a new output directory")
    teacher = load_model(opts.teacher, opts.device)
    tokenizer = AutoTokenizer.from_pretrained(opts.teacher, local_files_only=True)
    student, layers = prepare_student(opts.student, opts.device)
    optimizer = torch.optim.AdamW(
        [layer.shadow for layer in layers.values()], lr=opts.lr, weight_decay=0
    )
    steps = 0
    with opts.text.open(encoding="utf-8") as lines:
        for line in lines:
            if not line.strip():
                continue
            ids = tokenizer(
                line.strip(), truncation=True, max_length=256, return_tensors="pt"
            ).input_ids
            if ids.shape[1] < 2:
                continue
            loss = train_step(teacher, student, ids.to(opts.device), optimizer)
            steps += 1
            print(f"step={steps} KL={loss:.6f}")
    if not steps:
        parser.error("Provide at least one line with two or more tokens")
    export(opts.student, opts.output, layers)


if __name__ == "__main__":
    main()
