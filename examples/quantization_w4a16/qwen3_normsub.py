# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Offline GPTQ W4A16 + NormSub on a dense Qwen3 model, before packing."""

import argparse
import gc
import math
from copy import deepcopy
from itertools import cycle
from pathlib import Path

import torch
import torch.nn.functional as F
from compressed_tensors.offload import remove_dispatch
from compressed_tensors.quantization import QuantizationStatus
from loguru import logger
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer

from llmcompressor import create_session, oneshot
from llmcompressor.modifiers.gptq import GPTQModifier
from llmcompressor.utils.dev import get_main_device
from llmcompressor.utils.helpers import DisableQuantization


def _scales(model):
    """Only the residual stream and final RMSNorm, not Q/K normalization."""
    scales = {"model.norm.weight": model.model.norm.weight}
    for i, layer in enumerate(model.model.layers):
        for name in ("input_layernorm", "post_attention_layernorm"):
            scales[f"model.layers.{i}.{name}.weight"] = getattr(layer, name).weight
    return scales


def _fit(student, teacher, batches, steps, lr):
    """Fit private FP32 copies; leave the actual student untouched until commit."""
    scales = _scales(student)
    masters = {
        key: value.detach().to(torch.float32, copy=True).requires_grad_()
        for key, value in scales.items()
    }
    optimizer = torch.optim.AdamW(masters.values(), lr=lr, weight_decay=0.0)

    # GPTQ has already written dequantized W4 values into the dense weights.
    # Avoid a second fake quantization. No activation or KV quantization here.
    with DisableQuantization(student), torch.enable_grad():
        for step in range(steps):
            ids = next(batches).to(student.device)
            with torch.no_grad():
                target = teacher(ids, use_cache=False).logits[:, :-1].float()
                target = target.softmax(dim=-1)

            optimizer.zero_grad(set_to_none=True)
            logits = (
                torch.func.functional_call(
                    student,
                    {key: value.to(scales[key]) for key, value in masters.items()},
                    (ids,),
                    {"use_cache": False},
                )
                .logits[:, :-1]
                .float()
            )
            labels = ids[:, 1:]
            ce = F.cross_entropy(logits.flatten(0, 1), labels.flatten())
            kl = F.kl_div(logits.log_softmax(-1), target, reduction="sum")
            loss = ce + kl / labels.numel()
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at step {step + 1}")
            if step == 0 or (step + 1) % 20 == 0 or step + 1 == steps:
                logger.info(
                    "NormSub step {}/{}: loss={:.5f}", step + 1, steps, loss.item()
                )
            loss.backward()
            del logits, target
            if any(value.grad is None for value in masters.values()):
                raise RuntimeError("Missing gradient for a normalization scale")
            torch.nn.utils.clip_grad_norm_(
                masters.values(), max_norm=1.0, error_if_nonfinite=True
            )
            optimizer.step()

    result = {k: v.detach().to(scales[k]) for k, v in masters.items()}
    if not torch.stack([v.isfinite().all() for v in result.values()]).all():
        raise FloatingPointError("Non-finite normalization scale")
    return result


@torch.no_grad()
def _transfer(model, values):
    scales = _scales(model)
    if scales.keys() != values.keys() or any(
        scales[k].shape != v.shape for k, v in values.items()
    ):
        raise ValueError("Incompatible Qwen3 normalization scales")
    for name, scale in scales.items():
        scale.copy_(values[name])


def _gptq(student, tokenizer, tokens, device):
    oneshot(
        model=student,
        processor=tokenizer,
        dataset=DataLoader([{"input_ids": ids} for ids in tokens], batch_size=None),
        recipe=GPTQModifier(targets="Linear", scheme="W4A16", ignore=["lm_head"]),
        layerwise_compression=False,
        num_calibration_samples=len(tokens),
        sequential_targets=["Qwen3DecoderLayer"],
    )
    # Full-sequence gradients need a resident model, not sequential offload.
    remove_dispatch(student, onload_tensors=True)
    student.to(device).eval().requires_grad_(False)
    for name, module in student.model.layers.named_modules():
        if isinstance(module, torch.nn.Linear) and (
            getattr(module, "quantization_status", None) != QuantizationStatus.FROZEN
            or not module.weight.is_floating_point()
            or module.quantization_scheme.weights.num_bits != 4
        ):
            raise RuntimeError(f"Expected unpacked GPTQ W4 weights at {name}")
    return student


def quantize(teacher, tokenizer, tokens, mode="post", steps=200, lr=5e-4):
    """Run W4A16 GPTQ and optional scale calibration on one device."""
    if teacher.config.model_type != "qwen3" or getattr(
        teacher.config, "quantization_config", None
    ):
        raise ValueError("Expected an unquantized dense Qwen3 model")
    if mode not in ("baseline", "pre", "post", "full"):
        raise ValueError(f"Unknown mode: {mode}")
    if steps < 1 or not math.isfinite(lr) or lr <= 0:
        raise ValueError("steps and lr must be positive and finite")
    if not tokens or any(
        ids.ndim != 2
        or ids.shape[0] != 1
        or ids.shape[1] < 2
        or ids.dtype != torch.long
        for ids in tokens
    ):
        raise ValueError("Use unpadded LongTensor rows of shape [1, length >= 2]")

    batches = cycle(tokens)
    device = get_main_device()
    teacher.eval()
    pre = None
    if mode in ("pre", "full"):
        # Keep the proxy out of the target recipe and release it before new PTQ.
        with create_session():
            logger.info("NormSub Pre: building a temporary GPTQ proxy")
            proxy = _gptq(deepcopy(teacher), tokenizer, tokens, device)
            pre = _fit(proxy, teacher.to(device), batches, steps, lr)
            del proxy
        # Collect reference cycles from the proxy's patched model methods.
        gc.collect()

    # Only normalization scales cross the PTQ boundary.
    logger.info("Running target GPTQ W4A16")
    student = deepcopy(teacher.cpu())
    if pre is not None:
        _transfer(student, pre)
    student = _gptq(student, tokenizer, tokens, device)
    if mode in ("post", "full"):
        logger.info("NormSub Post: keeping the target GPTQ weights fixed")
        _transfer(student, _fit(student, teacher.to(device), batches, steps, lr))
    return student


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True, help="One sample per line")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--mode", choices=["baseline", "pre", "post", "full"], default="post"
    )
    parser.add_argument("--samples", type=int, default=128)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--steps", type=int, default=200, help="Updates per phase")
    parser.add_argument("--lr", type=float, default=5e-4)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory")
    if args.samples < 1 or args.max_length < 2:
        parser.error("Need at least one sample and two tokens per sequence")

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    tokens = []
    with args.data.open(encoding="utf-8") as data:
        for line in data:
            if line.strip():
                ids = tokenizer(
                    line.strip(),
                    truncation=True,
                    max_length=args.max_length,
                    return_tensors="pt",
                ).input_ids
                if ids.size(1) >= 2:
                    tokens.append(ids)
            if len(tokens) == args.samples:
                break
    if len(tokens) != args.samples:
        parser.error(f"Only {len(tokens)} usable samples; check --samples")

    teacher = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype="auto",
        use_kernels=False,
        local_files_only=True,
    )
    student = quantize(teacher, tokenizer, tokens, args.mode, args.steps, args.lr)
    del teacher
    args.output.mkdir(parents=True, exist_ok=False)
    student.save_pretrained(args.output, save_compressed=True)
    tokenizer.save_pretrained(args.output)
    logger.info("Saved GPTQ W4A16 ({}) to {}", args.mode, args.output)


if __name__ == "__main__":
    main()
