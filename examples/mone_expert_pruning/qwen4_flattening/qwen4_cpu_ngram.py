"""Run-script helper: keep Qwen4-MoE's n-gram embedding tables in CPU memory.

The PLE n-gram embedding of Qwen4-35B-A3B is a single ~160M x 128 table (41 GB in
bf16), which the sequential pipeline would onload to the GPU along with its decoder
layer. It is only used for row lookups, and transformers' n-gram embedding already
runs the lookup on the device of the table, moving ids there and results back.

`detach_ngram_tables` removes each table from the module tree before calibration (so
the pipeline never onloads it) and replaces it with a CPU lookup. The table is read
from the checkpoint and dequantized if it is stored in FP8 (`weight * weight_scale`).
`restore_ngram_tables` registers the tables again as `nn.Embedding`s before saving.
"""

import json
import os

import torch
import torch.nn.functional as F
import transformers.models.qwen4_moe.modeling_qwen4_moe as qwen4_moe
from huggingface_hub import snapshot_download
from safetensors import safe_open

__all__ = ["detach_ngram_tables", "restore_ngram_tables"]

_DETACHED: list[tuple[torch.nn.Module, "CpuEmbeddingTable"]] = []


class CpuEmbeddingTable:
    """Embedding lookup in CPU memory, outside of the module tree"""

    def __init__(self, weight: torch.Tensor):
        self.weight = weight

    def __call__(self, ids: torch.Tensor) -> torch.Tensor:
        return F.embedding(ids.to(self.weight.device), self.weight)


def _read_table(model_dir: str, name: str, dtype: torch.dtype) -> torch.Tensor:
    index_path = os.path.join(model_dir, "model.safetensors.index.json")
    if os.path.exists(index_path):
        weight_map = json.load(open(index_path))["weight_map"]
    else:  # single-file checkpoint
        with safe_open(os.path.join(model_dir, "model.safetensors"), "pt") as file:
            weight_map = {key: "model.safetensors" for key in file.keys()}
    prefix = f"{name}.ngram_embedding."

    def get(key: str) -> torch.Tensor:
        with safe_open(os.path.join(model_dir, weight_map[key]), "pt") as file:
            return file.get_tensor(key)

    # checkpoints split the table into `shard_{i}.weight` row blocks
    shards = sorted(
        (key for key in weight_map if key.startswith(prefix + "shard_")),
        key=lambda key: int(key[len(prefix + "shard_") :].split(".")[0]),
    )
    keys = shards or [prefix + "weight"]
    scale = (
        get(prefix + "weight_scale").float()
        if prefix + "weight_scale" in weight_map
        else None
    )

    blocks = []
    for key in keys:
        block = get(key)
        if scale is not None:
            block = block.float() * scale
        blocks.append(block.to(dtype))
    return torch.cat(blocks, dim=0)


def detach_ngram_tables(model: torch.nn.Module, model_id: str) -> int:
    """
    Replace the n-gram embedding table of every PLE layer with a CPU lookup

    :param model: loaded Qwen4-MoE model
    :param model_id: checkpoint the model was loaded from (directory or hub id)
    :return: total bytes of the detached tables
    """
    model_dir = (
        model_id
        if os.path.isdir(model_id)
        else snapshot_download(model_id, allow_patterns=["*.json"])
    )
    total = 0
    for name, module in model.named_modules():
        if not isinstance(module, qwen4_moe.Qwen4MoeTextNGramEmbedding):
            continue
        dtype = model.config.get_text_config().dtype or torch.bfloat16
        dtype = getattr(torch, dtype) if isinstance(dtype, str) else dtype
        weight = _read_table(model_dir, name, dtype)
        expected = module.ngram_embedding.weight.shape
        if tuple(weight.shape) != tuple(expected):
            raise ValueError(f"{name}: read table {weight.shape}, expected {expected}")

        table = CpuEmbeddingTable(weight)
        del module._modules["ngram_embedding"]
        object.__setattr__(module, "ngram_embedding", table)
        _DETACHED.append((module, table))
        total += weight.numel() * weight.element_size()
        print(f"Detached {name}.ngram_embedding ({tuple(weight.shape)}) to CPU")
    return total


def restore_ngram_tables():
    """Register detached tables again as `nn.Embedding`s, ex. before saving"""
    while _DETACHED:
        module, table = _DETACHED.pop()
        object.__delattr__(module, "ngram_embedding")
        module.ngram_embedding = torch.nn.Embedding.from_pretrained(
            table.weight, freeze=True
        )
