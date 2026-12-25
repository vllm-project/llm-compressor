"""Restore the original quantized expert tensors into a MoNe checkpoint.

MoE linearization in llm-compressor decompresses routed experts, so a MoNe run on a
quantized base saves the retained experts as dense bf16 (and lists them in `ignore`).
MoNe never modifies retained expert weights: it only left-shifts them, permutes the
router rows, and adds `experts.novices`. So each saved expert is an exact
dequantization of one original expert, and the original packed tensors can be reused.

For every MoE layer, saved expert j is matched (in order, since retained experts keep
their relative order) to the original expert whose decompressed weights are
bit-identical. The output checkpoint is the MoNe checkpoint with dense experts
replaced by the matched original quantized tensors, and the original
quantization_config (plus the MoNe `moe_sparsity_config`).

usage: repack_quantized_experts.py <original_dir> <mone_dir> <out_dir>
"""

import json
import os
import re
import shutil
import sys
from collections import defaultdict

import torch
from compressed_tensors.compressors import BaseCompressor
from compressed_tensors.quantization import QuantizationScheme
from compressed_tensors.utils.match import match_name
from safetensors import safe_open
from safetensors.torch import save_file

ORIG, MONE, OUT = sys.argv[1:4]
PROJS = ("gate_proj", "up_proj", "down_proj")
EXPERT = re.compile(
    r"^(?P<prefix>.*\.layers\.\d+\.mlp\.experts)\.(?P<idx>\d+)\.(?P<proj>\w+_proj)\.(?P<param>\w+)$"
)
SHARD_BYTES = 5 * 1024**3


class Reader:
    def __init__(self, root):
        self.root = root
        self.index = json.load(open(f"{root}/model.safetensors.index.json"))[
            "weight_map"
        ]
        self.handles = {}

    def get(self, name):
        file = self.index[name]
        if file not in self.handles:
            self.handles[file] = safe_open(f"{self.root}/{file}", "pt")
        return self.handles[file].get_tensor(name)


orig, mone = Reader(ORIG), Reader(MONE)
orig_config = json.load(open(f"{ORIG}/config.json"))
mone_config = json.load(open(f"{MONE}/config.json"))
qconfig = orig_config["quantization_config"]


def expert_scheme(module_name):
    for group in qconfig["config_groups"].values():
        if (
            any(match_name(module_name, t) for t in group["targets"] if t != "Linear")
            or "Linear" in group["targets"]
        ):
            fields = {
                k: group.get(k)
                for k in (
                    "targets",
                    "weights",
                    "input_activations",
                    "output_activations",
                    "format",
                )
            }
            return QuantizationScheme(**fields)
    raise ValueError(f"no quantization group covers {module_name}")


def orig_params(prefix, idx, proj):
    module = f"{prefix}.{idx}.{proj}"
    return {k.rsplit(".", 1)[1]: k for k in orig.index if k.startswith(module + ".")}


def decompress_orig(prefix, idx, proj):
    params = orig_params(prefix, idx, proj)
    state = {p: orig.get(k) for p, k in params.items()}
    scheme = expert_scheme(f"{prefix}.{idx}.{proj}")
    compressor = BaseCompressor.get_value_from_registry(scheme.format)
    return compressor.decompress(state, scheme)["weight"]


# group saved dense experts by layer
saved = defaultdict(set)
for name in mone.index:
    m = EXPERT.match(name)
    if m and m["param"] == "weight":
        saved[m["prefix"]].add(int(m["idx"]))
num_orig = defaultdict(set)
for name in orig.index:
    m = EXPERT.match(name)
    if m:
        num_orig[m["prefix"]].add(int(m["idx"]))

mapping = {}  # prefix -> list[orig idx] indexed by saved idx
for prefix in sorted(saved, key=lambda p: int(re.search(r"layers\.(\d+)", p)[1])):
    kept = sorted(saved[prefix])
    assert kept == list(range(len(kept))), f"{prefix}: non-contiguous saved experts"
    candidates = sorted(num_orig[prefix])
    order, i = [], 0
    for j in kept:
        target = mone.get(f"{prefix}.{j}.down_proj.weight")
        while i < len(candidates):
            cand = decompress_orig(prefix, candidates[i], "down_proj").to(target.dtype)
            i += 1
            if torch.equal(cand, target):
                order.append(candidates[i - 1])
                break
        else:
            raise RuntimeError(f"{prefix}: no original expert matches saved expert {j}")
    # verify every projection of every match
    for j, oidx in enumerate(order):
        for proj in PROJS:
            got = mone.get(f"{prefix}.{j}.{proj}.weight")
            assert torch.equal(
                decompress_orig(prefix, oidx, proj).to(got.dtype), got
            ), (prefix, j, oidx, proj)
    mapping[prefix] = order
    print(
        f"{prefix}: {len(order)}/{len(candidates)} experts matched, "
        f"collapsed {sorted(set(candidates) - set(order))[:8]}...",
        flush=True,
    )

# assemble output tensors: dense experts -> original quantized tensors
os.makedirs(OUT, exist_ok=True)
out_names = []
for name in mone.index:
    if name.startswith("mtp."):
        continue  # MTP tensors are taken from the original checkpoint
    m = EXPERT.match(name)
    if m and m["prefix"] in mapping:
        if m["param"] != "weight":
            raise RuntimeError(f"unexpected expert tensor {name}")
        for param, orig_name in orig_params(
            m["prefix"], mapping[m["prefix"]][int(m["idx"])], m["proj"]
        ).items():
            out_names.append(
                (f"{m['prefix']}.{m['idx']}.{m['proj']}.{param}", orig_name, "orig")
            )
    else:
        out_names.append((name, name, "mone"))

weight_map, shard, shard_bytes, shards = {}, {}, 0, []


def flush():
    global shard, shard_bytes
    if shard:
        shards.append(shard)
        shard, shard_bytes = {}, 0


for out_name, src_name, src in out_names:
    tensor = (orig if src == "orig" else mone).get(src_name)
    shard[out_name] = tensor.contiguous()
    shard_bytes += tensor.numel() * tensor.element_size()
    if shard_bytes >= SHARD_BYTES:
        flush()
flush()

total = len(shards)
for n, tensors in enumerate(shards, 1):
    file = f"model-{n:05d}-of-{total:05d}.safetensors"
    save_file(tensors, f"{OUT}/{file}", metadata={"format": "pt"})
    weight_map.update({k: file for k in tensors})
    print("wrote", file, flush=True)

# MTP layers are never calibrated or modified: take them from the original checkpoint
mtp_names = [k for k in orig.index if k.startswith("mtp.")]
if mtp_names:
    save_file(
        {k: orig.get(k).contiguous() for k in mtp_names},
        f"{OUT}/model_mtp.safetensors",
        metadata={"format": "pt"},
    )
    weight_map.update({k: "model_mtp.safetensors" for k in mtp_names})
total_size = sum(os.path.getsize(f"{OUT}/{f}") for f in set(weight_map.values()))
json.dump(
    {"metadata": {"total_size": total_size}, "weight_map": weight_map},
    open(f"{OUT}/model.safetensors.index.json", "w"),
    indent=2,
)

# original config (ex. keeps MTP layer counts), plus the MoNe sparsity config
config = dict(orig_config)
config["quantization_config"] = dict(qconfig)
config["quantization_config"]["moe_sparsity_config"] = mone_config[
    "quantization_config"
]["moe_sparsity_config"]
json.dump(config, open(f"{OUT}/config.json", "w"), indent=2)

for f in os.listdir(MONE):
    if f.endswith(".safetensors") or f in (
        "config.json",
        "model.safetensors.index.json",
    ):
        continue
    if os.path.isfile(f"{MONE}/{f}"):
        shutil.copy(f"{MONE}/{f}", f"{OUT}/{f}")
json.dump(
    {str(k): v for k, v in mapping.items()},
    open(f"{OUT}/mone_retained_experts.json", "w"),
)
print("DONE", OUT)
