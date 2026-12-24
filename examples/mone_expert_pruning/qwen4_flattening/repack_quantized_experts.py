"""Restore the original quantized expert tensors into a MoNe checkpoint.

MoE linearization in llm-compressor decompresses routed experts, so a MoNe run on a
quantized base saves the retained experts as dense bf16 (and lists them in `ignore`).
MoNe never modifies retained expert weights: it only left-shifts them, permutes the
router rows, and adds `experts.novices`. So each saved expert is an exact
dequantization of one original expert, and the original packed tensors can be reused.

For every MoE layer, saved expert j is matched (in order, since retained experts keep
their relative order) to the original expert whose decompressed weights are
bit-identical. MoNe only changes the routed experts, the router rows and the added
`experts.novices`, so every other tensor is copied from the original checkpoint
unchanged (ex. FP8 dense layers, the FP8 n-gram embedding, vision and MTP weights).
The output uses the original quantization_config plus the MoNe `moe_sparsity_config`.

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
    # prefer groups which target the module specifically over catch-all `Linear` groups
    groups = list(qconfig["config_groups"].values())
    specific = [
        group
        for group in groups
        if any(match_name(module_name, t) for t in group["targets"] if t != "Linear")
    ]
    generic = [group for group in groups if "Linear" in group["targets"]]
    if len(specific + generic) <= 0:
        raise ValueError(f"no quantization group covers {module_name}")
    group = (specific + generic)[0]
    fields = (
        "targets",
        "weights",
        "input_activations",
        "output_activations",
        "format",
    )
    return QuantizationScheme(**{k: group.get(k) for k in fields})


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

# assemble output tensors. MoNe changes only the routed experts (left-shifted), the
# router rows (reordered) and adds `experts.novices`; everything else is unchanged, so
# it is copied from the original checkpoint, preserving its quantized format
os.makedirs(OUT, exist_ok=True)
layer_prefixes = {prefix.rsplit(".experts", 1)[0] for prefix in mapping}  # *.mlp
from_mone = {f"{prefix}.gate.weight" for prefix in layer_prefixes} | {
    f"{prefix}.experts.novices" for prefix in layer_prefixes
}
missing = sorted(name for name in from_mone if name not in mone.index)
assert not missing, f"MoNe checkpoint is missing {missing[:4]}"

out_names = []
for name in orig.index:
    m = EXPERT.match(name)
    if m and m["prefix"] in mapping:
        continue  # replaced by the retained experts below
    if name in from_mone:
        continue
    out_names.append((name, name, "orig"))
for name in sorted(from_mone):
    out_names.append((name, name, "mone"))
for prefix, order in mapping.items():
    for j, oidx in enumerate(order):
        for proj in PROJS:
            for param, orig_name in orig_params(prefix, oidx, proj).items():
                out_names.append((f"{prefix}.{j}.{proj}.{param}", orig_name, "orig"))

# sanity: MoNe tensors outside the MoE layers should exist in the original
unexpected = [
    name
    for name in mone.index
    if name not in orig.index and name not in from_mone and not EXPERT.match(name)
]
if unexpected:
    print(f"MoNe-only tensors not copied ({len(unexpected)}): {unexpected[:8]}")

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
