"""Convert RedHatAI/Qwen3.6-35B-A3B-FP8 (transformers fp8 block format) to
compressed-tensors.

`FP8Converter.from_pretrained` builds one `re:` ignore pattern per entry of
`modules_to_not_convert` (649 here), which overflows python's regex cache and makes
matching every tensor extremely slow. Collapse layer/expert indices first.
"""

import json
import os
import re

from compressed_tensors.entrypoints.convert import FP8Converter, convert_checkpoint
from compressed_tensors.entrypoints.convert.converters.fp8_helpers import (
    classify_targets,
)
from compressed_tensors.utils.safetensors_load import get_quantization_config
from transformers.utils import cached_file

MODEL_ID = "RedHatAI/Qwen3.6-35B-A3B-FP8"
WORK_DIR = os.environ.get("WORK_DIR", "mone_qwen36")
SAVE_DIR = os.path.join(WORK_DIR, "Qwen3.6-35B-A3B-FP8-CT")

fp8_config = get_quantization_config(cached_file(MODEL_ID, "config.json"))
modules = fp8_config["modules_to_not_convert"]
# same `.*<module>.*` semantics as FP8Converter.from_pretrained, with indices
# generalized
ignore = ["lm_head"] + sorted(
    {"re:.*" + re.sub(r"\d+", r"\\d+", re.escape(m)) + ".*" for m in modules}
)
print(f"{len(modules)} modules_to_not_convert -> {len(ignore)} ignore patterns")
print(json.dumps(ignore, indent=1))

fp8_targets, fp4_targets = classify_targets(MODEL_ID, ignore)
print("fp8 targets:", fp8_targets)
print("fp4 targets:", fp4_targets)

convert_checkpoint(
    model_stub=MODEL_ID,
    save_directory=SAVE_DIR,
    converter=FP8Converter(
        fp8_targets=fp8_targets,
        fp4_targets=fp4_targets,
        ignore=ignore,
        weight_block_size=tuple(fp8_config["weight_block_size"]),
    ),
    device="cpu",
    max_workers=8,
)

# Calibrate from a view without MTP: the MTP layer is quantized, so it cannot be copied
# through llm-compressor unchanged. `repack_quantized_experts.py` restores it from
# SAVE_DIR
NOMTP_DIR = SAVE_DIR + "-nomtp"
os.makedirs(NOMTP_DIR, exist_ok=True)
for name in os.listdir(SAVE_DIR):
    link = os.path.join(NOMTP_DIR, name)
    if name != "config.json" and not os.path.lexists(link):
        os.symlink(os.path.abspath(os.path.join(SAVE_DIR, name)), link)
with open(os.path.join(SAVE_DIR, "config.json")) as file:
    config = json.load(file)
config.get("text_config", config)["mtp_num_hidden_layers"] = 0
with open(os.path.join(NOMTP_DIR, "config.json"), "w") as file:
    json.dump(config, file, indent=2)
print("wrote", NOMTP_DIR)
