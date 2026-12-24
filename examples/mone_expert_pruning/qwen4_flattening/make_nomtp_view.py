"""Create a view of a checkpoint without its MTP layer, for calibration.

Quantized MTP weights cannot be copied through llm-compressor unchanged, so quantized
bases are calibrated from this view. `repack_quantized_experts.py` restores the MTP
weights (and the original config) from the original checkpoint.

usage: make_nomtp_view.py <checkpoint_dir> <view_dir>
"""

import json
import os
import sys

source, view = sys.argv[1:3]
os.makedirs(view, exist_ok=True)
for name in os.listdir(source):
    link = os.path.join(view, name)
    if name != "config.json" and not os.path.lexists(link):
        os.symlink(os.path.abspath(os.path.join(source, name)), link)
with open(os.path.join(source, "config.json")) as file:
    config = json.load(file)
config.get("text_config", config)["mtp_num_hidden_layers"] = 0
with open(os.path.join(view, "config.json"), "w") as file:
    json.dump(config, file, indent=2)
print("wrote", view)
