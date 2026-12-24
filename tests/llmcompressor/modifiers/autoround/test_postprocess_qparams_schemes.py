import sys
import types

import pytest
import torch
import torch.nn as nn
from compressed_tensors.quantization import preset_name_to_scheme

from llmcompressor.modifiers.autoround.base import AutoRoundModifier


@pytest.mark.parametrize(
    "modifier_kwargs,preset_name",
    [
        ({"scheme": "MXFP4A16"}, "MXFP4A16"),
        ({"scheme": "mxfp4"}, "MXFP4"),
        ({"scheme": "mxfp8"}, "MXFP8"),
        ({"scheme": {"MXFP4": ["Linear"]}}, "MXFP4"),
        (
            {
                "config_groups": {
                    "group_0": preset_name_to_scheme("MXFP4", targets=["Linear"])
                }
            },
            "MXFP4",
        ),
    ],
)
def test_autoround_postprocess_qparams_converts_mxfp_log2_scales(
    modifier_kwargs, preset_name
):
    mod = AutoRoundModifier(**modifier_kwargs)
    layer = nn.Sequential(nn.Linear(32, 4, bias=False))
    lin = layer[0]
    lin.quantization_scheme = preset_name_to_scheme(preset_name, targets=["Linear"])
    lin.scale = torch.full((4, 1), -5.0, dtype=torch.float32)

    registered = {"0": {"weight_scale": torch.zeros((4, 1), dtype=torch.float32)}}
    mod._postprocess_qparams(layer, registered)
    torch.testing.assert_close(
        lin.weight_scale.float(), torch.full((4, 1), 2.0**-5), atol=1e-6, rtol=1e-5
    )


@pytest.mark.parametrize(
    "modifier_kwargs",
    [
        {"scheme": "nvfp4"},
        {"scheme": {"NVFP4": ["Linear"]}},
        {
            "config_groups": {
                "group_0": preset_name_to_scheme("NVFP4", targets=["Linear"])
            }
        },
    ],
)
def test_autoround_postprocess_qparams_converts_nvfp4_act_max(
    modifier_kwargs, monkeypatch
):
    nvfp_mod = types.ModuleType("auto_round.data_type.nvfp")
    nvfp_mod.FLOAT4_E2M1_MAX = 6.0
    nvfp_mod.FLOAT8_E4M3_MAX = 448.0
    nvfp_mod.get_reciprocal = lambda t: 1.0 / t
    monkeypatch.setitem(sys.modules, "auto_round.data_type.nvfp", nvfp_mod)

    mod = AutoRoundModifier(**modifier_kwargs)
    layer = nn.Sequential(nn.Linear(32, 4, bias=False))
    lin = layer[0]
    lin.quantization_scheme = preset_name_to_scheme("NVFP4", targets=["Linear"])
    lin.act_max = torch.tensor([2.0], dtype=torch.float32)

    registered = {"0": {"input_global_scale": torch.zeros((1,), dtype=torch.float32)}}
    mod._postprocess_qparams(layer, registered)
    torch.testing.assert_close(
        lin.input_global_scale.float(), torch.tensor([448.0 * 6.0 / 2.0])
    )
