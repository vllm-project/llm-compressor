"""Run-script patch for transformers 5.24 `CompressedTensorsDequantize` (MoE experts).

When fusing per-expert compressed-tensors checkpoint tensors into 3D experts,
transformers dequantizes each expert itself and gets two formats wrong:

- NVFP4: builds a dummy module from only (weight_packed, weight_scale, weight_shape),
  dropping `weight_global_scale`, so experts come out multiplied by their global scale.
- FP8 block: computes `weight * weight_scale` directly, which cannot broadcast
  [out, in] against [out / 128, in / 128] block scales.

Instead, pass every serialized tensor of each expert to compressed-tensors' own
compressor `decompress`, which handles all formats.
"""

import torch
from compressed_tensors.compressors import BaseCompressor
from loguru import logger
from transformers.integrations import compressed_tensors as hf_ct

PARAMS = (
    "weight_packed",
    "weight_global_scale",
    "weight_zero_point",
    "weight_scale",
    "weight_shape",
    "weight",
)
_original_convert = hf_ct.CompressedTensorsDequantize.convert
_logged = set()


def _param(key: str) -> str | None:
    # longest suffix first, so `weight_packed` is not mistaken for `weight`
    for param in sorted(PARAMS, key=len, reverse=True):
        if key.endswith(param):
            return param
    return None


def convert(
    self, input_dict, source_patterns, target_patterns, full_layer_name=None, **kwargs
):
    if "weight" in input_dict or "weight_scale" in input_dict:
        # dense (non-expert) modules: the original path passes the full state dict
        return _original_convert(
            self,
            input_dict,
            source_patterns,
            target_patterns,
            full_layer_name,
            **kwargs,
        )

    ct_config = self.hf_quantizer.compressor.quantization_config
    scheme = self.scheme or hf_ct.get_experts_scheme(ct_config)
    format = scheme.format or ct_config.format
    compressor = BaseCompressor.get_value_from_registry(format)
    dtype = kwargs["model"].get_parameter(full_layer_name).dtype

    out = {}
    for key, value in input_dict.items():
        param = _param(key)
        base = key[: len(key) - len(param)] if param else None
        is_main = param == "weight_packed" or (
            param == "weight" and f"{base}weight_scale" in input_dict
        )
        if not is_main:
            if param is None or (
                param == "weight" and f"{base}weight_scale" not in input_dict
            ):
                out[key] = value  # unquantized tensors pass through
            continue

        siblings = {
            p: (
                input_dict[base + p]
                if isinstance(input_dict[base + p], list)
                else [input_dict[base + p]]
            )
            for p in PARAMS
            if base + p in input_dict
        }
        if "nvfp4" in str(format) and "weight_global_scale" not in siblings:
            raise RuntimeError(
                f"{key}: NVFP4 experts loaded without weight_global_scale"
            )
        if format not in _logged:
            _logged.add(format)
            logger.info(f"Dequantizing {format} experts with params {sorted(siblings)}")

        num_experts = len(siblings[param])
        output = None
        for index in range(num_experts):
            state = {
                p: v[index] if len(v) == num_experts else v[0]
                for p, v in siblings.items()
            }
            weight = compressor.decompress(state, scheme)["weight"].to(dtype)
            if output is None:
                output = torch.empty(
                    (num_experts, *weight.shape), dtype=dtype, device=weight.device
                )
            output[index].copy_(weight)
        out[key] = output

    return out


hf_ct.CompressedTensorsDequantize.convert = convert
