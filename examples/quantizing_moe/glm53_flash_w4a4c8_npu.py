"""Quantize GLM-5.3-Flash to W4A4C8 (HiF8) on a single Ascend NPU.

The recipe quantizes the weights and activations with MXFP4/MXFP8 and exports
the static scales of the HiF8 KV cache used by vllm-ascend for sparse attention:

* routed experts: W4A4 (MXFP4)
* every other linear layer, including the shared experts: W8A8 (MXFP8)
* KV cache of sparse MLA (DSA) layers: static per-tensor FLOAT32 scales
  ``fa_q.scale`` / ``fa_k.scale`` (``absmax / 32768``), collected by
  ``Hif8KVScaleModifier``. The HiF8 cast itself happens at inference time.
* MTP draft layer: not loaded and copied unchanged, so it keeps BF16 weights
  and a BF16 KV cache.

Inputs are given through environment variables:

``GLM53_FLASH_MODEL``
    BF16 checkpoint directory.
``GLM53_FLASH_OUTPUT``
    Directory that receives the quantized checkpoint.
``GLM53_FLASH_CALIB``
    Calibration data: a JSON/JSONL file with a ``text`` column, or a directory
    that is searched for one. A few hundred diverse samples are enough, for
    example from ``mlabonne/open-perfectblend``.

The script runs in a single process on one NPU. Select the card with
``ASCEND_RT_VISIBLE_DEVICES`` before starting Python; ``torch_npu`` reads it at
import time. Weights stay in host memory through ``auto_offload`` and one
decoder layer is moved to the NPU at a time.

Run::

    ASCEND_RT_VISIBLE_DEVICES=0 \\
    GLM53_FLASH_MODEL=/path/to/GLM-5.3-Flash-BF16 \\
    GLM53_FLASH_OUTPUT=/path/to/GLM-5.3-Flash-W4A4C8 \\
    GLM53_FLASH_CALIB=/path/to/calibration.jsonl \\
    python examples/quantizing_moe/glm53_flash_w4a4c8_npu.py
"""

import glob
import os
import shutil

import torch
import torch_npu  # noqa: F401  (registers the "npu" device; must follow `import torch`)
from compressed_tensors.quantization.quant_scheme import (
    MXFP4,
    MXFP8,
    QuantizationScheme,
)
from datasets import load_dataset
from transformers import AutoTokenizer, Glm5NextForConditionalGeneration

from llmcompressor import oneshot
from llmcompressor.modifiers.kv_cache import Hif8KVScaleModifier
from llmcompressor.modifiers.quantization import QuantizationModifier
from llmcompressor.utils import load_context

CALIBRATION_EXTENSIONS = (".jsonl", ".json")

_PATH_DESCRIPTIONS = {
    "GLM53_FLASH_MODEL": "BF16 checkpoint directory",
    "GLM53_FLASH_OUTPUT": "output directory",
    "GLM53_FLASH_CALIB": "calibration data file or directory",
}


def _required_path(variable: str) -> str:
    value = os.environ.get(variable)
    if not value:
        raise RuntimeError(
            f"{variable} is not set. It must point to the "
            f"{_PATH_DESCRIPTIONS[variable]}."
        )
    return value


def _resolve_calibration_file(path: str) -> str:
    """Return the calibration data file behind ``path``.

    A file is returned as is. A directory is searched recursively and the
    largest file with a known extension is used.
    """
    if os.path.isfile(path):
        return path
    if not os.path.isdir(path):
        raise FileNotFoundError(f"Calibration data not found: {path}")

    candidates = [
        os.path.join(root, name)
        for root, _, files in os.walk(path)
        for name in files
        if name.lower().endswith(CALIBRATION_EXTENSIONS)
    ]
    if not candidates:
        raise FileNotFoundError(
            f"No calibration data file ({', '.join(CALIBRATION_EXTENSIONS)}) found "
            f"under {path}"
        )
    return max(candidates, key=os.path.getsize)


def _check_npu() -> None:
    """Fail early if llm-compressor would silently calibrate on the CPU."""
    if not torch.npu.is_available():
        raise RuntimeError(
            "torch_npu reports no available NPU. Check that "
            f"ASCEND_RT_VISIBLE_DEVICES={os.environ.get('ASCEND_RT_VISIBLE_DEVICES')} "
            "points at a usable card and that the CANN environment is sourced."
        )
    accelerator = torch.accelerator.current_accelerator()
    if accelerator is None or accelerator.type != "npu":
        raise RuntimeError(
            f"torch.accelerator.current_accelerator() is {accelerator!r}, "
            "expected npu. llm-compressor resolves its main device through "
            "torch.accelerator, so without npu registered there it would silently "
            "compress on CPU. Upgrade torch_npu/CANN to a build that registers "
            "with torch.accelerator."
        )


def build_recipe() -> list:
    """HiF8 KV-cache scales for sparse MLA, W4A4 for the routed experts and
    W8A8 for everything else that is quantized."""
    return [
        Hif8KVScaleModifier(),
        QuantizationModifier(
            config_groups={
                # Listed first so its name-based targets take priority over the
                # `Linear` catch-all below.
                "routed_experts": QuantizationScheme(
                    targets=[r"re:.*mlp\.experts\..*(gate|up|down)_proj$"],
                    **MXFP4,
                ),
                "shared_and_other": QuantizationScheme(
                    targets=["Linear"],
                    **MXFP8,
                ),
            },
            ignore=[
                r"re:.*visual.*",  # vision tower stays full precision
                r"re:.*lm_head",
                r"re:.*mlp\.gate$",  # MoE router
                r"re:.*embed_tokens$",
                r"re:.*eh_proj$",  # MTP input projection
                # Linear-attention (KDA) projections stay in BF16; only o_proj is
                # quantized there. The forget-gate projections are nested under
                # `self_attn.forget_gate`, hence the longer pattern.
                r"re:.*self_attn\.(q_proj|k_proj|v_proj|b_proj|g_a_proj|g_b_proj)$",
                r"re:.*self_attn\.forget_gate\.(f_a_proj|f_b_proj)$",
                # Sparse MLA layers: the up-projection kv_b_proj stays in BF16, and
                # so do the indexer's wk and weights_proj (its wq_b is quantized).
                # weights_proj sits under a `selector` module on newer Transformers.
                r"re:.*self_attn\.kv_b_proj$",
                r"re:.*self_attn\.indexer\.(wk|(selector\.)?weights_proj)$",
            ],
        ),
    ]


def main() -> None:
    _check_npu()
    print(f"calibrating on {torch.accelerator.current_accelerator()}")

    model_path = _required_path("GLM53_FLASH_MODEL")
    output_path = _required_path("GLM53_FLASH_OUTPUT")
    calibration_file = _resolve_calibration_file(_required_path("GLM53_FLASH_CALIB"))
    if not os.path.isdir(model_path):
        raise FileNotFoundError(f"Model checkpoint directory not found: {model_path}")

    # A pre-loaded dataset goes straight to tokenization; a path string would be
    # looked up in the dataset registry instead.
    calibration_dataset = load_dataset(
        "json", data_files=calibration_file, split="train"
    )
    print(f"loaded {len(calibration_dataset)} calibration samples")

    # GLM-5.3-Flash is a vision-language model: load it with its own class to keep
    # the vision tower. The MTP draft layer is not loaded; it is copied unchanged
    # into the output, so only the backbone's sparse MLA layers receive scales.
    with load_context(Glm5NextForConditionalGeneration, load_mtp=False):
        model = Glm5NextForConditionalGeneration.from_pretrained(
            model_path, device_map="auto_offload"
        )
    tokenizer = AutoTokenizer.from_pretrained(model_path)

    # Run the whole recipe with the sequential pipeline, which forwards the model
    # layer by layer and keeps one decoder layer on the NPU at a time. The
    # calibration forwards collect the scales of every sparse MLA layer on the
    # way, and the weights are compressed layer by layer. The default
    # (independent) pipeline would compress the weights in a separate data-free
    # pass that onloads the whole model, which does not fit on a single card.
    oneshot(
        model=model,
        processor=tokenizer,
        recipe=build_recipe(),
        dataset=calibration_dataset,
        text_column="text",
        max_seq_length=2048,
        num_calibration_samples=512,
        batch_size=1,
        shuffle_calibration_samples=True,
        pipeline="sequential",
        sequential_targets=["Glm5NextTextDecoderLayer"],
        sequential_targets_per_subgraph=1,
        sequential_offload_device="cpu",
        propagate_error=False,
    )

    model.generation_config.top_p = None
    model.save_pretrained(output_path, save_compressed=True)
    tokenizer.save_pretrained(output_path)

    # `save_pretrained` writes neither the processor configuration of the
    # vision-language model nor the remote-code modules it references; copy them
    # so the output can be served without further patching.
    for name in (
        "processor_config.json",
        "preprocessor_config.json",
        "video_preprocessor_config.json",
        "chat_template.jinja",
    ):
        source = os.path.join(model_path, name)
        if os.path.isfile(source):
            shutil.copy2(source, os.path.join(output_path, name))
    for source in glob.glob(os.path.join(model_path, "*.py")):
        shutil.copy2(source, os.path.join(output_path, os.path.basename(source)))
    print(f"saved quantized model to {output_path}")


if __name__ == "__main__":
    main()
