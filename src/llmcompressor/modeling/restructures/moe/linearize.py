import contextlib
from functools import wraps

import torch
import tqdm
from compressed_tensors.offload import disable_offloading, get_cache_init_kwargs
from compressed_tensors.utils import patch_attr
from loguru import logger
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    PreTrainedConfig,
    PreTrainedModel,
)
from transformers.conversion_mapping import (
    register_checkpoint_conversion_mapping,
)
from transformers.monkey_patching import clear_patch_mapping, register_patch_mapping

from llmcompressor.modeling.restructures.base import (
    ModuleRestructure,
    replace_module_references,
    transfer_module_state,
)
from llmcompressor.modeling.restructures.decompression import DecompressionRestructure
from llmcompressor.modeling.restructures.moe.helpers import FusedExpertsProtocol

from .conversion_mappings import (
    get_linearize_load_mappings,
    has_linearize_load_mappings,
    set_save_conversion_mapping,
)
from .linear_experts import LinearExperts2D


def _patch_replace_with_fp8_linear_for_moe():
    """Make replace_with_fp8_linear a no-op for MoE models.

    MoE models with pre-quantized experts don't need FP8 linear replacement.
    The quantized weights are already in the checkpoint and restructuring
    handles dequantization.
    """
    try:
        import transformers.integrations.finegrained_fp8

        def patched_replace_with_fp8_linear(model, *args, **kwargs):
            # Return model unchanged. Quantized weights are already loaded.
            logger.info("Skipping FP8 linear replacement for MoE model")
            return model

        transformers.integrations.finegrained_fp8.replace_with_fp8_linear = (
            patched_replace_with_fp8_linear
        )
    except Exception as e:
        logger.warning(f"Could not patch replace_with_fp8_linear: {e}")


@contextlib.contextmanager
def load_quantizable_moe(model_cls: type[PreTrainedModel] = AutoModelForCausalLM):
    """
    Context manager for loading MoE models with linearized experts for
    efficient calibration and quantization.

    This context manager patches the `from_pretrained` method of the given model class
    to automatically linearize MoE (Mixture-of-Experts) layers during model loading.
    Linearization converts 3D expert weight tensors into 2D format, enabling more
    efficient calibration and quantization of individual experts.

    Two loading pathways are supported:
    1. Direct loading: If the model checkpoint contains 2D weights and conversion
        mappings areregistered for the model type, weights are loaded directly in
        linearized format.
    2. Post-load conversion: If no conversion mappings exist, the model is loaded
        normally and then linearized via `linearize_moe`.

    :param model_cls: The model class to patch, defaults to AutoModelForCausalLM
    """
    # Patch replace_with_fp8_linear to skip expert modules
    _patch_replace_with_fp8_linear_for_moe()

    original_from_pretrained = model_cls.from_pretrained
    patched_fn_called = False

    @classmethod
    @wraps(original_from_pretrained)
    def patched(cls, *args, **kwargs):
        nonlocal patched_fn_called
        patched_fn_called = True

        config = AutoConfig.from_pretrained(*args, **kwargs)
        model_type = config.model_type

        # model is 3d (or otherwise doesn't have mappings)
        # fall back to post-load conversion
        if not has_linearize_load_mappings(model_type):
            model = original_from_pretrained(*args, **kwargs)
            linearize_moe(model)
            return model

        # prepare to load linearized weights
        experts_cls, load_map, save_map = get_linearize_load_mappings(model_type)
        linear_experts_2d_cls = LinearExperts2D.get_linear_experts_cls(experts_cls)
        register_patch_mapping({experts_cls.__name__: linear_experts_2d_cls})
        register_checkpoint_conversion_mapping(model_type, load_map, overwrite=True)

        # load model
        model: PreTrainedModel = original_from_pretrained(*args, **kwargs)

        # prepare for saving to be called later
        clear_patch_mapping()
        set_save_conversion_mapping(model, save_map)
        register_checkpoint_conversion_mapping(model_type, save_map, overwrite=True)

        return model

    with patch_attr(model_cls, "from_pretrained", patched):
        try:
            yield
        finally:
            if not patched_fn_called:
                logger.warning(
                    f"`{model_cls.__name__}.from_pretrained` was never called. If you "
                    f"are loading with a model class other than {model_cls.__name__}, "
                    "please pass as argument to `load_quantizable_moe`"
                )


def linearize_moe(model: PreTrainedModel):
    """
    Linearize a mixture-of-experts model after it has been loaded. For more
    runtime-efficient loading, please see `load_quantizable_moe`.

    Experts modules will be replaced by either two pathways:
    1. The expert module has a registered replacement. This is required for
    2. The expert module conforms to the standard transformers MoE format
    (as designated by the `use_experts_implementation` decorator)

    :param model: model containing MoE layers to linearize
    """
    non_linearized_moes = get_non_linearized_moes(model)

    if len(non_linearized_moes) <= 0:
        return model

    logger.warning(
        "MoE is being linearized after loading in order to support efficient "
        "calibration of experts. However, this may be inefficient if the model "
        "checkpoint is already linearized (2D -> 3D -> 2D). Consider registering "
        "a load converter for faster load times. See "
        "https://docs.vllm.ai/projects/llm-compressor/en/latest/developer-tutorials/add-moe-support"  # noqa: E501
    )

    from llmcompressor.modeling.restructures.offload import subgraph_offload_modules

    # The standalone path owns dispatch; the converters only restructure tensors.
    # Process one experts tree at a time, leaving other layers offloaded.
    for _, module in non_linearized_moes:
        offload_kwargs = get_cache_init_kwargs(module)
        with disable_offloading():
            target = MoELinearizationRestructure._linearize(
                module, getattr(model, "config", None)
            )
        if str(offload_kwargs["offload_device"]) != "meta":
            subgraph_offload_modules(dict(target.named_modules()), {"": offload_kwargs})
        model = replace_module_references(model, module, target)
    return model


class MoELinearizationRestructure(ModuleRestructure):
    """Linearize supported MoE trees independently of recipe quantization targets.

    Conversion requires dense tensors, so linearization decompresses its own source
    tree on both the meta model and the onloaded real source.
    """

    def restructure_targets(
        self,
        model: torch.nn.Module,
        mapping: dict[torch.nn.Module, dict],
    ) -> torch.nn.Module:
        self.config = getattr(model, "config", None)
        for _, module in get_non_linearized_moes(model):
            target = self._linearize(module, self.config)
            entry = mapping[module]
            entry["restructures"].append(self)
            # Linearization consumes the entire original experts tree.
            for old in module.modules():
                mapping.pop(old, None)
            mapping[target] = entry
            model = replace_module_references(model, module, target)
        return model

    def restructure_and_transfer_sources(self, targets, device, offload_kwargs):
        for target, entry in targets.items():
            source = entry["source"]
            converted = self._linearize(source, self.config)
            for name, module in converted.named_modules():
                transfer_module_state(target.get_submodule(name), module)
            for child in source.modules():
                child._parameters.clear()
                child._buffers.clear()
            del entry["source"]

    @staticmethod
    def _linearize(source, config):
        source.apply(DecompressionRestructure._decompress)
        config = _experts_config(source, config)
        linear_experts_cls = LinearExperts2D.get_linear_experts_cls(type(source))
        return linear_experts_cls.from_experts_module(source, config)


def _experts_config(
    module: torch.nn.Module, config: PreTrainedConfig | None
) -> PreTrainedConfig:
    """Prefer a nested text config so fused experts construct with the right
    constructor (e.g. InklingExperts(InklingTextConfig)).
    """
    if (module_config := getattr(module, "config", None)) is not None:
        return module_config
    return _text_config(config)


def _text_config(config: PreTrainedConfig | None) -> PreTrainedConfig:
    if config is None:
        raise TypeError("MoE linearization requires a model config")
    get_text_config = getattr(config, "get_text_config", None)
    if callable(get_text_config):
        return get_text_config()
    return getattr(config, "text_config", config)


def get_linearized_moes(
    model: torch.nn.Module,
) -> list[tuple[str, LinearExperts2D]]:
    """
    Return all :class:`LinearExperts2D` modules in ``model`` (post-linearization).
    """
    return [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, LinearExperts2D)
    ]


def repack_moe(model: PreTrainedModel) -> PreTrainedModel:
    """
    Explicitly pack linearized :class:`LinearExperts2D` modules back into native
    fused 3D expert modules.

    Call this after linearization. Unquantized recipes (for example
    ``REAPPruningModifier`` only) and frozen quantized experts restore
    native fused Parameters, fusing extra qparams alongside ``weight``.
    If experts are already compressed (no dense ``weight``), nested packed
    projections are written instead. For compressed 3D checkpoints:

    ```python
    compressor.compress_model(model)
    repack_moe(model)
    model.save_pretrained(output_dir)
    ```

    Dense experts restore native fused Parameters. Compressed experts replace
    ``gate_up_proj`` / ``down_proj`` with serialization-only nested modules
    that own packed tensors and qparams so Transformers conversion mappings
    can emit native 3D keys. Compressed fused modules are not intended for
    fused expert forward.

    :param model: model containing linearized MoE layers to repack
    :return: the same model with fused expert modules restored
    """
    linearized = get_linearized_moes(model)
    if len(linearized) <= 0:
        return model

    for name, module in tqdm.tqdm(linearized, desc="Repacking experts"):
        fused = module.to_experts_module(_owning_config(model, name))
        model.set_submodule(name, fused)

    return model


def _owning_config(model: torch.nn.Module, name: str) -> PreTrainedConfig:
    """Return the config of the innermost :class:`PreTrainedModel` containing the
    module at ``name``. This is the config object transformers hands that
    sub-model's experts, and the one ``set_experts_implementation`` updates, so
    models with several MoE sub-models get the right config for each.
    """
    owner = model
    atoms = name.split(".")
    for depth in range(1, len(atoms)):
        submodule = model.get_submodule(".".join(atoms[:depth]))
        if isinstance(submodule, PreTrainedModel):
            owner = submodule
    return _text_config(getattr(owner, "config", None))


def get_non_linearized_moes(
    model: torch.nn.Module,
) -> list[tuple[str, torch.nn.Module]]:
    """
    Return all modules which are recognized to be experts layers. A module is recognized
    as an experts layer if it conforms to the `FusedExpertsProtocol` or is registered by
    `LinearExperts2D`.

    :param model: model with modules to check for experts
    :return: list of named modules which are recognized as experts layers
    """
    return [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, FusedExpertsProtocol)
        or LinearExperts2D.get_registration(module.__class__) is not None
    ]
