import datetime
import json
import os
import weakref
from contextlib import contextmanager
from functools import wraps

import torch
import torch.distributed as dist
from compressed_tensors import ModelCompressor, SparsityCompressionConfig
from compressed_tensors.compressors import decompress_module
from compressed_tensors.config import CompressionFormat
from compressed_tensors.distributed import is_source_process
from compressed_tensors.offload import (
    OffloadCache,
    from_accelerate,
    to_accelerate,
    unwrap_offload_forward,
)
from compressed_tensors.quantization import QuantizationConfig, QuantizationStatus
from compressed_tensors.quantization.lifecycle.initialize import (
    is_cached_attention_module,
)
from compressed_tensors.quantization.quant_config import _map_to_checkpoint_names
from compressed_tensors.quantization.utils import is_module_quantized
from compressed_tensors.utils import deprecated
from huggingface_hub import hf_hub_download
from loguru import logger
from transformers import PretrainedConfig, PreTrainedModel
from transformers.utils import http_user_agent

try:
    from compressed_tensors.utils.consolidate import consolidate_module_names
except ImportError:

    def consolidate_module_names(names: list[str]) -> list[str]:
        return names


from llmcompressor.core import active_session
from llmcompressor.modeling.restructures.moe.helpers import NUM_EXPERTS_CONFIG_KEYS
from llmcompressor.pytorch.model_load.helpers import copy_files_from_model_cache
from llmcompressor.sentinel import Sentinel
from llmcompressor.transformers.compression.mtp import (
    has_mtp_in_checkpoint,
    save_mtp_tensors,
    validate_mtp_copy_source,
)
from llmcompressor.transformers.utils import RECIPE_FILE_NAME
from llmcompressor.transformers.utils.helpers import infer_recipe_from_model_path
from llmcompressor.utils import getitem_fallbacks, hasitem_fallbacks
from llmcompressor.utils.transformers import get_embeddings

__all__ = ["modify_save_pretrained"]


def _set_exact_quantization_targets(model: PreTrainedModel, config: QuantizationConfig):
    """Keep checkpoint and recipe schemes distinct when their patterns overlap."""
    from compressed_tensors.modeling import IMPL_ATTR

    groups = []
    for name, module in model.named_modules():
        if not is_module_quantized(module) or (
            is_cached_attention_module(module) and not hasattr(module, IMPL_ATTR)
        ):
            continue
        scheme = module.quantization_scheme
        for group_scheme, names in groups:
            if scheme == group_scheme:
                names.append(name)
                break
        else:
            groups.append((scheme, [name]))

    config.config_groups = {
        f"group_{index}": scheme.model_copy(
            deep=True,
            update={
                "targets": consolidate_module_names(
                    _map_to_checkpoint_names(model, names)
                )
            },
        )
        for index, (scheme, names) in enumerate(groups)
    }


def _named_tensors(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    """Return a module's own (non-None) parameters and buffers keyed by name.

    ``None`` placeholders are skipped so e.g. a biasless ``lm_head`` (which still
    registers ``bias=None``) compares equal to an ``Embedding`` that has none.
    """
    names = list(module._parameters.keys()) + list(module._buffers.keys())
    tensors = {name: getattr(module, name) for name in names}
    return {name: tensor for name, tensor in tensors.items() if tensor is not None}


def _retie_embeddings(model: PreTrainedModel):
    """Re-tie input and output embeddings before saving so one shared table is
    written instead of a duplicate.

    Embeddings can end up as value-identical but separate tensors that defeat
    transformers' save-time de-duplication: offloading splits a tied weight into
    per-module parameters, and embeddings targeted for quantization are untied
    during calibration and compressed independently. Whenever the two embeddings
    hold exactly the same tensors they represent a single table, so point the
    output's at the input's and restore ``tie_word_embeddings``. Embeddings that
    differ -- quantized differently, or an untied model whose head has diverged
    -- are left untouched. Comparing the tensors themselves keeps this agnostic
    to the compression format (packed int, fp8, or dense).

    Args:
        model: The model about to be saved.
    """
    input_embed, output_embed = get_embeddings(model)
    if input_embed is None or output_embed is None or input_embed is output_embed:
        return

    input_tensors = _named_tensors(input_embed)
    output_tensors = _named_tensors(output_embed)
    if input_tensors.keys() != output_tensors.keys() or not all(
        torch.equal(input_tensors[name], output_tensors[name]) for name in input_tensors
    ):
        return

    # Share the input's storage so transformers' save-time de-duplication keeps a
    # single copy. ``disable_onloading`` makes the read and assignment go by
    # reference (a plain assignment to an offloaded module copies); it can be
    # dropped once compressed-tensors makes ``__setitem__`` a non-copying
    # replacement (vllm-project/compressed-tensors#709).
    with OffloadCache.disable_onloading():
        for name in input_tensors:
            setattr(output_embed, name, getattr(input_embed, name))

    config = getattr(model, "config", None)
    get_text_config = getattr(config, "get_text_config", None)
    text_config = get_text_config(decoder=True) if callable(get_text_config) else config
    if text_config is not None:
        text_config.tie_word_embeddings = True
    logger.info("Re-tied input/output embeddings; saving a single shared table.")


def modify_save_pretrained(model: PreTrainedModel):
    """
    Overrides a PreTrainedModel's save_pretrained() method with a wrapped version that
    supports compression. The new save_pretrained function performs the following saving
    operations:

    1. Saves the model state, potentially in a compressed format
    2. Saves the recipe, appending any current recipes to existing recipe files
    3. Copies any necessary python files and the generation config from the
       model cache
    """

    def save_pretrained_compressed(save_pretrained_method):
        if getattr(save_pretrained_method, "_overridden", False):
            # `model.save_pretrained` has already been replaced, return.
            return save_pretrained_method

        # Keep a weak reference to the model class and unbound save_pretrained
        # method so we can call the original
        model_ref = weakref.ref(save_pretrained_method.__self__)
        original_save_fn = save_pretrained_method.__func__
        model_class = model_ref().__class__
        del save_pretrained_method

        @wraps(original_save_fn)
        def save_pretrained_wrapper(
            save_directory: str,
            quantization_format: str | None = None,
            save_compressed: bool = True,
            **kwargs,
        ):
            """
            Wrapper around PreTrainedModel.save_pretrained(), adds functionality for
            saving models in a compressed format on disk. The compression format is
            saved to the model's config file

            :param save_directory: output directory to save model to
            :param quantization_format: optional compression format override. If none
                is provided, the compression format will be inferred from the model
            :param save_compressed: whether or not to compress the model. If true,
                weights will be compressed. Otherwise, weights will remain in full
                precision in the "FROZEN" state.
            :param kwargs: additional kwargs to pass on to model.save_pretrained
            """

            save_dir = save_directory
            kwargs.setdefault("max_shard_size", "20GB")

            source_mtp = None
            if has_mtp_in_checkpoint(model) and not hasattr(model, "mtp"):
                source_mtp = validate_mtp_copy_source(model)

            # without this, quantization format will be inferred from the model
            if not save_compressed and quantization_format is None:
                quantization_format = CompressionFormat.dense.value

            if not save_compressed and getattr(
                model, "_llmcompressor_preserved_checkpoint_quantization", False
            ):
                for module in model.modules():
                    status = getattr(module, "quantization_status", None)
                    if status == QuantizationStatus.COMPRESSED:
                        decompress_module(module, leave_decompressed=True)
                    if status in (
                        QuantizationStatus.COMPRESSED,
                        QuantizationStatus.DECOMPRESSED,
                    ):
                        module.quantization_status = QuantizationStatus.FROZEN
                        if hasattr(module, "weight_shape"):
                            delattr(module, "weight_shape")
                for module in model.modules():
                    if is_module_quantized(module):
                        scheme = module.quantization_scheme
                        scheme.format = CompressionFormat.dense
                        for base, args in (
                            ("weight", scheme.weights),
                            ("input", scheme.input_activations),
                            ("output", scheme.output_activations),
                        ):
                            scale = getattr(module, f"{base}_scale", None)
                            zp_name = f"{base}_zero_point"
                            if (
                                args is not None
                                and args.symmetric
                                and scale is not None
                                and not hasattr(module, zp_name)
                            ):
                                module.register_parameter(
                                    zp_name,
                                    torch.nn.Parameter(
                                        torch.zeros_like(scale, dtype=args.zp_dtype),
                                        requires_grad=False,
                                    ),
                                )

            # Use `ModelCompressor` to construct a quantization config
            compressor = ModelCompressor.from_pretrained_model(
                model, quantization_format=quantization_format
            )

            # Add expert sparsity to quantization config
            if hasattr(model, "_moe_sparsity_config"):
                compressor.quantization_config = _apply_expert_sparsity(
                    model, compressor.quantization_config
                )

            # TODO: remove use of `ModelCompressor` and instead rely on
            # modifiers and pipelines to perform layerwise compression
            if save_compressed:
                compressor.compress_model(model, skip_compressed=True)
                if getattr(
                    model, "_llmcompressor_preserved_checkpoint_quantization", False
                ):
                    # The compressor installs a whole-model decompression hook.
                    # Preserve per-module packed state during subsequent forwards.
                    from llmcompressor.modeling.restructures.decompression import (
                        DecompressionRestructure,
                    )

                    for module in model.modules():
                        if getattr(module, "quantization_status", None) == (
                            QuantizationStatus.COMPRESSED
                        ):
                            with unwrap_offload_forward(module):
                                DecompressionRestructure._wrap_compressed_forward(
                                    module
                                )
                    handle = getattr(model, "ct_decompress_hook", None)
                    if handle is not None:
                        handle.remove()
                        del model.ct_decompress_hook

            if compressor.quantization_config is not None and getattr(
                model, "_llmcompressor_preserved_checkpoint_quantization", False
            ):
                _set_exact_quantization_targets(model, compressor.quantization_config)

            # Re-tie input and output embeddings before offload conversion so a
            # shared table is written once. Offloading splits a tied weight into
            # separate params, and quantized embeddings are untied during
            # calibration; either way identical tensors would otherwise be saved
            # twice. Doing this before `to_accelerate` keeps accelerate's
            # tied-parameter bookkeeping consistent.
            _retie_embeddings(model)

            # convert to accelerate offloaded for optimal saving with transformers
            to_accelerate(model)

            with suspend_distributed_timeout():
                if is_source_process():
                    # save the complete model, including loaded MTP layers
                    original_save_fn.__get__(model, model_class)(save_dir, **kwargs)

                    # resave the config with original structure for vLLM
                    resave_config(model.config, save_dir)

                    # update config to reflect quantization
                    compressor.update_config(save_dir)

                    # update existing recipe
                    update_and_save_recipe(model.name_or_path, save_dir)

                    # copy python files and generation config from cache dir to
                    # save_path if any
                    copy_files_from_model_cache(model, save_dir)

                    if source_mtp is not None:
                        logger.info(
                            "Use load_context(load_mtp=True) to quantize MTP "
                            "when supported by Transformers."
                        )
                        save_mtp_tensors(model, save_dir, source_mtp=source_mtp)

            # convert back from accelerate to restore model to original form
            from_accelerate(model)

        save_pretrained_wrapper._overridden = True
        return save_pretrained_wrapper

    # wrap save_pretrained if not already
    if not getattr(model.save_pretrained, "_overridden", False):
        model.save_pretrained = save_pretrained_compressed(model.save_pretrained)


@deprecated("ModelCompressor.from_pretrained_model")
def get_model_compressor(
    model: torch.nn.Module,
    sparsity_config: SparsityCompressionConfig | None = None,
    quantization_format: str | None = None,
    save_compressed: bool = True,
    skip_sparsity_compression_stats: bool = True,
    disable_sparse_compression: bool = False,
):
    """
    Obtain the compressor based on the config and the quantization_format

    :param model: torch model
    :param sparsity_config: Sparsity Compression config
    :param quantization_format: Format that the model was quantized to.
        if not provivided, will be extrapolated from `infer_quantization_format`
    :param save_compressed: boolean representing to save in a compressed
        format
    :param skip_sparsity_compression_stats: bool allowing compression stats on std out
    :param disable_sparse_compression: bool to skip sparse compression
    """

    if (
        sparsity_config is not None
        or not skip_sparsity_compression_stats
        or disable_sparse_compression
    ):
        logger.warning(
            "Sparse compression is no longer supported by compressed-tensors"
        )

    if not save_compressed:
        if quantization_format not in (None, CompressionFormat.dense.value):
            raise ValueError(
                "A quantizatiom format was provided but "
                "save_compressed is set to False. "
                "A compression format can only be applied when "
                "saving the model compressed"
            )
        quantization_format = CompressionFormat.dense.value

    return ModelCompressor.from_pretrained_model(
        model,
        quantization_format=quantization_format,
    )


def update_and_save_recipe(model_stub: str, save_directory: str):
    """
    Save a recipe ontop of any existing recipe files located at model_stub

    :param model_stub: path to existing model or model stub which may contain an
        existing recipe
    :param save_directory: path to save combined existing recipe and current recipe
    """

    existing_recipe = infer_recipe_from_model_path(model_stub)

    recipe = active_session().lifecycle.recipe

    recipe_path = os.path.join(save_directory, RECIPE_FILE_NAME)
    recipe.yaml(file_path=recipe_path, existing_recipe_path=existing_recipe)


def _apply_expert_sparsity(
    model: PreTrainedModel, quant_config: QuantizationConfig | None
):
    """
    Pick up `model._moe_sparsity_config` which may be applied by a modifier, see
    `ExpertPruningModifierBase.on_finalize`.

    This lifecycle is hacky and should be replaced in the future
    """
    if quant_config is None:
        quant_config = QuantizationConfig(config_groups={})

    quant_config.moe_sparsity_config = model._moe_sparsity_config
    return quant_config


def resave_config(config: PretrainedConfig, save_dir: str):
    """
    Overwrite the config saved at ``save_dir`` with the original model config,
    patched with fields that llmcompressor has modified.

    Transformers regenerates ``config.json`` on save, which can introduce
    differences from the original model config (reordered/dropped/renamed
    fields). vLLM always supports loading the original model config, but only
    sometimes supports loading the transformers-serialized one. To stay
    compatible, this loads the original config file referenced by
    ``config._name_or_path``, overwrites only the fields that llmcompressor has
    changed (currently the expert-count fields in
    :data:`NUM_EXPERTS_CONFIG_KEYS`, which change under REAP expert pruning),
    and writes the result to ``save_dir/config.json``.

    :param config: the (possibly modified) model config, used both to locate the
        original config file and to source the patched field values
    :param save_dir: directory containing the ``config.json`` to overwrite
    """
    if not (name_or_path := getattr(config, "_name_or_path", "")):
        logger.warning(
            "Failed to find config._name_or_path. "
            "Keeping transformers-serialized config."
        )
        return

    config_path = os.path.join(name_or_path, "config.json")
    if not os.path.exists(config_path):
        try:
            config_path = hf_hub_download(
                repo_id=name_or_path,
                filename="config.json",
                revision=getattr(config, "_commit_hash", None),
                cache_dir=None,
                force_download=False,
                user_agent=http_user_agent(),
            )
        except Exception:
            logger.warning(
                "Failed to find config.json. "
                "Keeping the transformers-serialized config."
            )
            return

    try:
        with open(config_path, "r") as file:
            tgt_config: dict = json.load(file)
    except Exception:
        logger.warning(
            "Failed to load config.json. " "Keeping the transformers-serialized config."
        )
        return

    # modify config.json to reflect fields that llmcompressor has modified
    src_config = config.to_dict()
    src_text_config = src_config.get("text_config", src_config)
    tgt_text_config = tgt_config.get("text_config", tgt_config)

    def modify_text_config(attrs: list[str]) -> bool:
        _missing = Sentinel("_missing")
        src_value = getitem_fallbacks(src_text_config, attrs, _missing)
        tgt_key = hasitem_fallbacks(tgt_text_config, attrs, _missing)
        if src_value is not _missing:
            if tgt_key is not _missing:
                tgt_text_config[tgt_key] = src_value
            else:
                logger.warning(
                    f"Failed to find {attrs} key in original config. "
                    f"Please set {attrs} to {src_value}"
                )
                return False
        return True

    if not all(
        [
            modify_text_config(["tie_word_embeddings"]),
            modify_text_config(["torch_dtype", "dtype"]),
            modify_text_config(NUM_EXPERTS_CONFIG_KEYS),
        ]
    ):
        logger.warning(
            "Failed to modify config. Keeping the transformers-serialized config."
        )
        return

    save_path = os.path.join(save_dir, "config.json")
    with open(save_path, "w") as file:
        json.dump(tgt_config, file, indent=2, sort_keys=True)
    logger.info(f"Resaved original config with patched fields to {save_path}")


@contextmanager
def suspend_distributed_timeout(
    timeout: datetime.timedelta = datetime.timedelta(hours=3),
    current_group: dist.ProcessGroup | None = None,
):
    """
    Context manager that extends the timeout for distributed operations.

    Creates a temporary process group with an extended timeout to prevent
    timeout errors during long-running operations (e.g., model saving) in
    distributed training environments. The context manager synchronizes all
    processes before and after the operation using barriers.

    :param timeout: The extended timeout for the temporary process group.
        Defaults to 3 hours
    :param current_group: The current process group to synchronize. If None,
        defaults to dist.group.WORLD
    """
    if not dist.is_initialized():
        yield
        return

    if current_group is None:
        current_group = dist.group.WORLD
    suspend_group = dist.new_group(backend="gloo", timeout=timeout)

    try:
        dist.barrier(group=current_group)
        yield
    finally:
        dist.barrier(group=suspend_group)
        dist.barrier(group=current_group)
        dist.destroy_process_group(group=suspend_group)
