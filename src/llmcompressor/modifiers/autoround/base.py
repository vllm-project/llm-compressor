import os
import warnings
from contextlib import contextmanager
from typing import Any

import torch
import torch.nn as nn
from auto_round import AutoRound
from auto_round.schemes import PRESET_SCHEMES as AR_PRESET_SCHEMES
from auto_round.schemes import QuantizationScheme as ARQuantizationScheme
from auto_round.utils import check_to_quantized
from auto_round.wrapper import WrapperWALayer
from compressed_tensors.offload import get_execution_device, get_offloaded_device
from compressed_tensors.offload.cache.base import OffloadCache
from compressed_tensors.offload.module import offload_module, remove_module_offload
from compressed_tensors.quantization import (
    QuantizationMetadata,
    QuantizationScheme,
    QuantizationStrategy,
    enable_quantization,
)
from compressed_tensors.utils import align_module_device, match_named_modules
from loguru import logger
from pydantic import PrivateAttr
from torch.utils._pytree import tree_map

from llmcompressor.core import Event, State, active_session
from llmcompressor.modifiers import Modifier
from llmcompressor.modifiers.autoround.utils import (
    fix_attention_mask,
    get_local_gpu_group_size,
)
from llmcompressor.modifiers.quantization.calibration import apply_calibration_status
from llmcompressor.modifiers.quantization.quantization import QuantizationMixin
from llmcompressor.utils import targets_embeddings, untie_word_embeddings
from llmcompressor.utils.dev import get_main_device
from llmcompressor.utils.pytorch import infer_sequential_targets

__all__ = ["AutoRoundModifier", "fix_batch_if_needed"]


class _LLModelWrapper(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList()

    def forward(self, *args, **kwargs):
        for layer in self.layers:
            res = layer(*args, **kwargs)
        return res


class _PretrainModelWrapper(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = _LLModelWrapper()

    def forward(self, *args, **kwargs):
        return self.model(*args, **kwargs)


def _wrap_decoding_layer(layer: torch.nn.Module) -> _PretrainModelWrapper:
    wrapped_model = _PretrainModelWrapper()
    wrapped_model.model.layers.append(layer)
    first_param = next(layer.parameters())
    wrapped_model.dtype = first_param.dtype
    return wrapped_model


def fix_batch_if_needed(
    batch: dict[str, list[int] | list[list[int]]],
) -> dict[str, list[int] | list[list[int]]]:
    """
    Normalize custom calibration batches so their attention masks work with AutoRound.
    """
    attention_mask = batch.get("attention_mask")
    if attention_mask is None:
        return batch

    batch["attention_mask"] = fix_attention_mask(attention_mask).tolist()
    return batch


@contextmanager
def suspend_offloading(model: nn.Module):
    """
    Temporarily suspend offloading, allow AutoRound to take over device movement
    """
    offloading_info = dict()
    for name, module in model.named_modules():
        if not isinstance(module._parameters, OffloadCache):
            continue
        offloading_info[name] = (
            get_execution_device(module),
            get_offloaded_device(module),
        )
        remove_module_offload(module, onload_tensors=True)

    yield

    for name, module in model.named_modules():
        if name not in offloading_info:
            continue
        offload_module(module, *offloading_info[name])


class AutoRoundModifier(Modifier, QuantizationMixin):
    """
    Implements the AutoRound algorithm from https://aclanthology.org/2024.findings-emnlp.662.pdf.
    This modifier leverages signed gradient descent (SignSGD) optimizer and
    block-wise loss to optimize rounding values and weight clipping in a few steps.

    Sample yaml:

    ```yaml
    test_stage:
      modifiers:
        AutoRoundModifier:
          iters: 200
          config_groups:
            group_0:
              targets:
                - "Linear"
              input_activations: null
              output_activations: null
              weights:
                num_bits: 4
                type: "int"
                symmetric: true
                strategy: group
                group_size: 128
    ```

    Lifecycle:

    - on_initialize
        - apply config to model
    - on_calibration_start
        - add input capture hooks to decoding layers
        - force propagate_error=False in the dataset arguments held by state
    - on_sequential_epoch_end
        - apply_autoround
        - post_autoround_cleanup
    - on_calibration_end
        - remove_hooks()
        - model.apply(freeze_module_quantization)

    :param config_groups: dictionary specifying quantization schemes to apply to target
        modules. Modules not matching a scheme target will NOT be quantized.
    :param targets: list of layer names to quantize if a scheme is provided. Defaults
        to Linear layers
    :param ignore: optional list of module class names or submodule names to not
        quantize even if they match a target in config_groups. Defaults to empty list.
    :param scheme: a single quantization scheme to apply to the model. This is a
        dictionary that supports all keys from QuantizationScheme except targets, which
        will be set to the targets parameter set at the modifier level.
    :param iters: number of tuning iterations per block (decoding layer). Higher values
        typically improve accuracy at the cost of longer tuning time. Defaults to 200.
    :param enable_torch_compile: whether to enable `torch.compile` to accelerate the
        tuning loop. Defaults to True. **Disable for multi-GPU DDP with large models**:
        per-rank compilation time can vary by 10+ minutes on 100B+ models, causing other
        ranks to time out on NCCL collectives while waiting for the slow rank.
    :param batch_size: calibration/tuning batch size used by AutoRound when optimizing
        rounding/clipping parameters. Larger values can improve stability but require
        more memory. Defaults to 8.
    :param device_ids: optional device map string for layer dispatch during tuning.
        Examples: "0,1" for cuda:0 and cuda:1, or "auto" to use all available GPUs.
        When None, no dispatching occurs and the model remains on its current device.
        Defaults to None.
    """

    requires_calibration_data: bool = True

    # AutoRound modifier arguments
    iters: int = 200
    enable_torch_compile: bool = True
    batch_size: int = 8
    lr: float | None = None
    device_ids: str | None = None
    disable_opt_rtn: bool = False

    # private variables
    _all_module_input: dict[str, list[tuple]] = PrivateAttr(default_factory=dict)
    _q_input: torch.Tensor | None = PrivateAttr(default=None)
    _capture_hooks: dict[str, Any] = PrivateAttr(default_factory=dict)
    # modules inside the decoding layers AutoRound tunes
    _decoding_layer_modules: set[torch.nn.Module] = PrivateAttr(default_factory=set)

    def on_initialize(self, state: State, **kwargs) -> bool:
        """
        Initialize the model state for quantization and calibration.

        :param state: session state storing input model and calibration data
        """
        # apply config to model and prepare calibration hooks.
        # Wrap in disable_onloading to suppress DistributedCPUCache's
        # per-param broadcast+barrier when creating quant params (scale,
        # zero_point). With LLMCOMPRESSOR_GPUS_PER_GROUP > 1, modules have varying GPU
        # execution devices, causing GPU→CPU copy timing to vary between
        # ranks → broadcast deadlock. Quant params are deterministic —
        # each rank computes identical values, no sync needed.
        if QuantizationMixin.has_config(self):
            from compressed_tensors.offload import disable_onloading

            with disable_onloading():
                QuantizationMixin.initialize_quantization(self, state)

        # prepare module names
        self._add_temporary_names(state.model)
        # freeze all model parameters
        for _, param in state.model.named_parameters():
            param.requires_grad_(False)

        self._sequential_targets = infer_sequential_targets(
            state.model, sequential_targets=kwargs.get("sequential_targets")
        )
        self._decoding_layer_modules = {
            module
            for _, layer in state.model.named_modules()
            if self._is_decoding_layer(layer)
            for module in layer.modules()
        }

        return True

    def start_calibration(self, model: torch.nn.Module):
        """
        Register activation calibration hooks and enable quantization as we calibrate

        :param model: model to prepare for calibration
        """
        targets = match_named_modules(model, self.targets, self.ignore)
        if targets_embeddings(model, targets):
            untie_word_embeddings(model)

        for _, module in match_named_modules(model, self.targets, self.ignore):
            # skip register observers for auto-round
            apply_calibration_status(module)

        model.apply(enable_quantization)  # quantize at the same time as calibrate

    def input_capture_hook(self, module, args, kwargs):
        name = module._tmp_name
        # Immediately offload to CPU so captured inputs don't accumulate on GPU.
        # auto_round's block_forward (compressors/utils.py) handles per-batch CPU->GPU
        # transfer, so no device mismatch occurs during optimization.
        # tree_map handles nested structures (lists/dicts of tensors) robustly.
        cpu_args = tree_map(
            lambda x: x.detach().cpu() if isinstance(x, torch.Tensor) else x, args
        )
        cpu_kwargs = tree_map(
            lambda x: x.detach().cpu() if isinstance(x, torch.Tensor) else x, kwargs
        )
        self._all_module_input.setdefault(name, []).append((cpu_args, cpu_kwargs))

    def on_calibration_start(self, state: State, event: Event, **kwargs):
        # register quantization calibration hooks
        # assume quantization has been initialized by this modifier or one before it
        self.start_calibration(state.model)

        # AutoRound optimizes each layer independently using its own forward
        # passes, so quantization error must not be propagated between layers
        # during the calibration stage. Permanently disable it in the dataset
        # arguments held by state (a copy of the user's arguments, which the
        # pipelines also run with), so that the sequential pipeline skips its
        # quantized-output pass and its cached unquantized activations can be
        # reused as the FP16 reference outputs for each block
        dataset_args = state.dataset_args
        if dataset_args is not None and dataset_args.propagate_error:
            warnings.warn(
                "AutoRoundModifier optimizes each layer independently using its "
                "own forward passes, so quantization error should not be "
                "propagated between sequential layers. Overriding "
                "propagate_error=True with propagate_error=False for this "
                "calibration run.",
                UserWarning,
            )
            dataset_args.propagate_error = False

        for _, module in state.model.named_modules():
            if self._is_decoding_layer(module):
                handle = self.register_hook(
                    module, self.input_capture_hook, "forward_pre", with_kwargs=True
                )
                self._capture_hooks[module._tmp_name] = handle

    def on_sequential_epoch_end(
        self,
        state: State,
        event: Event,
        modules: dict[str, torch.nn.Module],
        **kwargs,
    ):
        self.apply_autoround(state, modules)
        self.post_autoround_cleanup()

    def apply_autoround(self, state, modules):
        """
        Applies AutoRound quantization tuning on the current decoding layer.

        The tuning logic is as follows:
        for iter in range(iters):
            quant_output = forward(layer, cached_inputs)
            loss = mse_loss(quant_output, original_output)
            loss.backward()
            optimizer.step()
            if loss < best_loss:
                best_params = update_params(layer)

        For more details, please refer to the AutoRound repository:
        https://github.com/intel/auto-round/
        """
        modules = modules or {}

        decoding_layers = [m for m in modules.values() if self._is_decoding_layer(m)]
        if len(decoding_layers) == 0:
            return
        if len(decoding_layers) != 1:
            raise ValueError(
                "Only one decoding layer is expected in the subgraph modules, "
                f"found {len(decoding_layers)}."
            )
        decoding_layer = decoding_layers[0]

        logger.info("Applying AutoRound on layer {}", decoding_layer._tmp_name)

        # Build wrapped_model for AutoRound initialization
        wrapped_model = _wrap_decoding_layer(decoding_layer)
        wrapped_model.name_or_path = state.model.name_or_path
        wrapped_model.config = state.model.config

        # Build kwargs for AutoRound initialization
        ar_quant_scheme = self._mapping_config_to_autoround()
        layer_config = self._build_layer_config_for_autoround(wrapped_model)
        ignore_layers = self.get_unquantized_layer_names(decoding_layer)
        kwargs = {
            "tokenizer": "",  # A placeholder
            "scheme": ar_quant_scheme,
            "layer_config": layer_config or None,
            "iters": self.iters,
            "lr": self.lr,
            "enable_torch_compile": self.enable_torch_compile,
            "batch_size": self.batch_size,
            "device_map": self.device_ids,
            "ignore_layers": ",".join(ignore_layers) if ignore_layers else "",
            "disable_opt_rtn": self.disable_opt_rtn,
            # Keep fp_outputs and best_params on CPU so that the previous block's
            # cache_device tensors don't accumulate on GPU between blocks.
            "low_gpu_mem_usage": True,
        }

        llmc_registered_qparams = self._preprocess_qparams(decoding_layer)
        with (
            torch.enable_grad(),
            align_module_device(decoding_layer),
            suspend_offloading(wrapped_model),
        ):
            self._update_device_map_for_dp(kwargs)
            ar = AutoRound(
                model=wrapped_model,
                **kwargs,
            )
            ar.configure_layer_config(enable_gguf_official_mixed=False)
            ar.batch_dim = 0
            first_param = next(decoding_layer.parameters())
            device = first_param.device
            # Remove this layer's input-capture hook before optimization begins
            # so subsequent forward passes during the SignSGD loop do not
            # re-populate _all_module_input with hidden_states tensors.
            layer_name = decoding_layer._tmp_name
            if layer_name in self._capture_hooks:
                self.remove_hooks({self._capture_hooks.pop(layer_name)})
            cur_inputs = self._all_module_input.pop(layer_name, None)
            if not cur_inputs:
                raise RuntimeError(
                    f"No calibration inputs captured for layer {layer_name}. "
                    "This can happen if calibration data is missing or the "
                    "forward pass did not execute for this layer."
                )
            cur_inputs, padded_masks = self._pad_captured_inputs(cur_inputs)
            self._set_attention_masks(
                ar, decoding_layer, cur_inputs, padded_masks=padded_masks
            )
            decoding_layer.tuning_device = device
            # Only hand device placement to AutoRound when the caller explicitly
            # requested it or when a rank is configured to use a local GPU group.
            auto_offload = False
            needs_multi_gpu = (
                self.device_ids is not None or get_local_gpu_group_size() > 1
            )
            if needs_multi_gpu:
                # Let AutoRound own placement within the rank-local GPU group.
                device = get_main_device()
                decoding_layer.to("cpu")
                auto_offload = True
            elif torch.distributed.is_initialized():
                # Standard DDP (1 GPU per rank): pre-load the block onto the rank's
                # local GPU before quantize_block is called.  auto_round 0.14.2+
                # calls _move_block_to_device inside setup_ddp_if_needed_, which
                # triggers a slow reload when the block was evicted from page cache
                # during the sequential calibration pass.
                # Moving it here makes that call a no-op.
                # Use current_device_index() (local GPU index) rather than global
                # rank to avoid invalid device ordinal errors on multi-node setups.
                if hasattr(torch, "accelerator") and torch.accelerator.is_available():
                    device = torch.device(
                        torch.accelerator.current_accelerator().type,
                        torch.accelerator.current_device_index(),
                    )
                else:
                    device = torch.device("cpu")
                decoding_layer.to(device)

            # cur_inputs remain on CPU; auto_round's block_forward handles
            # per-batch CPU->GPU transfer automatically.
            ar_inputs = [((args, kwargs),) for args, kwargs in cur_inputs]

            # Read FP16 reference outputs from IntermediatesCache if the sequential
            # pipeline exposed them via state and no error-propagation pass ran.
            # This modifier forces propagate_error=False at calibration start,
            # but when log_sequential_error=True the activations cache does NOT
            # hold the current subgraph's outputs at sequential_epoch_end time
            # (pass 1 defers the update to pass 2), so AutoRound must fall back
            # to collect_reference in that case as well.
            _state = active_session().state
            _seq_activations = getattr(_state, "sequential_activations", None)
            _dataset_args = getattr(_state, "dataset_args", None)
            _propagate_error = _dataset_args is None or (
                _dataset_args.propagate_error or _dataset_args.log_sequential_error
            )
            _fp_ref = None
            if _seq_activations is not None and not _propagate_error:
                _HIDDEN_STATE_KEYS = {"hidden_states", "inputs_embeds"}
                _refs = []
                _num_batches = min(
                    len(cur_inputs), len(_seq_activations.batch_intermediates)
                )
                for _b in range(_num_batches):
                    _batch = _seq_activations.batch_intermediates[_b]
                    # Name match: prefer standard hidden_states / inputs_embeds keys.
                    _found = next(
                        (
                            _batch[n].value
                            for n in _batch
                            if n in _HIDDEN_STATE_KEYS
                            and isinstance(_batch[n].value, torch.Tensor)
                        ),
                        None,
                    )
                    if _found is not None:
                        _refs.append(_found)
                if len(_refs) == len(cur_inputs):
                    _fp_ref = _refs

            q_input, _ = ar.quantize_block(
                block=decoding_layer,
                inputs=ar_inputs,
                q_input=self._q_input,
                device=str(device),
                auto_offload=auto_offload,
                reference_output=_fp_ref,
            )
            self._q_input = q_input

            decoding_layer = self._unwrapper_quantized_layer(decoding_layer)

        decoding_layer.eval()
        # Update offload parameters and remove temporary attributes
        self._postprocess_qparams(decoding_layer, llmc_registered_qparams)

    def post_autoround_cleanup(self):
        self._all_module_input.clear()
        # Release cached GPU memory back to the driver so the next block starts
        # with a clean allocator state (avoids cross-block fragmentation).
        if hasattr(torch, "accelerator") and torch.accelerator.is_available():
            device_type = torch.accelerator.current_accelerator().type
            device_module = getattr(torch, device_type, None)
            if device_module is not None and hasattr(device_module, "empty_cache"):
                device_module.empty_cache()

    def on_calibration_end(self, state: State, event: Event, **kwargs):
        """
        Finish calibrating by removing observers and calibration hooks
        """
        QuantizationMixin.end_calibration(self, state.model)
        self._remove_temporary_names(state.model)
        self.remove_hooks()
        self._q_input = None
        self._capture_hooks.clear()

    def estimate_sequential_memory(
        self, module: torch.nn.Module, num_tokens: int
    ) -> tuple[int, int]:
        """
        Estimate the quantized block output handed to the next decoding layer,
        which is held between subgraphs (held), and the activation memory of
        AutoRound's tuning loop, which re-runs the decoding layer's forward and
        backward on the captured calibration inputs (scratch). Captured inputs
        are moved to the cpu as they are captured, and AutoRound keeps its
        reference outputs and best parameters on the cpu, so they are not
        counted; the rounding values it optimizes and their optimizer state are
        small next to activations and are not counted either

        :param module: module belonging to the subgraph being calibrated
        :param num_tokens: number of calibration tokens, including padding
        :return: tuple of (held, scratch) bytes
        """
        if module not in self._decoding_layer_modules:
            return 0, 0

        if self._is_decoding_layer(module):
            first_linear = next(
                (
                    submodule
                    for submodule in module.modules()
                    if isinstance(submodule, torch.nn.Linear)
                ),
                None,
            )
            if first_linear is None:
                return 0, 0

            # the quantized output passed as the next layer's input
            batch = (
                num_tokens
                * first_linear.in_features
                * first_linear.weight.dtype.itemsize
            )
            return batch, 0

        if isinstance(module, torch.nn.Linear):
            # each tuning step concatenates up to `batch_size` captured batches
            # along the batch dimension, and the backward pass materializes
            # gradient buffers comparable to the forward activations
            activation = num_tokens * module.out_features * module.weight.dtype.itemsize
            return 0, 2 * self.batch_size * activation

        return 0, 0

    def get_unquantized_layer_names(self, wrapped_model: torch.nn.Module) -> list[str]:
        unquantized_layers = []

        for name, module in match_named_modules(wrapped_model, self.resolved_targets):
            if getattr(module, "quantization_scheme", None) is None:
                unquantized_layers.append(name)
        return unquantized_layers

    def _match_autoround_targets(self, model: torch.nn.Module) -> set[torch.nn.Module]:
        """
        Modules within ``model`` that this modifier's own `resolved_targets`/
        `ignore` match. Used to distinguish AutoRound's own target modules
        from modules quantized by other modifiers.

        Returned as a set of module identities (not names), since callers may
        need to match these targets against a model whose module names differ
        (e.g. a re-parented/wrapped copy of the same submodules).
        """
        return {
            module
            for _, module in match_named_modules(
                model, self.resolved_targets, self.ignore
            )
        }

    def _update_device_map_for_dp(self, ar_kwargs):
        if torch.distributed.is_initialized():
            if self.device_ids is not None:
                return  # user explicitly set device_ids, respect it
            gpus_per_group = get_local_gpu_group_size()
            if gpus_per_group > 1:
                local_rank = int(os.environ.get("LOCAL_RANK", "0"))
                start_gpu = local_rank * gpus_per_group
                ar_kwargs["device_map"] = ",".join(
                    str(start_gpu + i) for i in range(gpus_per_group)
                )
            else:
                if hasattr(torch, "accelerator") and torch.accelerator.is_available():
                    device_index = torch.accelerator.current_device_index()
                    ar_kwargs["device_map"] = (
                        f"{torch.accelerator.current_accelerator().type}:{device_index}"
                    )
                else:
                    ar_kwargs["device_map"] = "cpu"

    def _unwrapper_quantized_layer(self, model: torch.nn.Module):
        # auto-round will return WrapperWALayer if activation is quantized
        for name, module in model.named_modules():
            if isinstance(module, WrapperWALayer):
                if "." in name:
                    parent, child = name.rsplit(".", maxsplit=1)
                    parent = model.get_submodule(parent)
                    setattr(parent, child, module.orig_layer)
                else:
                    # It's a top-level module
                    setattr(model, name, module.orig_layer)
        return model

    def _add_temporary_names(self, model: torch.nn.Module):
        for name, mod in model.named_modules():
            mod._tmp_name = name

    def _remove_temporary_names(self, model: torch.nn.Module):
        for _, mod in model.named_modules():
            if hasattr(mod, "_tmp_name"):
                del mod._tmp_name

    def _is_decoding_layer(self, module: torch.nn.Module) -> bool:
        return module.__class__.__name__ in self._sequential_targets

    def _preprocess_qparams(self, model):
        """
        Collect and remove quantization parameters registered by LLMC.

        This prevents naming or state conflicts with AutoRound during quantization.
        """
        llmc_registered_qparams = {}
        for name, module in model.named_modules():
            for key in QuantizationMetadata.all_qparam_names():
                if hasattr(module, key):
                    if name not in llmc_registered_qparams:
                        llmc_registered_qparams[name] = {}
                    llmc_registered_qparams[name][key] = getattr(module, key).clone()
            QuantizationMetadata.clear_all_qparams(module)
        return llmc_registered_qparams

    def _postprocess_qparams(
        self,
        model: torch.nn.Module,
        llmc_registered_qparams: dict[str, dict[str, torch.Tensor]],
    ):
        """Mapping qparam name from AutoRound to LLMC and register qparams in model."""
        qparams_mapping = {
            # AutoRound parameter name: LLMCompressor parameter name
            "scale": "weight_scale",
            "act_scale": "input_scale",
            "weight_global_scale": "weight_global_scale",
            "act_max": "input_global_scale",
        }

        AUTOROUND_QPARAM_NAMES = (
            "scale",
            "act_scale",
            "weight_global_scale",
            "act_max",
        )

        def _clear_layer_quantization_metadata(module: torch.nn.Module) -> bool:
            """Clear LLMC and AutoRound quantization metadata from a module."""
            cleared_scheme = False
            if hasattr(module, "quantization_scheme"):
                cleared_scheme = True

            QuantizationMetadata.clear_quantization(module)

            for ar_param_name in AUTOROUND_QPARAM_NAMES:
                if hasattr(module, ar_param_name):
                    delattr(module, ar_param_name)

            return cleared_scheme

        # Update offload parameters and remove temporary attributes
        autoround_targets = self._match_autoround_targets(model)
        for name, module in model.named_modules():
            # Apply AutoRound's quantization decision only to its target modules.
            is_autoround_target = module in autoround_targets
            if is_autoround_target:
                # Respect AutoRound's final layer decision: if a layer is set
                # back to full precision (bits/act_bits > 8), do not restore
                # legacy LLMC qparams, otherwise the layer can look quantized
                # again.
                layer_should_be_quantized = check_to_quantized(module)
                if not layer_should_be_quantized:
                    _clear_layer_quantization_metadata(module)
                    continue

            # Mapping qparams from AutoRound to LLMC naming
            for ar_param_name, llmc_param_name in qparams_mapping.items():
                if hasattr(
                    module, ar_param_name
                ) and llmc_param_name in llmc_registered_qparams.get(name, {}):
                    # Get AutoRound param value
                    ar_value = getattr(module, ar_param_name)
                    if ar_value is None:
                        continue
                    if self.scheme in ("MXFP4", "MXFP8") and ar_param_name == "scale":
                        # Convert log2 scale back to normal scale for MXFP4 and MXFP8
                        ar_value = torch.exp2(ar_value.float())
                    if not isinstance(ar_value, torch.Tensor):
                        ar_value = torch.tensor(ar_value)
                    # Handle a special case that act_max -> input_global_scale
                    if ar_param_name == "act_max" and self.scheme == "NVFP4":
                        from auto_round.data_type.nvfp import (
                            FLOAT4_E2M1_MAX,
                            FLOAT8_E4M3_MAX,
                            get_reciprocal,
                        )

                        ar_value = (
                            FLOAT8_E4M3_MAX * FLOAT4_E2M1_MAX * get_reciprocal(ar_value)
                        )
                    # Align shape, dtype and device with LLMC registered qparams
                    llmc_value = llmc_registered_qparams[name][llmc_param_name]
                    ar_value = (
                        ar_value.to(llmc_value.dtype)
                        .to(llmc_value.device)
                        .reshape(llmc_value.shape)
                    )
                    # Register to LLMC
                    param_value = torch.nn.Parameter(ar_value, requires_grad=False)
                    delattr(module, ar_param_name)
                    module.register_parameter(llmc_param_name, param_value)

            # Set place holder for other qparams.
            if name in llmc_registered_qparams:
                for qparam_name in llmc_registered_qparams[name]:
                    if not hasattr(module, qparam_name):
                        param_value = torch.nn.Parameter(
                            llmc_registered_qparams[name][qparam_name],
                            requires_grad=False,
                        )
                        module.register_parameter(qparam_name, param_value)

    def _get_default_quant_scheme(self) -> QuantizationScheme:
        resolved_config = self.resolve_quantization_config()
        for scheme in resolved_config.config_groups.values():
            if not isinstance(scheme, QuantizationScheme):
                raise TypeError(f"Expected QuantizationScheme, got {type(scheme)}")
            return scheme

        raise ValueError("AutoRoundModifier requires at least one quantization scheme")

    def _quant_scheme_to_autoround_config(
        self, quant_scheme: QuantizationScheme
    ) -> dict:
        weight_args = quant_scheme.weights
        activation_args = quant_scheme.input_activations
        assert quant_scheme.output_activations is None, (
            "Output activation quantization is not supported in AutoRoundModifier, "
            f"got {quant_scheme.output_activations}"
        )
        group_size = weight_args.group_size
        data_type = weight_args.type
        if hasattr(data_type, "value"):
            data_type = data_type.value
        if group_size is None:
            if weight_args.strategy == QuantizationStrategy.CHANNEL:
                group_size = -1
            elif weight_args.strategy == QuantizationStrategy.TENSOR:
                group_size = 0
            elif weight_args.strategy == QuantizationStrategy.BLOCK:
                group_size = tuple(weight_args.block_structure)
            else:
                raise ValueError(
                    "AutoRoundModifier only supports channel-wise, tensor-wise, "
                    "and block-wise weight quantization"
                )

        if data_type == "float":
            data_type = "fp"

        if activation_args is None:
            act_bits = 16
            act_group_size = None
            act_symmetric = None
            act_dynamic = None
            act_data_type = None
        else:
            act_dynamic = activation_args.dynamic
            act_group_size = activation_args.group_size
            act_symmetric = activation_args.symmetric
            act_bits = activation_args.num_bits

            # activation is quantized dynamically, skip collecting scale in auto-round
            if act_dynamic:
                act_bits = 16

            act_data_type = activation_args.type
            if hasattr(act_data_type, "value"):
                act_data_type = act_data_type.value
            if act_group_size is None:
                if activation_args.strategy in [
                    QuantizationStrategy.GROUP,
                    QuantizationStrategy.CHANNEL,
                    QuantizationStrategy.TOKEN,
                    QuantizationStrategy.TENSOR_GROUP,
                ]:
                    act_group_size = -1
                elif activation_args.strategy == QuantizationStrategy.TENSOR:
                    act_group_size = 0
                else:
                    raise ValueError(
                        f"{activation_args.strategy} is not supported "
                        "in AutoRoundModifier"
                    )

            if act_data_type == "float":
                act_data_type = "fp"

        return {
            "bits": weight_args.num_bits,
            "sym": weight_args.symmetric,
            "group_size": group_size,
            "data_type": data_type,
            "act_bits": act_bits,
            "act_group_size": act_group_size,
            "act_sym": act_symmetric,
            "act_dynamic": act_dynamic,
            "act_data_type": act_data_type,
        }

    def _mapping_config_to_autoround(self):
        if isinstance(self.scheme, str):
            scheme_name = self.scheme.upper()
            if scheme_name in AR_PRESET_SCHEMES:
                return scheme_name

        quant_scheme = self._get_default_quant_scheme()

        # Fall back to an explicit scheme conversion for compressed-tensors presets
        # that AutoRound does not expose directly, such as W7A16.
        return ARQuantizationScheme(
            **self._quant_scheme_to_autoround_config(quant_scheme)
        )

    def _build_layer_config_for_autoround(
        self, wrapped_model: torch.nn.Module
    ) -> dict[str, dict]:
        default_quant_scheme = self._get_default_quant_scheme()
        default_config = self._quant_scheme_to_autoround_config(default_quant_scheme)
        layer_config: dict[str, dict] = {}

        # Resolve targets against the original (unwrapped) decoding layer:
        # names inside `wrapped_model` are prefixed (e.g.
        # "model.layers.0.q_proj"), so exact-name targets like "q_proj" would
        # otherwise fail to match. Module identity is preserved across
        # wrapping, so match by identity instead of by name.
        decoding_layer = wrapped_model.model.layers[0]
        autoround_targets = self._match_autoround_targets(decoding_layer)

        for name, module in wrapped_model.named_modules():
            if module not in autoround_targets:
                continue

            quant_scheme = getattr(module, "quantization_scheme", None)
            # KV-cache-only schemes quantize module outputs and intentionally have
            # no weight arguments. They are handled by QuantizationModifier, not
            # AutoRound's weight-quantization layer configuration.
            if quant_scheme is None:
                continue
            if (
                isinstance(quant_scheme, QuantizationScheme)
                and quant_scheme.weights is None
            ):
                continue

            if not isinstance(quant_scheme, QuantizationScheme):
                raise TypeError(
                    f"Expected QuantizationScheme, got {type(quant_scheme)}"
                )

            layer_scheme = self._quant_scheme_to_autoround_config(quant_scheme)
            if layer_scheme != default_config:
                layer_config[name] = layer_scheme

        return layer_config

    @staticmethod
    def _hidden_states_seq_len(args: tuple) -> int | None:
        """Sequence length of a captured decoding-layer call, or None if unknown."""
        if not args or not isinstance(args[0], torch.Tensor) or args[0].ndim < 2:
            return None
        return args[0].shape[1]

    @staticmethod
    def _pad_seq_dims(value: Any, seq_len: int, max_seq: int, pad_value: float) -> Any:
        """
        Right-pad the sequence dimension of captured tensors up to ``max_seq``.

        The sequence dimension is taken to be dim 0 for 1-D tensors (e.g.
        ``cache_position``) and dim 1 otherwise (e.g. ``hidden_states`` of shape
        ``[batch, seq, hidden]`` or the ``(cos, sin)`` position embeddings), matching
        the decoding-layer input layout. Tensors whose sequence dim does not equal
        ``seq_len`` (and non-tensor leaves) are returned unchanged. Recurses through
        nested tuples/lists/dicts so grouped tensors are padded consistently.
        """
        pad = max_seq - seq_len
        if pad <= 0:
            return value

        def _pad(x: Any) -> Any:
            if isinstance(x, torch.Tensor) and x.ndim >= 1:
                dim = 0 if x.ndim == 1 else 1
                if x.shape[dim] == seq_len:
                    block_shape = list(x.shape)
                    block_shape[dim] = pad
                    block = x.new_full(block_shape, pad_value)
                    return torch.cat([x, block], dim=dim)
            return x

        return tree_map(_pad, value)

    def _pad_captured_inputs(
        self, captured_inputs: list[tuple[tuple, dict]]
    ) -> tuple[list[tuple[tuple, dict]], list[torch.Tensor] | None]:
        """
        Right-pad captured decoding-layer inputs to a common sequence length.

        AutoRound batches calibration samples together (concatenating along the batch
        dimension), which requires every sample to share the same sequence length.
        Since calibration data is no longer padded to a fixed ``max_seq_length`` by
        default, captured samples may have differing lengths. Right-padding is safe
        because causal attention prevents valid positions from attending to trailing
        pad positions, and the returned validity masks exclude pad positions from
        AutoRound's tuning loss.

        :param captured_inputs: list of ``(args, kwargs)`` captured from the layer
        :return: ``(padded_inputs, attention_masks)`` where ``attention_masks`` is a
            list of ``[1, max_seq]`` validity masks, or ``None`` when no padding was
            required (in which case any originally-captured masks should be used)
        """
        seq_lens = [self._hidden_states_seq_len(args) for args, _ in captured_inputs]
        if any(length is None for length in seq_lens):
            # Unable to infer sequence length; leave inputs untouched
            return captured_inputs, None

        max_seq = max(seq_lens)
        if all(length == max_seq for length in seq_lens):
            # Already uniform, no padding needed
            return captured_inputs, None

        padded_inputs = []
        attention_masks = []
        for (args, kwargs), seq_len in zip(captured_inputs, seq_lens):
            padded_args = tuple(
                self._pad_seq_dims(arg, seq_len, max_seq, 0.0) for arg in args
            )
            padded_kwargs = {}
            for key, value in kwargs.items():
                if key == "past_key_values":
                    # caches are not batched/concatenated by AutoRound
                    padded_kwargs[key] = value
                elif key == "attention_mask":
                    padded_kwargs[key] = self._pad_attention_mask(
                        value, seq_len, max_seq
                    )
                else:
                    padded_kwargs[key] = self._pad_seq_dims(
                        value, seq_len, max_seq, 0.0
                    )
            padded_inputs.append((padded_args, padded_kwargs))

            mask = torch.ones((1, max_seq), dtype=torch.long)
            mask[:, seq_len:] = 0
            attention_masks.append(mask)

        return padded_inputs, attention_masks

    @staticmethod
    def _pad_attention_mask(mask: Any, seq_len: int, max_seq: int) -> Any:
        """
        Right-pad a captured attention mask to ``max_seq`` along its sequence dims.

        Boolean/integer masks (``[batch, seq]``) are padded with ``0`` to mark the new
        positions as padding. Float causal masks (``[batch, heads, q, k]``) are padded
        with the dtype minimum along the key (last) dimension so valid queries cannot
        attend to pad keys, and with ``0`` along any other sequence dimension so pad
        query rows do not become fully-masked (which would produce NaNs).
        """
        if not isinstance(mask, torch.Tensor) or (max_seq - seq_len) <= 0:
            return mask

        if not mask.is_floating_point():
            return AutoRoundModifier._pad_seq_dims(mask, seq_len, max_seq, 0.0)

        out = mask
        min_value = torch.finfo(mask.dtype).min
        for dim in range(out.ndim):
            if out.shape[dim] == seq_len:
                pad_value = min_value if dim == out.ndim - 1 else 0.0
                block_shape = list(out.shape)
                block_shape[dim] = max_seq - seq_len
                block = out.new_full(block_shape, pad_value)
                out = torch.cat([out, block], dim=dim)
        return out

    def _set_attention_masks(
        self,
        autoround: AutoRound,
        block: torch.nn.Module,
        captured_inputs: list[tuple[tuple, dict]],
        padded_masks: list[torch.Tensor] | None = None,
    ):
        import inspect

        # When inputs were right-padded to a common length, use the validity masks
        # produced during padding so AutoRound excludes pad positions from its loss.
        if padded_masks is not None:
            autoround.attention_mask = [
                fix_attention_mask(mask) for mask in padded_masks
            ]
            return

        sig = inspect.signature(block.forward)
        attention_masks = []
        for args, kwargs in captured_inputs:
            try:
                bound = sig.bind_partial(*args, **kwargs)
                mask = bound.arguments.get("attention_mask")
            except TypeError:
                mask = kwargs.get("attention_mask")
            if mask is not None:
                attention_masks.append(fix_attention_mask(mask))

        if attention_masks:
            autoround.attention_mask = attention_masks
