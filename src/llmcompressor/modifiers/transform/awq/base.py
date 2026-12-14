import inspect
from collections.abc import Iterator
from typing import Literal

import torch
from compressed_tensors.distributed import wait_for_comms
from compressed_tensors.modeling.kvcache import QuantizedKVCache
from compressed_tensors.offload import disable_onloading
from compressed_tensors.offload.dist_utils import as_broadcastable, is_distributed
from compressed_tensors.quantization import (
    QuantizationStatus,
    QuantizationStrategy,
    forward_quantize,
)
from compressed_tensors.utils import (
    align_modules,
    get_execution_device,
    get_lowest_common_ancestor_name,
    getattr_chain,
    match_modules_set,
    patch_attrs,
    update_offload_parameter,
)
from loguru import logger
from pydantic import ConfigDict, PrivateAttr, field_validator
from torch import distributed as dist
from torch.nn import Module
from torch.utils._pytree import tree_leaves
from tqdm import tqdm

from llmcompressor.core import Event, State, active_session
from llmcompressor.modifiers import Modifier
from llmcompressor.modifiers.quantization.calibration import (
    observe,
    update_qparams,
)
from llmcompressor.modifiers.transform.awq.dynamic_mappings import (
    get_layer_mappings_from_model,
)
from llmcompressor.modifiers.transform.awq.mappings import (
    AWQMapping,
    ResolvedMapping,
)
from llmcompressor.modifiers.utils.hooks import HooksMixin
from llmcompressor.modifiers.utils.pytorch_helpers import (
    apply_loss_mask,
    get_current_loss_mask,
    is_moe_model,
)
from llmcompressor.observers.base import Observer
from llmcompressor.observers.helpers import fuse_weight_observers
from llmcompressor.pipelines.cache import IntermediatesCache
from llmcompressor.sentinel import Sentinel
from llmcompressor.utils import get_high_precision
from llmcompressor.utils.helpers import calibration_forward_context
from llmcompressor.utils.pytorch.module import get_module_to_name_dict

__all__ = ["AWQModifier"]


class AWQModifier(Modifier):
    """
    Implements the AWQ (Activation-Weighted Quantization) algorithm,
    as described in https://arxiv.org/pdf/2306.00978. The algorithm
    significantly reduces quantization error by protecting only 1%
    of the most salient weight channels.

    Instead of relying on raw weight values, AWQ identifies important channels by
    analyzing activation patterns, focusing on the channels in the weight tensor that
    are most responsive to the input. To reduce quantization error, it scales these
    channels in a way that preserves the model's original behavior, using scaling
    factors computed offline from activation statistics.

    Because this modifier manipulates the weights of the model, it can only be used in
    in one-shot and not during training. Activation ranges are determined by running a
    small set of calibration data through the model.

    AWQModifier is a transform-based modifier, in that it does not perform quantization
    or compression on its own. It just scales activation channels according to a
    quantization scheme. It must be applied in conjunction with a modifier that inherits
    from QuantizationMixin in order to create a compressed checkpoint.

    example recipe:
    ```yaml
    AWQModifier:
      mappings:
        - smooth_layer: "re:.*self_attn_layer_norm"
          balance_layers: ["re:.*q_proj", "re:.*k_proj", "re:.*v_proj"]
        - smooth_layer: "re:.*final_layer_norm"
          balance_layers: ["re:.*fc1"]
        # activation_hook_target specifies which submodule of the parent to hook
        # for activation caching.
        # This change is only useful for MoE models with parallel transformer blocks,
        # and one should use the default value (None) in most cases.
    ```

    Lifecycle:

    - (quantization config applied by subsequent QuantizationMixin's on_initialize)
    - on_initialize
        - set unresolved mappings if not set by user, based on model architecture
    - on_calibration_start
        - resolve mappings
        - capture kwargs needed for forward passes into modules
        - set up activation cache hooks to capture input activations
            to balance layers
    - on_sequential_epoch_end
        - apply smoothing to each smoothing layer
            - consume cached activations across all batches
                - clear cached activations as they are used
            - find best smoothing scale for each smoothing layer via grid search
            - apply best scales to model weights
            - raise error if any unused activations remain
    - on_calibration_end
        - re-run logic of sequential epoch end (in case of basic pipeline)
        - remove activation hooks
    - on_finalize
        - clear resolved mappings and captured activations

    :param mappings: list activation layers to smooth, and which layers to
        scale the output such that activations are smoothed.
        Each entry of the mapping list should be a list itself, in which the first
        entry is a list of layers who share the same input activation (the one to be
        to smoothed) and the second entry is the layer whose output is scaled to
        achieve the smoothing.
        If regex is used, it matches layers with the largest overlap in module name.
        Each mapping may also include an ``activation_hook_target``: a dotted
        attribute path relative to the parent module (lowest common ancestor)
        specifying which submodule to hook for activation caching. This is useful
        for parallel transformer blocks where the default (hooking
        ``balance_layers[0]``) would capture the wrong activations.
    :param offload_device: offload cached args to this device, which reduces memory
        requirements but requires more time to move data between cpu and execution
        device. Defaults to None, so cached args are not offloaded. Consider setting
        to torch.device("cpu") if you are encountering OOM errors
    :param duo_scaling: whether to use duo scaling, which uses both input activations
        and weights to determine the scaling factor. Defaults to True
        If True, both activations and weights are used.
        If False, only activations are used.
        If "both", half the grid search is performed with duo_scaling=False and the
        other half is performed with duo_scaling=True.
    :param n_grid: when performing the best scales grid search for each mapping,
        this specifies how many grid points should be used. To decrease the runtime,
        at the possible cost of slightly worse scales, this can be decreased.
        Defaults to 20
    :param grouped_query_smoothing: whether to enable V-to-O smoothing for grouped
        query attention. Defaults to False.
    """

    requires_calibration_data: bool = True

    # Allow arbitrary types because AWQMapping has fields of type torch.nn.Module
    model_config: ConfigDict = ConfigDict(arbitrary_types_allowed=True)

    # User-provided vars (in addition to QuantizationMixin args)
    mappings: list[AWQMapping] | None = None
    offload_device: torch.device | None | Sentinel = Sentinel("not_provided")
    duo_scaling: bool | Literal["both"] = True
    n_grid: int = 20
    grouped_query_smoothing: bool = False

    # Private vars set during initialization, cleared during finalization
    _resolved_mappings: list[ResolvedMapping] = PrivateAttr(default_factory=list)
    # Resolved mappings grouped by their parent module, for memory estimates
    _mappings_by_parent: dict[Module, list[ResolvedMapping]] = PrivateAttr(
        default_factory=dict
    )
    # Cache list of forward input args for each parent module, one dict for each batch
    _parent_args_cache: dict[Module, IntermediatesCache] = PrivateAttr(
        default_factory=dict
    )
    # dict[smooth layer name, [activation sums, activation counts]]
    _smooth_activation_stats: dict[str, list[torch.Tensor]] = PrivateAttr(
        default_factory=dict
    )
    # List to store error metrics for each layer
    _error_metrics: list[dict] = PrivateAttr(default_factory=list)

    def on_initialize(self, state: State, **kwargs) -> bool:
        """
        Start AWQ on the given state. This runs before quantization config has been
        applied

        - infer unresolved mappings based on model architecture, if not set manually

        :param state: state to run AWQ on
        :return: True on a successful run, False otherwise
        """

        if self.mappings is None:
            logger.info("No AWQModifier.mappings provided, inferring from model...")
            self.mappings = get_layer_mappings_from_model(state.model)

        # Set default offload_device
        if self.offload_device == Sentinel("not_provided"):
            # Check if we have a MoE model
            if is_moe_model(state.model):
                self.offload_device = torch.device("cpu")
                logger.info(
                    "MoE model detected: setting offload_device to 'cpu' by default "
                    "to reduce memory usage. You can override this by explicitly "
                    "setting offload_device in your recipe."
                )
            else:
                # For non-MoE models, convert sentinel to None
                # (no offloading by default)
                self.offload_device = None

        return True

    def get_decompression_dependencies(
        self, model: Module, targets: set[Module]
    ) -> set[Module]:
        mappings = (
            self.mappings
            if self.mappings is not None
            else get_layer_mappings_from_model(model)
        )
        dependencies = set()
        for mapping in mappings:
            for smooth, *balance in match_modules_set(
                model, (mapping.smooth_layer, *mapping.balance_layers)
            ):
                layers = set(smooth + tree_leaves(balance))
                if layers & targets:
                    dependencies.update(layers)
        return dependencies

    def on_calibration_start(self, state: State, event: Event, **kwargs):
        """
        Start AWQ on the given state. This runs after quantization mixin has been
        initialized (i.e. after quantization config has been applied)

        - resolve mappings
        - validate mappings and quant scheme
        - setup activation cache hooks

        :param state: state to run AWQ on
        :return: True on a successful run, False otherwise
        """

        self._set_resolved_mappings(state.model)

        # Check for unsupported token masking with MoE up_proj -> down_proj mappings
        if state.loss_masks is not None and self._has_moe_up_down_proj_mapping():
            raise ValueError(
                "Token masking (use_loss_mask=True) is not supported with "
                "up_proj -> down_proj mappings in MoE models. The MoE routing "
                "mechanism dispatches tokens to different experts, and the loss mask "
                "cannot be properly aligned with this dispatch. Please either "
                "disable token masking or exclude the up_proj -> down_proj mapping "
                "for MoE layers from the AWQ configuration."
            )

        # Validate that duo_scaling is only used with per-channel quantization
        if self.duo_scaling is not False:

            def _validate_balance_layer(name, module):
                if (
                    hasattr(module, "quantization_scheme")
                    and hasattr(module.quantization_scheme, "weights")
                    and module.quantization_scheme.weights.strategy
                    == QuantizationStrategy.TENSOR
                ):
                    raise ValueError(
                        "duo_scaling is only supported with per-channel quantization "
                        "strategies (group or channel), but found TENSOR strategy on "
                        f"layer {name}. Please set duo_scaling=False or use a "
                        "per-channel quantization strategy."
                    )

            for mapping in self._resolved_mappings:
                for balance_name, balance_layer in zip(
                    mapping.balance_names, mapping.balance_layers
                ):
                    _validate_balance_layer(balance_name, balance_layer)

        self._setup_activation_cache_hooks()

    def on_sequential_epoch_end(self, state: State, event: Event, **kwargs):
        self._apply_smoothing(state.model)

    def on_calibration_end(self, state: State, event: Event, **kwargs):
        """
        Finish calibrating by removing observers and calibration hooks.
        No qparams are updated since this is just a transform.
        """
        self._assert_all_activations_consumed()

        # remove activation hooks
        self.remove_hooks()

    def estimate_sequential_memory(
        self, module: Module, num_tokens: int
    ) -> tuple[int, int]:
        """
        Estimate the inputs cached for a mapping parent until it is smoothed (held,
        unless `offload_device` is the cpu), and its outputs before and after
        quantization and the balance weights copied while smoothing (scratch). Cached
        keyword arguments such as position embeddings are not counted

        :param module: module belonging to the subgraph being calibrated
        :param num_tokens: number of calibration tokens, including padding
        :return: tuple of (held, scratch) bytes
        """
        mappings = self._mappings_by_parent.get(module, [])
        if len(mappings) == 0:
            return 0, 0

        # read shapes from the offloaded weights rather than onloading them
        with disable_onloading():
            # the parent's input is the input of its balance layers
            balance_weight = mappings[0].balance_layers[0].weight
            in_features = balance_weight.shape[-1]
            out_features = (
                module.weight.shape[0]
                if isinstance(module, torch.nn.Linear)
                else in_features
            )
            value_bytes = balance_weight.element_size()
            weight_copies = max(
                sum(
                    layer.weight.numel() * layer.weight.element_size()
                    for layer in m.balance_layers
                )
                for m in mappings
            )

        # cached inputs stay on the device unless they are offloaded to the cpu
        offload_device = self.offload_device
        offloaded_to_cpu = (
            isinstance(offload_device, (str, torch.device))
            and torch.device(offload_device).type == "cpu"
        )
        held = 0 if offloaded_to_cpu else num_tokens * in_features * value_bytes
        scratch = 2 * num_tokens * out_features * value_bytes + weight_copies

        return held, scratch

    def on_finalize(self, state: State, **kwargs) -> bool:
        """
        Clean up by clearing the activations and mapping data

        :param state: unused
        :return: True
        """
        if not self.ended_:
            self.on_end(state, None)

        self._log_error_metrics()

        self._parent_args_cache.clear()
        self._smooth_activation_stats.clear()
        self._resolved_mappings.clear()
        self._mappings_by_parent.clear()
        self._error_metrics.clear()

        return True

    def _set_resolved_mappings(self, model: Module) -> None:
        """
        Transforms the list of activations to smooth and their corresponding weights
        into ResolvedMapping objects, resolving regular expressions.
        Result is stored in _resolved_mappings.

        For each activation in the mapping list, we find the corresponding weight to
        balance by searching for the longest substring. For instance, if our balance
        weight is ".*re:.*q_proj" and the activation is "re:.*self_attn_layer_norm" we
        would match model.layer.0.p_proj to model.layer.0.self_attn_layer_norm and
        repeat for model.layer.1 and so on
        """
        resolved_mappings: list[ResolvedMapping] = []
        module_to_name = get_module_to_name_dict(model)

        num_incompatible = 0
        for mapping in self.mappings:
            for smooth_layers, *nested_balance_layers in match_modules_set(
                model, (mapping.smooth_layer, *mapping.balance_layers)
            ):
                if len(smooth_layers) > 1:
                    raise ValueError(
                        "AWQ needs to match a single smoothlayer for each mapping but "
                        f"got {[module_to_name.get(s) for s in smooth_layers]}"
                        f" for mapping: {mapping}"
                    )
                smooth_layer = smooth_layers[0]
                smooth_name = module_to_name.get(smooth_layer)

                # [[b00, b01, b02...], [b10, b11, b12,...], ...] ↓
                #                             [b00, b01, b02, ..., b10, b11, b12, ...]
                balance_layers = tree_leaves(nested_balance_layers)
                balance_names = [
                    module_to_name.get(balance_layer)
                    for balance_layer in balance_layers
                ]

                # Check if at least one layer is targeted for quantization
                any_targeted = any(
                    hasattr(layer, "quantization_scheme")
                    and getattr(layer, "quantization_status", None)
                    not in (
                        QuantizationStatus.COMPRESSED,
                        QuantizationStatus.DECOMPRESSED,
                    )
                    for layer in (smooth_layer, *balance_layers)
                )

                all_compatible, gqa_dim = _check_layers_are_compatible(
                    smooth_layer,
                    smooth_name,
                    balance_layers,
                    balance_names,
                    model,
                    self.grouped_query_smoothing and any_targeted,
                )

                # Incompatibility occurs frequently depending on model size
                if not all_compatible:
                    num_incompatible += 1
                    logger.debug(
                        f"Skipping {smooth_name} for mapping {mapping} because "
                        + "incompatible balance layers were found."
                    )
                    continue

                # Warn that mappings or quantization config are malformed for model
                if (not any_targeted) or len(balance_layers) == 0:
                    skip_message = (
                        "no balance layers were found."
                        if len(balance_layers) == 0
                        else "no layers are targeted for quantization."
                    )

                    logger.warning(
                        f"Skipping {smooth_name} for mapping {mapping} because "
                        + skip_message
                    )

                    continue

                ancestor_name, ancestor = get_lowest_common_ancestor_with_avoid(
                    balance_names, model, torch.nn.ModuleList
                )

                activation_hook_target = None
                if mapping.activation_hook_target:
                    activation_hook_target = getattr_chain(
                        ancestor, mapping.activation_hook_target
                    )
                    if activation_hook_target is None:
                        raise ValueError(
                            f"activation_hook_target '{mapping.activation_hook_target}'"
                            f" not found on parent module '{ancestor_name}'"
                        )

                resolved_mappings.append(
                    ResolvedMapping(
                        smooth_name,
                        smooth_layer,
                        balance_layers,
                        balance_names=balance_names,
                        parent=ancestor,
                        parent_name=ancestor_name,
                        activation_hook_target=activation_hook_target,
                        gqa_dim=gqa_dim,
                    )
                )
        if num_incompatible > 0:
            logger.warning(
                f"{num_incompatible} mappings were skipped due to incompatible shapes. "
                + "Set logging to DEBUG to view full list."
            )

        grouped_query_mappings = [
            mapping for mapping in resolved_mappings if mapping.is_gqa
        ]
        if grouped_query_mappings:
            count = len(grouped_query_mappings)
            logger.info(
                f"Resolved {count} v_proj -> o_proj mappings for grouped query "
                "smoothing, which assumes the layout produced by "
                "`repeat_kv` (each kv head repeated contiguously). Disable "
                "AWQModifier.grouped_query_smoothing for models which lay out their "
                "query heads differently."
            )

        self._resolved_mappings = resolved_mappings
        self._mappings_by_parent = {}
        for mapping in resolved_mappings:
            self._mappings_by_parent.setdefault(mapping.parent, []).append(mapping)
        return

    def _setup_activation_cache_hooks(self) -> None:
        """
        Attach a forward hook to each activation we want to smooth. This allows us to
        calculate the dynamic range during calibration
        """

        def cache_parent_kwargs_hook(
            module: Module,
            args: tuple[torch.Tensor, ...],
            kwargs,
        ):
            # bind() nests **kwargs contents under a 'kwargs' key;
            # flatten them so the result can be replayed as module(**cached)
            arguments = (
                inspect.signature(module.forward).bind(*args, **kwargs).arguments
            )
            arguments |= arguments.pop("kwargs", {})

            for k, v in arguments.items():
                if isinstance(v, QuantizedKVCache):
                    arguments[k] = None

            self._parent_args_cache[module].append(arguments)

        def create_cache_smooth_activations_hook_fn(smooth_name):
            def cache_smooth_activations_hook(
                _module: Module,
                args: tuple[torch.Tensor, ...],
                _output: torch.Tensor,
            ):
                activations = args[0].abs().detach()

                # [batch, seq, hidden] -> [num_tokens, hidden], keeping only the
                # tokens selected by the loss mask (if use_loss_mask=True)
                masked_activations = apply_loss_mask(
                    activations, get_current_loss_mask()
                )

                # accumulate activation sum&count
                new_sum = masked_activations.float().sum(dim=0).cpu()
                new_count = torch.tensor(masked_activations.size(0)).cpu()
                if smooth_name not in self._smooth_activation_stats:
                    self._smooth_activation_stats[smooth_name] = [
                        torch.zeros_like(new_sum),
                        torch.zeros_like(new_count),
                    ]
                self._smooth_activation_stats[smooth_name][0] += new_sum
                self._smooth_activation_stats[smooth_name][1] += new_count

            return cache_smooth_activations_hook

        for mapping in self._resolved_mappings:
            # parent kwargs needed for future forward passes
            # same parent may appear multiple times in resolved mappings
            if mapping.parent not in self._parent_args_cache:
                self._parent_args_cache[mapping.parent] = IntermediatesCache(
                    None,
                    self.offload_device,
                )
                self.register_hook(
                    mapping.parent,
                    cache_parent_kwargs_hook,
                    "forward_pre",
                    with_kwargs=True,
                )

            # input activations to balance layers needed for loss function
            # storing inputs to first balance layer is sufficient
            # other balance layers get the same input
            #
            # For parallel transformer blocks (e.g. Command A, Gemma 3) the first
            # balance layer may not receive the right activations.  When
            # activation_hook_target is set on the mapping, hook that module
            # instead of balance_layers[0].
            layer_to_hook = mapping.activation_hook_target or mapping.balance_layers[0]
            self.register_hook(
                layer_to_hook,
                create_cache_smooth_activations_hook_fn(mapping.smooth_name),
                "forward",
            )

    @torch.no_grad()
    def _apply_smoothing(self, model: Module) -> None:
        """
        Calculate the best scaling factors for each layer to smooth activations and
        apply the scaling factors to the weights of the next layer to offset the
        smoothing

        :param model: model to apply smoothing to
        """
        # NOTE: When using SequentialPipeline, not all the mappings
        # will have cached activations in the segment being updated
        mappings_to_smooth = [
            mapping
            for mapping in self._resolved_mappings
            if mapping.smooth_name in self._smooth_activation_stats
        ]
        for mapping in tqdm(mappings_to_smooth, desc="Smoothing"):
            smooth_layer = mapping.smooth_layer
            balance_layers = mapping.balance_layers
            parent_module = mapping.parent

            # pin memory for faster onloading during grid search
            # pinned memory in cache is deleted before next mapping is pinned
            cache = self._parent_args_cache[parent_module]
            for batch_index in range(len(cache)):
                cache.pin_memory(batch_index)

            with (
                align_modules([parent_module, smooth_layer, *balance_layers]),
                calibration_forward_context(model),
                HooksMixin.disable_hooks(),
            ):
                # Compute output of unquantized module
                fp16_outputs = self._run_samples(parent_module)
                if len(fp16_outputs) == 0 or all(f.numel() == 0 for f in fp16_outputs):
                    logger.info(
                        f"Skipping smooth_layer {mapping.smooth_name}, no activations "
                        "found to scale. This can occasionally occur in MoE models "
                        "when certain experts are not activated by calibration samples."
                    )
                    del self._smooth_activation_stats[mapping.smooth_name]
                    continue
                if not all(
                    [fp16_output.isfinite().all() for fp16_output in fp16_outputs]
                ):
                    logger.warning(
                        f"Skipping smooth_layer {mapping.smooth_name}, NaN or inf "
                        "outputs found during forward pass of the parent module "
                        f"{mapping.parent_name}. The model is either generating NaN "
                        "output with provided calibration data set, or the mappings "
                        "are incorrectly set and modifying the model in undesired "
                        "ways. If you encounter this consistently, raise an issue at "
                        "https://github.com/vllm-project/llm-compressor/issues"
                    )
                    del self._smooth_activation_stats[mapping.smooth_name]
                    continue

                orig_layer_weights = {
                    balance_layer: balance_layer.weight.clone()
                    for balance_layer in mapping.balance_layers
                }

                best_scales = self._compute_best_scale(
                    mapping, fp16_outputs, orig_layer_weights
                )

                @torch.no_grad()
                def _smooth(
                    module: Module, orig_layer_weights: dict[Module, torch.Tensor]
                ):
                    scales = best_scales.to(module.weight.device)
                    if module in balance_layers:
                        if mapping.is_gqa:
                            # o_proj consumes repeated copies of each kv head, so the
                            # kv dimension scales have to be expanded to query dim
                            scales = _expand_scales_for_gqa(
                                scales, module.in_features, mapping.gqa_dim
                            )
                        update_offload_parameter(
                            module,
                            "weight",
                            orig_layer_weights[module].to(module.weight.device)
                            * scales.view(1, -1),
                        )
                    elif module == smooth_layer:
                        if module.weight.ndim == 1:
                            update_offload_parameter(
                                module,
                                "weight",
                                module.weight.div_(scales),
                            )
                        else:
                            # NOTE: edge case when smooth layer number of out_features
                            # is not equal to balance layer number of in_features
                            # e.g. when fused qkv_proj is used to smooth o_proj
                            # in this case, default to scaling the last output features
                            # because the desired smooth layer is v_proj
                            # https://github.com/casper-hansen/AutoAWQ/blob/main/awq/quantize/scale.py#L123
                            weight = module.weight
                            weight[-scales.size(0) :].div_(scales.view(-1, 1))
                            update_offload_parameter(module, "weight", weight)
                        if hasattr(module, "bias") and module.bias is not None:
                            bias = module.bias
                            bias[-scales.size(0) :].div_(scales)
                            update_offload_parameter(module, "bias", bias)

                for layer in balance_layers:
                    _smooth(layer, orig_layer_weights)
                _smooth(smooth_layer, orig_layer_weights)

                # remove caches needed to smooth this mapping
                del self._smooth_activation_stats[mapping.smooth_name]
                del self._parent_args_cache[parent_module]
                del orig_layer_weights

        self._assert_all_activations_consumed()

    @torch.no_grad()
    def _run_samples(self, module: Module) -> list[torch.Tensor]:
        cache = self._parent_args_cache[module]
        batch_iter = cache.iter_prefetch()
        outputs = [module(**batch) for batch in batch_iter]
        return [
            # If tuple, assume that first argument is the input
            output[0] if isinstance(output, tuple) else output
            for output in outputs
        ]

    def _compute_best_scale(
        self,
        mapping: ResolvedMapping,
        fp16_outputs: list[torch.Tensor],
        orig_layer_weights: dict[torch.nn.Module, torch.Tensor],
    ) -> torch.Tensor:
        """
        Select best scales for a given mapping in a grid search
        Best scales are those that minimize MSE loss of quantized weight
            outputs compared to fp16_outputs

        L(s) = || Q(W * s) (s^-1 * X) - W * X ||
        Q: weight quantization function | _pseudo_quantize_tensor(W * s)
        X: inputs from calib dataset    | X
        W: original weights in FP16     | layer
        s: per channel scaling factor   | s^-1 * X

        :param mapping: best scales will be found for the ResolvedMapping.
        :param fp16_outputs: output of mapping.parent in unquantized case,
            one tensor for each batch.
        :return: tensor of best scales, one for each channel
        """
        history = []
        best_ratio = -1
        best_scales = None
        best_error = float("inf")
        initial_error = None

        device = get_execution_device(mapping.parent)

        x_sum, count = self._smooth_activation_stats[mapping.smooth_name]
        if is_distributed():
            x_sum, count = _allreduce_data_sum([x_sum, count])
        x_mean = x_sum.to(device) / count.to(device)

        if self.duo_scaling:
            w_mean = self._compute_layer_means(mapping.balance_layers).to(device)

        if mapping.is_gqa:
            x_mean, w_mean = _compress_statistics_for_gqa(
                x_mean, w_mean if self.duo_scaling else None, mapping
            )

        # Where appropriate, replace observers with memoryless_minmax
        # for duration of grid search
        balance_layers_to_patch = [
            balance_layer
            for balance_layer in mapping.balance_layers
            if hasattr(balance_layer, "quantization_scheme")
            and hasattr(balance_layer.quantization_scheme, "weights")
        ]
        with patch_attrs(
            balance_layers_to_patch,
            "weight_observer",
            [
                Observer.load_from_registry(
                    "memoryless_minmax",
                    base_name="weight",
                    args=balance_layer.quantization_scheme.weights,
                )
                for balance_layer in balance_layers_to_patch
            ],
        ):
            fuse_weight_observers(mapping.parent)
            pbar = tqdm(
                self._get_grid_search_params(),
                desc=f"Grid search for {mapping.smooth_name}",
                leave=False,
            )
            for ratio, use_duo_scaling in pbar:
                # NOTE: s^-1 * x is fused here, according to paper
                if use_duo_scaling:
                    scales = (x_mean.pow(ratio) / (w_mean.pow(1 - ratio) + 1e-4)).clamp(
                        min=1e-4
                    )
                else:
                    scales = x_mean.pow(ratio).clamp(min=1e-4).view(-1)
                scales = scales / (scales.max() * scales.min()).sqrt()
                scales[torch.isinf(scales)] = 1
                scales[torch.isnan(scales)] = 1
                balance_scales = scales
                if mapping.is_gqa:
                    balance_scales = _expand_scales_for_gqa(
                        scales,
                        mapping.balance_layers[0].in_features,
                        mapping.gqa_dim,
                    )
                _scalesview = balance_scales.view(1, -1).to(device)

                # (W * s)
                for balance_layer in balance_layers_to_patch:
                    balance_layer.weight.data.copy_(
                        orig_layer_weights[balance_layer].to(_scalesview.device)
                        * _scalesview
                    )
                    balance_layer.weight_observer.delete_statistics(check_fused=False)

                # calculate qparams
                observe(balance_layers_to_patch, "weight")
                update_qparams(
                    balance_layers_to_patch, "weight", only_update_onload=True
                )

                # Q(W * s)
                for balance_layer in balance_layers_to_patch:
                    w_qscheme = balance_layer.quantization_scheme.weights
                    balance_layer.weight.data = (
                        forward_quantize(
                            balance_layer,
                            balance_layer.weight,
                            "weight",
                            w_qscheme,
                        )
                        / _scalesview
                    ).to(balance_layer.weight.dtype)

                # W_q * X
                int_w_outputs = self._run_samples(mapping.parent)

                # compute mean squared error (L2 norm)
                loss = self._compute_loss(fp16_outputs, int_w_outputs)
                del int_w_outputs

                if initial_error is None:
                    initial_error = loss

                history.append(
                    {"ratio": ratio, "duo_scaling": use_duo_scaling, "error": loss}
                )
                if loss < best_error:
                    best_error = loss
                    best_ratio = ratio
                    # Keep scales in the smooth layer's KV coordinates. They
                    # are expanded to query coordinates when updating o_proj.
                    best_scales = scales.clone()
                pbar.set_postfix({"best_error": f"{best_error:.3e}"})

        if best_ratio == -1:
            logger.debug(history)
            raise Exception(
                "No finite loss was found in best scalesgrid search. This typically "
                "means NaN values are appearing in the forward pass of the parent "
                "module. If you encounter this error, raise an issue at "
                "https://github.com/vllm-project/llm-compressor/issues"
            )

        err_reduction = best_error / initial_error if initial_error > 0 else 1.0
        logger.debug(
            f"AWQ grid search for {mapping.smooth_name}: "
            f"initial error = {initial_error:.3e}, "
            f"best error = {best_error:.3e}, "
            f"error reduction rate (best/initial) = {err_reduction * 100:.3f}%"
        )

        # Store error metrics for this layer
        self._error_metrics.append(
            {
                "layer_name": mapping.smooth_name,
                "parent_name": mapping.parent_name,
                "initial_error": initial_error,
                "best_error": best_error,
                "reduction": err_reduction,
            }
        )

        assert (
            torch.isnan(best_scales).sum() == 0
        ), f"Nan found in scales: {best_scales}"

        return best_scales.detach().cpu()

    @torch.no_grad()
    def _compute_loss(
        self,
        fp16_outputs: list[torch.Tensor],
        int_w_outputs: list[torch.Tensor],
    ) -> float:
        session = active_session()
        loss_masks = session.state.loss_masks if session.state else None

        device = fp16_outputs[0].device
        loss = torch.tensor(0.0, device=device)
        num_elements = torch.tensor(0, device=device)

        # Compute the MSE loss for each batch
        for batch_idx, (fp16_batch, int_w_batch) in enumerate(
            zip(fp16_outputs, int_w_outputs)
        ):
            loss_mask = loss_masks[batch_idx] if loss_masks else None

            if loss_mask is not None:
                token_mask = loss_mask.to(fp16_batch.device) == 1  # (batch, seq)
                fp16_masked = fp16_batch[token_mask]  # (num_masked_tokens, hidden)
                int_w_masked = int_w_batch.to(fp16_batch.device)[token_mask]
                loss += torch.nn.functional.mse_loss(
                    fp16_masked, int_w_masked, reduction="sum"
                )
                num_elements += fp16_masked.numel()
            else:
                loss += torch.nn.functional.mse_loss(
                    fp16_batch, int_w_batch.to(fp16_batch.device), reduction="sum"
                )
                num_elements += fp16_batch.numel()

        if is_distributed():
            loss, num_elements = _allreduce_data_sum([loss, num_elements])
        # Normalize the loss by the total number of elements
        return (loss / num_elements).item()

    def _get_grid_search_params(self) -> list[tuple[float, bool]]:
        """
        Get list of grid search parameters (ratio, duo_scaling) to use in grid
        search sweep to find best scales. ratio ∈ [0.0, 1.0]

        :returns: list of (ratio, duo_scaling) tuples, each of which will be run
            during grid seaarch.
        """

        match self.duo_scaling:
            # if self.duo_scaling is "both", perform half the grid search with
            # duo_scaling off and half with duo_scaling on
            case "both":
                n_grid = int(self.n_grid / 2)
                return [
                    (grid_idx / (n_grid - 1), duo_scaling)
                    for grid_idx in range(n_grid)
                    for duo_scaling in [False, True]
                ]
            case False:
                return [
                    (grid_idx / (self.n_grid - 1), False)
                    for grid_idx in range(self.n_grid)
                ]
            # if self.duo_scaling is True, explicitly include the (0.0, False)
            # case, so that identity scaling is included in grid search
            case True:
                return [(0.0, False)] + [
                    (grid_idx / (self.n_grid - 2), True)
                    for grid_idx in range(self.n_grid - 1)
                ]
            case _:
                raise ValueError(
                    f"Found unexpected duo_scaling configuration {self.duo_scaling}"
                )

    def _log_error_metrics(self):
        """
        Log the error metrics (initial error, best error, reduction).
        """

        # Prepare data for saving
        metrics_data = {
            "quantization_config": {
                "duo_scaling": self.duo_scaling,
                "n_grid": self.n_grid,
            },
            "total_layers": len(self._error_metrics),
            "metrics": self._error_metrics,
        }

        # Save to disk
        logger.debug(f"AWQ per-mapping error metrics: {metrics_data}")

        if not self._error_metrics:
            logger.warning(
                "No error metrics were collected during AWQ transformation; "
                "skipping error summary.",
                log_once=True,
            )
            # to avoid div by 0, exit early
            return

        # Also print summary statistics
        reductions = [m["reduction"] for m in self._error_metrics]
        avg_reduction = sum(reductions) / len(reductions)
        min_reduction = min(reductions)
        max_reduction = max(reductions)
        sorted_reductions = sorted(reductions)
        median_reduction = sorted_reductions[len(sorted_reductions) // 2]
        logger.debug(
            f"Error reduction statistics: "
            f"avg={avg_reduction:.4f}, median={median_reduction:.4f}, "
            f"min={min_reduction:.4f}, max={max_reduction:.4f}"
        )

    def _assert_all_activations_consumed(self):
        """
        Confirm all activations have been consumed
        If not, something has gone wrong
        """
        if len(self._smooth_activation_stats) != 0:
            raise RuntimeError("Some cached activations were not used")

    def _has_moe_up_down_proj_mapping(self) -> bool:
        """
        Check if any resolved mapping is an up_proj -> down_proj mapping
        where the balance layers are MoE experts (indicated by '.experts.'
        in the name).

        Token masking is not supported for such mappings because the MoE
        routing mechanism dispatches tokens to different experts, and the
        loss mask cannot be properly aligned with this dispatch.
        """
        for mapping in self._resolved_mappings:
            # Check if this is an up_proj -> down_proj mapping
            if mapping.smooth_name.endswith("up_proj"):
                for balance_name in mapping.balance_names:
                    if (
                        balance_name.endswith("down_proj")
                        and ".experts." in balance_name
                    ):
                        return True
        return False

    @staticmethod
    def _compute_layer_means(layers: list[Module]) -> torch.Tensor:
        """
        Compute per-channel/group/block/tensor mean of normalised weights
        for all passed in layers taking into account the quantization_scheme.

        To minimize memory requirements, layers are reduced to a running total
            of sums and counts when calculating mean
        """
        # to calculate mean without having to carry full population
        weight_total_count = 0
        weight_total_sum = 0

        for layer in layers:
            if not hasattr(layer, "weight"):
                logger.warning(
                    "Unable to find weight param for targeted"
                    f" layer {type(layer)}, skipping"
                )
                continue
            weight = layer.weight.clone()
            orig_shape = weight.shape

            q_args = getattr_chain(layer, "quantization_scheme.weights", None)
            if not q_args:
                logger.warning(
                    "Unable to find quantization scheme for "
                    f"targeted layer {type(layer)}, skipping"
                )
                continue

            match q_args.strategy:
                # chunk size is the size of the size of the
                # set of elements that get quantized together
                case QuantizationStrategy.TENSOR:
                    chunk_size = weight.numel()
                case QuantizationStrategy.CHANNEL:
                    chunk_size = weight.size(1)
                case QuantizationStrategy.GROUP | QuantizationStrategy.TENSOR_GROUP:
                    chunk_size = q_args.group_size
                case QuantizationStrategy.BLOCK:
                    block_height, block_width = q_args.block_structure
                    weight = (  # (row, col) = (num_H*block_H, num_W*block_W)
                        weight.unflatten(0, (-1, block_height))
                        .unflatten(-1, (-1, block_width))
                        .transpose(1, 2)  # ↳ (num_H, num_W, block_H, block_W)
                    )
                    intermediate_shape = weight.shape
                    chunk_size = block_height * block_width

            # need to get to shape (num_chunks x chunk_size)
            weight = weight.reshape(-1, chunk_size)
            # normalize
            weight.abs_()
            weight.div_(weight.amax(dim=1, keepdim=True) + 1e-6)
            # Reshape back to original dimensions
            if q_args.strategy == QuantizationStrategy.BLOCK:
                weight = weight.view(intermediate_shape).transpose(1, 2)

            # back to (rows, cols)
            weight = weight.reshape(orig_shape)
            # Gets the average rescaled magnitude for each output channel
            weight_total_count += weight.size(0)
            weight_sum = weight.sum(0, dtype=get_high_precision())
            weight_total_sum += weight_sum

        return weight_total_sum / weight_total_count

    @field_validator("duo_scaling")
    @classmethod
    def validate_duo_scaling(cls, v):
        """Validate that duo_scaling is either True, False, or 'both' (lowercase)"""
        if v not in (True, False, "both"):
            raise ValueError(f"duo_scaling must be True, False, or 'both', got {v!r}")
        return v


def _check_layers_are_compatible(
    smooth_layer: Module,
    smooth_name: str,
    balance_layers: list[Module],
    balance_names: list[str],
    model: Module,
    grouped_query_smoothing: bool = False,
) -> tuple[bool, int | None]:
    """
    Return compatibility and the head size for opted-in GQA mappings only.
    Validate metadata only for opted-in, separate V-to-O GQA candidates.
    Fused QKV mappings retain their existing shape-based compatibility check.
    """
    gqa_dim = None

    for balance_layer, balance_name in zip(balance_layers, balance_names):
        if not (
            isinstance(smooth_layer, torch.nn.Linear)
            and isinstance(balance_layer, torch.nn.Linear)
            and balance_name.endswith(".o_proj")
        ):
            continue

        if smooth_name.endswith(".qkv_proj"):
            if smooth_layer.out_features == 3 * balance_layer.in_features:
                continue
            return False, None

        if not smooth_name.endswith(".v_proj"):
            continue

        if smooth_layer.out_features == balance_layer.in_features:
            continue

        if not grouped_query_smoothing:
            return False, None

        gqa_dim = _get_head_dim(
            model, smooth_layer.out_features, balance_layer.in_features
        )
        assert _is_gqa_projection(
            smooth_layer.out_features, balance_layer.in_features, gqa_dim
        ), "GQA smoothing requires whole, head-aligned KV repeat groups"

    if gqa_dim is not None:
        assert all(
            name.endswith(".o_proj") for name in balance_names
        ), "GQA smoothing requires every balance layer to be an o_proj"
        assert all(
            isinstance(layer, torch.nn.Linear)
            and layer.in_features == balance_layers[0].in_features
            for layer in balance_layers
        ), "GQA smoothing requires equal-width output projections"

    return True, gqa_dim


def get_lowest_common_ancestor_with_avoid(
    balance_names: Iterator[str], model: Module, avoid=torch.nn.ModuleList
):
    """
    Get the lowest ancestor that is not the avoided class/type.
    see compressed_tensors.utils.get_lowest_common_ancestor_name
    for detail on case handling.

    NOTE: primarily used to exclude parents of type ModuleList, which don't play
    nicely with hooks because their forward method is never directly
    called for MoE models. See Qwen3MoeSparseMoeBlock for example, experts
    are selected based on router output and their forward method is called.
    https://github.com/huggingface/transformers/blob/v4.52.4/src/transformers/models/qwen3_moe/modeling_qwen3_moe.py#L233
    """
    ancestor_name = get_lowest_common_ancestor_name(balance_names)

    while True:
        if ancestor_name == "":
            return "", model
        ancestor = model.get_submodule(ancestor_name)
        if not isinstance(ancestor, avoid):
            return ancestor_name, ancestor
        ancestor_name = ".".join(ancestor_name.split(".")[:-1])


def _allreduce_data_sum(data: list[torch.Tensor]) -> list[torch.Tensor]:
    # needs to be on device to broadcast
    device = torch.device(
        torch.accelerator.current_accelerator().type,
        torch.accelerator.current_device_index(),
    )
    data = [datum.to(device) for datum in data]

    pending_comms = []
    for datum in data:
        pending_comms.append(
            dist.all_reduce(
                as_broadcastable(datum), op=dist.ReduceOp.SUM, async_op=True
            )
        )
    wait_for_comms(pending_comms)
    return data


def _get_head_dim(
    model: Module, kv_dim: int | None = None, query_dim: int | None = None
) -> int:
    """
    Get the size of a single attention head of a model, for a kv projection producing
    `kv_dim` features and an output projection consuming `query_dim` features.

    It is not derived from `hidden_size // num_attention_heads`, which does not hold for
    all architectures (e.g. Qwen3 uses a head size which is not
    `hidden_size // num_attention_heads`). When the config does not state the head size
    explicitly it is recovered from the width of the kv projection.

    Called only for opted-in GQA mappings. Missing or inconsistent metadata raises
    an assertion rather than silently skipping the requested smoothing.

    :param model: model to read the config from
    :param kv_dim: number of output features of the kv projection, if known
    :param query_dim: number of input features of the output projection, if known
    :return: validated head size
    """
    config = getattr(model, "config", None)
    assert config is not None, "GQA smoothing requires a model config"

    def get_config_value(config, name, default=None):
        if isinstance(config, dict):
            return config.get(name, default)
        return getattr(config, name, default)

    # multimodal configs nest the text config which holds the attention sizes
    text_config = get_config_value(config, "text_config", config)

    num_key_value_heads = get_config_value(text_config, "num_key_value_heads")
    num_attention_heads = get_config_value(text_config, "num_attention_heads")
    head_dim = get_config_value(text_config, "head_dim")

    for name, count in (
        ("num_key_value_heads", num_key_value_heads),
        ("num_attention_heads", num_attention_heads),
    ):
        if count is not None:
            assert (
                isinstance(count, int) and not isinstance(count, bool) and count > 0
            ), f"GQA smoothing requires a positive integer {name}"

    if head_dim is None:
        # Qwen2Config, for example, does not expose an explicit head_dim.
        assert (
            kv_dim is not None
            and kv_dim > 0
            and num_key_value_heads is not None
            and num_key_value_heads > 0
            and kv_dim % num_key_value_heads == 0
        ), "GQA smoothing cannot infer head_dim from the KV projection and config"
        head_dim = kv_dim // num_key_value_heads

    assert (
        isinstance(head_dim, int) and not isinstance(head_dim, bool) and head_dim > 0
    ), "GQA smoothing requires a positive integer head_dim"

    if (
        kv_dim is not None
        and num_key_value_heads is not None
        and kv_dim != num_key_value_heads * head_dim
    ):
        raise AssertionError("GQA smoothing config does not match the KV projection")

    if (
        query_dim is not None
        and num_attention_heads is not None
        and query_dim != num_attention_heads * head_dim
    ):
        raise AssertionError("GQA smoothing config does not match the query projection")

    return head_dim


def _is_gqa_projection(
    kv_dim: int | None, hidden_dim: int | None, head_dim: int | None
) -> bool:
    """
    Check whether a smooth layer of size `kv_dim` can be smoothed against a balance
    layer of size `hidden_dim` despite the sizes not matching, i.e. whether the
    balance layer consumes contiguous repeats of each smooth-layer attention head.

    Grouped query attention repeats each kv head to match the number of query heads
    (`repeat_kv`), so the input of `o_proj` receives `hidden_dim // kv_dim` copies
    of each `v_proj` head contiguously, `head_dim` channels at a time.

    :param kv_dim: number of output features of the kv projection
    :param hidden_dim: number of input features of the balance layer
    :param head_dim: attention head size, if known
    :return: True if the layers are separated by a whole number of kv head repeats
    """
    if head_dim is None or kv_dim is None or hidden_dim is None:
        return False
    if head_dim <= 0 or kv_dim <= 0 or hidden_dim <= 0:
        return False

    # the head size has to align both sides of the projection, otherwise the
    # boundaries of the repeat groups cannot be recovered from the shapes alone
    return (
        hidden_dim > kv_dim
        and hidden_dim % kv_dim == 0
        and kv_dim % head_dim == 0
        and hidden_dim % head_dim == 0
    )


def _compress_scales_for_gqa(
    scales: torch.Tensor, kv_dim: int, head_dim: int
) -> torch.Tensor:
    """
    Average per-channel statistics or scales over the kv heads they are repeated
    from, reducing their length from the query dimension to `kv_dim`.
    Recovers the original KV scales when applied after `_expand_scales_for_gqa`.

    :param scales: tensor of length `kv_dim * num_repeats`, ordered as after
        `repeat_kv`
    :param kv_dim: length of the kv dimension
    :param head_dim: attention head size
    """
    num_repeats = scales.size(0) // kv_dim
    num_kv_heads = kv_dim // head_dim
    return scales.reshape(num_kv_heads, num_repeats, head_dim).mean(dim=1).reshape(-1)


def _compress_statistics_for_gqa(
    x_mean: torch.Tensor, w_mean: torch.Tensor | None, mapping: ResolvedMapping
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """
    Move activation and optional weight statistics into KV-channel coordinates.

    Cached balance-layer statistics span the query dimension, while smooth-layer
    scales span the KV dimension. Averaging over contiguous `repeat_kv` groups
    keeps the grid search within scales representable by the value projection.
    """
    kv_dim = mapping.smooth_layer.out_features
    x_mean = _compress_scales_for_gqa(x_mean, kv_dim, mapping.gqa_dim)
    if w_mean is not None:
        w_mean = _compress_scales_for_gqa(w_mean, kv_dim, mapping.gqa_dim)
    return x_mean, w_mean


def _expand_scales_for_gqa(
    scales: torch.Tensor, query_dim: int, head_dim: int
) -> torch.Tensor:
    """
    Repeat one value per kv channel over the query channels it is repeated into,
    expanding the length of `scales` to `query_dim`.
    After `_compress_scales_for_gqa`, this broadcasts each repeat group's mean.

    :param scales: tensor of length `query_dim // num_repeats`, one value per channel
        of the kv dimension
    :param query_dim: length of the query dimension, ordered as after `repeat_kv`
    :param head_dim: attention head size
    """
    num_kv_heads = scales.size(0) // head_dim
    num_repeats = query_dim // scales.size(0)
    return (
        scales.reshape(num_kv_heads, head_dim)
        .repeat_interleave(num_repeats, dim=0)
        .reshape(-1)
    )
