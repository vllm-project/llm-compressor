from __future__ import annotations

import contextlib
import importlib.util
import warnings
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Iterator

import torch
from compressed_tensors.offload import disable_onloading
from loguru import logger
from torch.utils.data.dataloader import DataLoader
from tqdm import tqdm
from transformers import PreTrainedModel

from llmcompressor.core import LifecycleCallbacks, active_session
from llmcompressor.datasets.utils import TokenBudgetSampler
from llmcompressor.modeling.restructures import RestructureHandler
from llmcompressor.modeling.restructures.offload import (
    _submit_subgraph_staging,
    onload_and_restructure_modules,
    subgraph_offload_modules,
    subgraph_stage_modules,
)
from llmcompressor.modifiers.utils.hooks import HooksMixin
from llmcompressor.pipelines.cache import IntermediatesCache
from llmcompressor.pipelines.registry import CalibrationPipeline
from llmcompressor.pipelines.sequential.error_logging import (
    compute_subgraph_sqnr,
    process_batch_error,
)
from llmcompressor.pipelines.sequential.helpers import (
    compress_subgraph_modules,
    handle_sequential_oom,
    trace_subgraphs,
    validate_subgraphs,
)
from llmcompressor.utils.dev import get_main_device
from llmcompressor.utils.helpers import DisableQuantization, calibration_forward_context

if TYPE_CHECKING:
    from llmcompressor.args.dataset_arguments import DatasetArguments

__all__ = ["SequentialPipeline"]


def _has_causal_conv1d() -> bool:
    return importlib.util.find_spec("causal_conv1d") is not None


def _get_batches(
    activations: IntermediatesCache,
    num_batches: int,
    input_names: set[str],
    desc: str,
) -> Iterator[tuple[int, dict]]:
    """
    Yield (batch_idx, inputs) while prefetching the next batch in a background thread to
    overlap fetch (onload from offload device) with the main-thread forward pass.
    """
    batch_source = activations.iter_prefetch(list(input_names))
    for batch_idx, inputs in tqdm(
        enumerate(batch_source), total=num_batches, desc=desc
    ):
        yield batch_idx, inputs


@CalibrationPipeline.register("sequential")
class SequentialPipeline(CalibrationPipeline):
    @staticmethod
    @handle_sequential_oom
    def __call__(
        model: PreTrainedModel,
        dataloader: DataLoader,
        dataset_args: "DatasetArguments",
        restructure_handler: RestructureHandler,
        *,
        restore: bool = True,
    ):
        """
        Run a sequential data pipeline according to the following steps:

        1. The model is partitioned into subgraphs according to `sequential_targets`
        2. Data passes through each subgraph sequentially. Data is passed through each
            subgraph twice, once to trigger calibration hooks, then a second time in
            order to capture activations after quantization has occurred through hooks.
        3. The intermediate activations between each subgraph are cached and offloaded
            to the cpu between each batch in order to save memory

        Unless the entire model is the sequential target, this pipeline requires that
        the model be traceable with respect to data from the data loader. This may be
        an issue for vision models with vision datasets, due to specialized input
        processing in the model.

        In the event that tracing fails, a torch.fx.proxy.TraceError will be raised. A
        model can be made traceable by wrapping the untraceable functions (see
        llmcompressor.transformers.tracing)

        :param model: model being calibrated
        :param dataloader: loads data for calibration
        :param dataset_args: dataset arguments relevant to pipelines
        :param restructure_handler: handler prepared before modifier initialization
        :param restore: restore temporary conversions before offloading each subgraph
        """
        _logger = logger.patch(lambda r: r.update(function="SequentialPipeline"))

        session = active_session()

        # prepare model for sequential onloading
        onload_device = get_main_device()
        offload_device = torch.device(dataset_args.sequential_offload_device)
        stage_weights_in_pinned_memory = dataset_args.stage_weights_in_pinned_memory

        # start modifiers before tracing, so that the state they attach (ex. fused
        # observer groups) is visible when subgraph ownership is validated
        LifecycleCallbacks.calibration_start()

        # tracing and memory profiling run on the meta device. the independent
        # pipeline restores real weights between modifier passes, so convert the
        # model again before tracing; when it is already on the meta device
        # (the usual case), this is a no-op
        with disable_onloading():
            on_meta = all(
                tensor.device.type == "meta"
                for tensor in model.state_dict().values()
                if isinstance(tensor, torch.Tensor)
            )
        if not on_meta:
            restructure_handler.convert_model_to_meta()

        # dataloaders which pack samples into a token budget (ex. when flattening)
        # use the largest token budget which fits in memory, unless the number of
        # targets per subgraph is chosen from memory instead
        batch_sampler = getattr(dataloader, "batch_sampler", None)
        packing = isinstance(batch_sampler, TokenBudgetSampler)
        batch_size = dataset_args.batch_size
        if packing and dataset_args.sequential_targets_per_subgraph != "auto":
            batch_size = "auto"

        # trace subgraphs
        subgraphs, token_budget = trace_subgraphs(
            model,
            dataloader=dataloader,
            sequential_targets=dataset_args.sequential_targets,
            ignore=dataset_args.tracing_ignore,
            targets_per_subgraph=dataset_args.sequential_targets_per_subgraph,
            batch_size=batch_size,
            modifiers=session.lifecycle.recipe.modifiers,
            gpu_memory_utilization=dataset_args.gpu_memory_utilization,
        )
        num_subgraphs = len(subgraphs)
        validate_subgraphs(model, subgraphs, restructure_handler)

        # pack batches into the planned token budget. This must happen before the
        # intermediates cache iterates the dataloader
        if packing:
            batch_sampler.token_budget = token_budget
            attn_implementation = getattr(model.config, "_attn_implementation", None)
            if attn_implementation in ("sdpa", "eager"):
                _logger.warning(
                    f"Flattened batches with `{attn_implementation}` attention "
                    "materialize a [tokens, tokens] attention mask which is not "
                    "accounted for by memory estimates. Consider loading the model "
                    "with a flash attention implementation"
                )
            layer_types = getattr(model.config.get_text_config(), "layer_types", None)
            if "linear_attention" in (layer_types or ()) and not _has_causal_conv1d():
                _logger.warning(
                    "Model has linear attention layers, but `causal_conv1d` is not "
                    "installed. The transformers fallback convolution ignores "
                    "sequence boundaries, so flattened samples will leak into each "
                    "other. Consider installing `causal_conv1d`"
                )
            _logger.info(
                f"Packing calibration samples into {len(dataloader)} batches of at "
                f"most {batch_sampler.token_budget} tokens"
            )

        # prepare intermediates cache
        activations = IntermediatesCache.from_dataloader(
            dataloader, onload_device, offload_device
        )
        session.state.sequential_activations = activations

        with contextlib.ExitStack() as stack:
            stack.enter_context(calibration_forward_context(model))
            stack.enter_context(DisableQuantization(model))
            stack.callback(setattr, session.state, "sequential_activations", None)

            # prepare error-logging cache (separate from activations so that
            # log_sequential_error does not force propagate_error=True)
            #
            # how activations are updated per (propagate_error, log_sequential_error):
            #
            #   (True,  False) - pass 2 overwrites activations with quantized outputs
            #   (False, False) - pass 1 overwrites activations immediately, no pass 2
            #   (True,  True)  - same as (True, False) + SQNR measured from
            #                    seq_error_cache
            #   (False, True)  - pass 2 transfers unquantized outputs from
            #                    seq_error_cache into activations (zero-copy) +
            #                    SQNR measured
            seq_error_cache = (
                IntermediatesCache.empty(len(dataloader), offload_device)
                if dataset_args.log_sequential_error
                else None
            )

            # Populate loss_masks once from cached activations for AWQ masking support
            use_loss_mask = getattr(dataset_args, "use_loss_mask", False)
            if use_loss_mask:
                session.state.loss_masks = [
                    activations.fetch(batch_idx, ["loss_mask"]).get("loss_mask")
                    for batch_idx in range(len(dataloader))
                ]
            else:
                session.state.loss_masks = None

            # A single worker preserves staging order and bounds staged memory.
            stage_executor = stack.enter_context(ThreadPoolExecutor(max_workers=1))

            # Prefetch first subgraph modules
            next_subgraph_modules = subgraphs[0].submodule_dict(model)
            prefetched_staging = _submit_subgraph_staging(
                stage_executor,
                next_subgraph_modules,
                {},
                restructure_handler,
                stage_weights_in_pinned_memory,
            )

            for subgraph_index, subgraph in enumerate(subgraphs):
                subgraph_modules = subgraph.submodule_dict(model)
                if prefetched_staging is None:
                    subgraph_stage_modules(
                        subgraph_modules,
                        restructure_handler,
                        pin_memory=stage_weights_in_pinned_memory,
                    )
                    warnings.warn(
                        "Subgraph prefetching failed for subgraphs "
                        f"{subgraph_index - 1} to {subgraph_index}. "
                        "This may be due to overlapping modules between subgraphs. ",
                        UserWarning,
                        stacklevel=2,
                    )
                else:
                    _, stage_future = prefetched_staging
                    # block until stage complete
                    stage_future.result()
                prefetched_staging = None

                # prepare tqdm description texts
                calib_desc = f"({subgraph_index + 1}/{num_subgraphs}): Calibrating"
                prop_desc = f"({subgraph_index + 1}/{num_subgraphs}): Propagating"

                # whether a downstream subgraph still needs this subgraph's outputs
                has_next_subgraph = subgraph_index < num_subgraphs - 1

                # reduce memory movement by keeping modules onloaded
                num_batches = len(dataloader)

                # Submit the next subgraph's staging before onloading the
                # current subgraph so staging can overlap with onload work.
                if subgraph_index + 1 < num_subgraphs:
                    next_subgraph_modules = subgraphs[
                        subgraph_index + 1
                    ].submodule_dict(model)
                    prefetched_staging = _submit_subgraph_staging(
                        stage_executor,
                        next_subgraph_modules,
                        subgraph_modules,
                        restructure_handler,
                        stage_weights_in_pinned_memory,
                    )

                #######################
                ### START OF ONLOAD ###
                #######################
                offload_kwargs = onload_and_restructure_modules(
                    subgraph_modules, restructure_handler, onload_device
                )

                # do a preliminary pass to trigger modifier hooks
                for batch_idx, inputs in _get_batches(
                    activations,
                    num_batches,
                    subgraph.input_names,
                    calib_desc,
                ):
                    session.state.current_batch_idx = batch_idx
                    outputs = subgraph.forward(model, **inputs)

                    # update activations immediately only when no pass 2
                    # is needed; otherwise defer to after pass 2
                    if not dataset_args.propagate_error:
                        if not dataset_args.log_sequential_error and has_next_subgraph:
                            activations.update(batch_idx, outputs)
                            activations.delete(batch_idx, subgraph.consumed_names)

                    if seq_error_cache is not None and has_next_subgraph:
                        seq_error_cache.update(batch_idx, outputs)

                # For the last subgraph its outputs are not cached (no next
                # layer to feed), so the cache holds stale inputs rather than
                # outputs. Clear state so AutoRound falls back to
                # collect_reference instead of using wrong tensors as fp_ref.
                if not has_next_subgraph:
                    session.state.sequential_activations = None

                LifecycleCallbacks.sequential_epoch_end(subgraph_modules)

                if dataset_args.propagate_error or dataset_args.log_sequential_error:
                    # this pass does not trigger modifier hooks; it captures
                    # outputs of compressed modules (for propagate_error) and/or
                    # per-batch signal/noise power for SQNR (for
                    # log_sequential_error)
                    batch_powers: list[tuple[float, float]] = []
                    with HooksMixin.disable_hooks():
                        for batch_idx, inputs in _get_batches(
                            activations, num_batches, subgraph.input_names, prop_desc
                        ):
                            output = subgraph.forward(model, **inputs)
                            if dataset_args.propagate_error and has_next_subgraph:
                                activations.update(batch_idx, output)
                                activations.delete(batch_idx, subgraph.consumed_names)

                            if seq_error_cache is not None and has_next_subgraph:
                                batch_power = process_batch_error(
                                    seq_error_cache,
                                    activations,
                                    batch_idx,
                                    output,
                                    dataset_args.propagate_error,
                                    subgraph.consumed_names,
                                )
                                if batch_power is not None:
                                    batch_powers.append(batch_power)

                    if batch_powers:
                        sqnr = compute_subgraph_sqnr(batch_powers)
                        _logger.log(
                            "METRIC",
                            f"subgraph {subgraph_index + 1}/{num_subgraphs} | "
                            f"sequential error (SQNR dB): {sqnr:.2f}",
                        )
                # Repack weights before offloading the subgraph's tensors.
                if dataset_args.layerwise_compression:
                    compress_subgraph_modules(subgraph_modules)

                if restore:
                    restructure_handler.restore_modules(subgraph_modules)
                subgraph_offload_modules(subgraph_modules, offload_kwargs)
                #######################
                #### END OF ONLOAD ####
                #######################

            # redundant, finish any remaining compression
            LifecycleCallbacks.calibration_end()
