from __future__ import annotations

import contextlib
import warnings
from typing import TYPE_CHECKING, Iterator

import torch
from compressed_tensors.offload.store import TensorStore
from loguru import logger
from torch.utils.data.dataloader import DataLoader
from tqdm import tqdm

from llmcompressor.core import LifecycleCallbacks, active_session
from llmcompressor.modifiers.quantization.calibration import register_qparam_homes
from llmcompressor.modifiers.utils.hooks import HooksMixin
from llmcompressor.pipelines.cache import IntermediatesCache
from llmcompressor.pipelines.registry import CalibrationPipeline
from llmcompressor.pipelines.sequential.error_logging import (
    compute_subgraph_sqnr,
    process_batch_error,
)
from llmcompressor.pipelines.sequential.helpers import (
    compress_subgraph_modules,
    find_modules_outside_graph,
    handle_sequential_oom,
    partition_subgraphs,
    trace_graph,
    validate_subgraphs,
)
from llmcompressor.utils.dev import get_main_device
from llmcompressor.utils.helpers import DisableQuantization, calibration_forward_context
from llmcompressor.utils.pytorch.module import infer_sequential_targets

if TYPE_CHECKING:
    from llmcompressor.args.dataset_arguments import DatasetArguments

__all__ = ["SequentialPipeline"]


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
        model: torch.nn.Module,
        dataloader: DataLoader,
        dataset_args: "DatasetArguments",
        store: TensorStore,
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
        :param store: tensor store holding the homes of the model's tensors
        :param restore: restore temporary conversions when each subgraph is offloaded
        """
        _logger = logger.patch(lambda r: r.update(function="SequentialPipeline"))

        session = active_session()

        # prepare model for sequential onloading
        onload_device = get_main_device()
        offload_device = torch.device(dataset_args.sequential_offload_device)

        modifiers = session.lifecycle.recipe.modifiers

        # prepare to trace subgraphs
        sequential_targets = infer_sequential_targets(
            model, dataset_args.sequential_targets
        )
        ignore = dataset_args.tracing_ignore

        # trace subgraphs
        sample_input = next(iter(dataloader))
        graph, targets = trace_graph(model, sample_input, sequential_targets, ignore)
        persistent_modules = find_modules_outside_graph(model, graph)
        if any(name != "" for name in persistent_modules):
            warnings.warn(
                "Found persistent modules outside of subgraphs. "
                "This feature will be deprecated in a future release.",
                FutureWarning,
                stacklevel=2,
            )

        # qparams were created on meta during modifier initialization
        register_qparam_homes(model, store)

        # Layerwise meta tracing leaves at least the root outside subgraphs; keep
        # its direct state and other persistent modules onloaded across calibration.
        # Onload before partitioning so the auto planner accounts for this memory.
        persistent_scope = contextlib.ExitStack()
        persistent_scope.enter_context(
            store.onload(persistent_modules.values(), onload_device, finalize=restore)
        )

        LifecycleCallbacks.calibration_start()

        # partitioned once modifiers have started, so that "auto" can estimate the
        # memory they need
        subgraphs = partition_subgraphs(
            model,
            graph,
            targets,
            dataset_args.sequential_targets_per_subgraph,
            dataloader,
            modifiers,
            dataset_args,
        )
        validate_subgraphs(model, subgraphs, store)
        num_subgraphs = len(subgraphs)

        with contextlib.ExitStack() as stack:
            # exits last: persistent modules are offloaded after calibration ends
            stack.enter_context(persistent_scope)
            stack.enter_context(calibration_forward_context(model))
            stack.enter_context(DisableQuantization(model))
            # prepare intermediates cache
            session.state.sequential_activations = IntermediatesCache.from_dataloader(
                dataloader, onload_device, offload_device
            )
            activations = session.state.sequential_activations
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

            pin_memory = getattr(dataset_args, "stage_weights_in_pinned_memory", False)
            store.prefetch(subgraphs[0].submodules(model), pin_memory=pin_memory)

            for subgraph_index, subgraph in enumerate(subgraphs):
                subgraph_modules = subgraph.submodule_dict(model)

                # prepare tqdm description texts
                calib_desc = f"({subgraph_index + 1}/{num_subgraphs}): Calibrating"
                prop_desc = f"({subgraph_index + 1}/{num_subgraphs}): Propagating"

                # whether a downstream subgraph still needs this subgraph's outputs
                has_next_subgraph = subgraph_index < num_subgraphs - 1
                num_batches = len(dataloader)

                #######################
                ### START OF ONLOAD ###
                #######################
                # Onload resolves each tensor's home: stored tensors are read,
                # restructured tensors are derived, new qparams are initialized.
                # On exit, temporary restructures are restored (if `restore`) and
                # every tensor is written back to its home.
                with store.onload(
                    subgraph_modules.values(), onload_device, finalize=restore
                ):
                    # overlap staging the next subgraph with calibrating this one
                    if has_next_subgraph:
                        store.prefetch(
                            subgraphs[subgraph_index + 1].submodules(model),
                            pin_memory=pin_memory,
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
                            if (
                                not dataset_args.log_sequential_error
                                and has_next_subgraph
                            ):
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

                    if (
                        dataset_args.propagate_error
                        or dataset_args.log_sequential_error
                    ):
                        # this pass does not trigger modifier hooks; it captures
                        # outputs of compressed modules (for propagate_error) and/or
                        # per-batch signal/noise power for SQNR (for
                        # log_sequential_error)
                        batch_powers: list[tuple[float, float]] = []
                        with HooksMixin.disable_hooks():
                            for batch_idx, inputs in _get_batches(
                                activations,
                                num_batches,
                                subgraph.input_names,
                                prop_desc,
                            ):
                                output = subgraph.forward(model, **inputs)
                                if dataset_args.propagate_error and has_next_subgraph:
                                    activations.update(batch_idx, output)
                                    activations.delete(
                                        batch_idx, subgraph.consumed_names
                                    )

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
                #######################
                #### END OF ONLOAD ####
                #######################

            # Finish calibration before packing modules outside the traced subgraphs.
            LifecycleCallbacks.calibration_end()
            if dataset_args.layerwise_compression:
                compress_subgraph_modules(persistent_modules)
