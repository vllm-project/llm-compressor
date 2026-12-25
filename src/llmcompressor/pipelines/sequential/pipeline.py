from __future__ import annotations

import contextlib
import warnings
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Iterator

import torch
from loguru import logger
from torch.utils.data.dataloader import DataLoader
from tqdm import tqdm

from llmcompressor.core import LifecycleCallbacks, active_session
from llmcompressor.datasets.utils import (
    DataCollatorWithFlattening,
    HFDataCollatorWithFlattening,
    check_flattening_support,
)
from llmcompressor.modeling.restructures import RestructureHandler
from llmcompressor.modifiers.utils.hooks import HooksMixin
from llmcompressor.observers.helpers import (
    calibration_batch,
    sample_lengths_from_position_ids,
)
from llmcompressor.pipelines.cache import IntermediatesCache
from llmcompressor.pipelines.registry import CalibrationPipeline
from llmcompressor.pipelines.sequential.async_writer import AsyncWriter
from llmcompressor.pipelines.sequential.error_logging import (
    compute_subgraph_sqnr,
    process_batch_error,
)
from llmcompressor.pipelines.sequential.helpers import (
    compress_subgraph_modules,
    find_modules_outside_graph,
    handle_sequential_oom,
    partition_subgraphs,
    resize_batches,
    trace_graph,
    validate_subgraphs,
)
from llmcompressor.pipelines.sequential.offload import (
    _retained_modules,
    _submit_subgraph_staging,
    _without_modules,
    onload_and_restructure_modules,
    subgraph_offload_modules,
    subgraph_stage_modules,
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

        modifiers = session.lifecycle.recipe.modifiers

        # callers may pass any iterable of batches, without a collate function
        collator = getattr(dataloader, "collate_fn", None)
        packing = isinstance(collator, DataCollatorWithFlattening)
        if isinstance(collator, HFDataCollatorWithFlattening) and not packing:
            raise ValueError(
                'Use data_collator="flatten" for calibration with packed samples'
            )
        if packing:
            check_flattening_support(model)
            # AutoRound batches its captured inputs along the batch dimension and pads
            # position ids, which would merge the samples of packed rows
            if any(type(m).__name__ == "AutoRoundModifier" for m in modifiers):
                raise ValueError(
                    'data_collator="flatten" is not supported with AutoRoundModifier'
                )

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

        # Layerwise meta tracing leaves at least the root outside subgraphs; keep
        # its direct state and other persistent modules onloaded across calibration.
        # A whole-model subgraph already owns the root; empty mappings are a no-op.
        # Onload before partitioning so the auto planner accounts for this memory.
        persistent_offload_kwargs = onload_and_restructure_modules(
            persistent_modules, restructure_handler, onload_device
        )

        LifecycleCallbacks.calibration_start()

        # batches are sized once modifiers have started, so that their memory can be
        # estimated, and before anything below reads the dataloader by batch
        if getattr(dataset_args, "batch_size", 1) == "auto":
            dataloader = resize_batches(
                model, graph, targets, dataloader, modifiers, dataset_args
            )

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
        validate_subgraphs(model, subgraphs, restructure_handler)
        num_subgraphs = len(subgraphs)

        with contextlib.ExitStack() as stack:
            async_writer = stack.enter_context(AsyncWriter())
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

            # lengths of the samples packed into each batch, so that observers which
            # update per sample can split packed rows (see `calibration_batch`)
            batch_sizes = [None] * len(dataloader)
            for batch_idx, batch in enumerate(
                getattr(activations, "batch_intermediates", ())
            ):
                ids = batch.get("input_ids")
                text_only = batch.keys() <= {
                    "input_ids",
                    "attention_mask",
                    "position_ids",
                    "labels",
                    "loss_mask",
                    "token_type_ids",
                }
                if (
                    text_only
                    and ids is not None
                    and isinstance(ids.value, torch.Tensor)
                    and ids.value.ndim == 2
                ):
                    batch_sizes[batch_idx] = ids.value.size(0)
            sample_lengths = [None] * len(dataloader)
            if packing:
                sample_lengths = [
                    sample_lengths_from_position_ids(
                        activations.fetch(batch_idx, ["position_ids"]).get(
                            "position_ids"
                        )
                    )
                    for batch_idx in range(len(dataloader))
                ]

            stage_weights_in_pinned_memory = getattr(
                dataset_args, "stage_weights_in_pinned_memory", False
            )

            # A single worker preserves staging order and bounds staged memory.
            stage_executor = stack.enter_context(ThreadPoolExecutor(max_workers=1))

            # Modules shared by a later subgraph are kept onloaded instead of
            # being re-offloaded. The next subgraph then never reads a file the
            # writer has not written yet, and never stages a live module out
            # from under calibration.
            subgraph_modules_cache = [
                subgraph.submodule_dict(model) for subgraph in subgraphs
            ]
            retained_shared = _retained_modules(subgraph_modules_cache)

            # Prefetch first subgraph modules
            next_subgraph_modules = subgraph_modules_cache[0]
            prefetched_staging = _submit_subgraph_staging(
                stage_executor,
                next_subgraph_modules,
                {},
                restructure_handler,
                stage_weights_in_pinned_memory,
            )

            for subgraph_index, subgraph in enumerate(subgraphs):
                subgraph_modules = subgraph_modules_cache[subgraph_index]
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
                    next_subgraph_modules = subgraph_modules_cache[subgraph_index + 1]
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
                    with calibration_batch(
                        batch_sizes[batch_idx], sample_lengths[batch_idx]
                    ):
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
                # Keep modules reused by later subgraphs onloaded; offloading
                # them would strand a later subgraph behind the writer.
                subgraph_offload_modules(
                    _without_modules(subgraph_modules, retained_shared[subgraph_index]),
                    offload_kwargs,
                    async_writer=async_writer,
                )
                #######################
                #### END OF ONLOAD ####
                #######################

            # Callbacks may read subgraph caches, while persistent modules are still
            # onloaded and must be compressed after calibration finishes.
            async_writer.flush()
            LifecycleCallbacks.calibration_end()
            if dataset_args.layerwise_compression:
                compress_subgraph_modules(persistent_modules)

            # Restore temporary conversions that weren't part of a traced subgraph,
            # such as persistent modules.
            if restore:
                restructure_handler.restore_modules(persistent_modules)
            subgraph_offload_modules(
                persistent_modules,
                persistent_offload_kwargs,
                async_writer=async_writer,
            )
            # Finish persistent-module writes before later pipelines read caches.
            async_writer.close()
