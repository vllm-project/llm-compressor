from __future__ import annotations

import sys
import warnings
from collections import UserDict, defaultdict
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, fields, is_dataclass
from functools import lru_cache
from typing import Any, Generator
from weakref import ref

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from tqdm import tqdm


@dataclass
class IntermediateValue:
    """
    Dataclass which recursively defines offloaded values and which device to onload to

    :param value: either an offloaded Tensor, an primative value, or a recursable value
    :param device: if the value is a Tensor, then the device to onload the tensor to,
        otherwise None
    """

    value: torch.Tensor | "IntermediateValue" | Any
    device: torch.device | None


IntermediateValues = dict[str, IntermediateValue]


@lru_cache(maxsize=None)
def _supports_record_stream(device: torch.device) -> bool:
    # record_stream only exists on devices with stream-ordered allocators
    # (CUDA and similar accelerators); on others such as MPS it raises
    try:
        torch.zeros(1, device=device).record_stream(torch.Stream(device=device))
    except (RuntimeError, NotImplementedError):
        return False
    return True


def _onload_device_types(intermediates: Iterable[IntermediateValue]) -> set[str]:
    """Collect target device types in one scan of a batch collection.

    Repeated root entries are visited once per scan. The memo is intentionally local:
    cache entries and their nested values may be mutated between prefetch passes.
    """
    devices = set()
    stack = list({id(root): root for root in intermediates}.values())
    while stack:
        node = stack.pop()
        if isinstance(node, IntermediateValue):
            if node.device is not None:
                devices.add(node.device)
            # Tensor leaves have no nested IntermediateValues. Avoid another
            # stack entry and container/dataclass checks for every tensor.
            if not isinstance(node.value, torch.Tensor):
                stack.append(node.value)
        elif isinstance(node, (list, tuple)):
            stack.extend(node)
        elif isinstance(node, dict):
            stack.extend(node.values())
        elif is_dataclass(node):
            stack.extend(getattr(node, f.name) for f in fields(node))
    return {device.type for device in devices}


class IntermediatesCache:
    """
    Cache which stores intermediate values (activations) produced by batched, sequential
    execution of models. Values are offloaded to the `offload_device` when stored in
    the cache and onloaded to their original device when fetched from the cache. If
    `offload_device` is None, values will not be offloaded at all.

    Currently supports nested offloading of dataclass instances and tuples

    Construct using `empty` and `from_dataloader` class methods
    """

    batch_intermediates: list[IntermediateValues]
    offload_device: torch.device | None

    # Deduplicate by source identity and destination without dispatching Tensor.__eq__.
    offload_values: dict[
        tuple[int, torch.device | None], tuple[ref[torch.Tensor], torch.Tensor]
    ] = {}

    def __init__(
        self,
        batch_intermediates: list[IntermediateValues] | None = None,
        offload_device: torch.device | None = "cpu",
    ):
        self.batch_intermediates = batch_intermediates or []
        self.offload_device = offload_device
        self._prefetch_stream = None

    @classmethod
    def empty(cls, num_batches: int, offload_device: torch.device):
        """
        Construct an empty cache

        :param num_batches: the expected number of batches to be stored
        :param offload_device: device to offload values to
        """
        batch_intermediates = [{} for _ in range(num_batches)]
        return cls(batch_intermediates, offload_device)

    @classmethod
    def from_dataloader(
        cls,
        dataloader: torch.utils.data.DataLoader,
        model_device: torch.device = torch.device("cpu"),
        offload_device: torch.device | None = torch.device("cpu"),
    ):
        """
        Initialize a cache with data from the provided dataloader

        This method iterates through all batches in the dataloader and offloads
        them to the specified device. For faster cache preparation, consider:
        - Increasing batch_size to reduce the number of iterations
        - Using num_workers > 0 in the DataLoader for parallel loading (e.g. the
          calibration DataLoader from format_calibration_data uses
          dataloader_num_workers; when > 0, pin_memory and prefetch_factor are
          also set where applicable, which speeds both cache build and calibration)
        - Ensuring data preprocessing is done before creating the dataloader

        :param dataloader: dataloader which generates values to be cached
        :param model_device: device which values will be onloaded to when fetched
        :param offload_device: device to offload values to
        """
        batch_intermediates = [
            {
                key: cls._offload_value(value, offload_device, model_device)
                for key, value in batch.items()
            }
            for batch in tqdm(dataloader, desc="Preparing cache")
        ]

        return cls(batch_intermediates, offload_device)

    def fetch(
        self,
        batch_index: int,
        input_names: list[str] | None = None,
    ) -> dict[str, Any]:
        """
        Fetch values belonging to a batch

        :param batch_index: index of batch whose values are being fetched
        :param input_names: list of keys whose values are being fetched
        :return: dictionary mapping keys to onloaded values
        """
        intermediates = self.batch_intermediates[batch_index]

        return {
            key: self._onload_value(subgraph_input)
            for key, subgraph_input in intermediates.items()
            if input_names is None or key in input_names
        }

    def pin_memory(
        self,
        batch_index: int,
        input_names: list[str] | None = None,
    ) -> None:
        """
        Pin CPU tensors in-place for a batch so that subsequent onloads can use
        non-blocking H2D transfers. Only tensors matching the given keys are
        pinned; other entries in the batch are left untouched.

        :param batch_index: index of batch whose values should be pinned
        :param input_names: list of keys whose values should be pinned
        """
        intermediates = self.batch_intermediates[batch_index]

        for key, intermediate in intermediates.items():
            if input_names is None or key in input_names:
                self._pin_intermediate(intermediate)

    @classmethod
    def _pin_intermediate(cls, intermediate: IntermediateValue) -> None:
        """
        Recursively pin memory on CPU tensors within an IntermediateValue

        :param intermediate: intermediate value whose tensors should be pinned
        """
        value = intermediate.value

        match value:
            case torch.Tensor():
                if value.device.type == "cpu" and not value.is_pinned():
                    intermediate.value = value.pin_memory()
            case list() | tuple():
                for v in value:
                    cls._pin_intermediate(v)
            case dict():
                for v in value.values():
                    cls._pin_intermediate(v)
            case _ if is_dataclass(value):
                for field in fields(value):
                    cls._pin_intermediate(getattr(value, field.name))

    def update(self, batch_index: int, values: dict[str, Any]):
        """
        Update/put values belonging to a batch

        :param batch_index: index of batch whose values will be updated
        :param values: dictionary mapping keys to values used for update
        """
        device = self.offload_device
        intermediates = {k: self._offload_value(v, device) for k, v in values.items()}
        self.batch_intermediates[batch_index].update(intermediates)

    def transfer(self, src: "IntermediatesCache", batch_index: int):
        """
        Copy all entries from src into this cache for the given batch,
        sharing the raw IntermediateValue objects without onloading or
        offloading

        :param src: source cache to copy entries from
        :param batch_index: index of batch whose values will be copied
        """
        self.batch_intermediates[batch_index].update(
            src.batch_intermediates[batch_index]
        )

    def delete(self, batch_index: int, consumed_names: list[str] | None = None):
        """
        Delete values from the cache

        :param batch_index: index of batch whose values will be deleted
        :param consumed_names: list of keys whose values will be deleted, defaults to
            removing all keys
        """
        intermediates = self.batch_intermediates[batch_index]

        if consumed_names is None:
            consumed_names = list(intermediates.keys())

        for name in consumed_names:
            del intermediates[name]

    def append(self, values: dict[str, Any]):
        """
        Append new values to the cache. The new values will be assigned the next
        available batch index

        :param values: dictionary mapping keys to values used for update
        """
        batch_index = len(self.batch_intermediates)
        self.batch_intermediates.append({})
        self.update(batch_index, values)

    def size(self) -> dict[torch.device, int]:
        """
        Returns the memory used by cached values, keyed by device, in bytes

        :return: dictionary mapping torch device to number of bytes in cache
        """
        sizes = defaultdict(lambda: 0)
        memo = set()

        def _size_helper(intermediate: IntermediateValue) -> int:
            value = intermediate.value

            match value:
                case torch.Tensor():
                    if value not in memo:
                        sizes[value.device] += value.nbytes
                    memo.add(value)
                case list() | tuple():
                    for v in value:
                        _size_helper(v)
                case dict():
                    for v in value.values():
                        _size_helper(v)
                case _ if is_dataclass(value):
                    for f in fields(value):
                        _size_helper(getattr(value, f.name))
                case _:
                    # this handles primitive values that don't match any other cases
                    sizes[torch.device("cpu")] += sys.getsizeof(value, 0)

        for intermediates in self.batch_intermediates:
            for value in intermediates.values():
                _size_helper(value)

        return dict(sizes)

    def iter(self, input_names: list[str] | None = None) -> Generator[Any, None, None]:
        for batch_index in range(len(self.batch_intermediates)):
            yield self.fetch(batch_index, input_names)

    def iter_prefetch(
        self, input_names: list[str] | None = None
    ) -> Generator[Any, None, None]:
        """
        Iterate over batches with the next batch prefetched in a background thread.
        Overlaps onload from offload_device with consumption of the current batch,
        which can reduce wall-clock time when offloading to CPU.

        When CUDA is available, uses non_blocking transfers (requires pinned CPU
        tensors, set up by _offload_value) and synchronises via CUDA events so the
        main stream waits for each H2D copy before running GPU kernels on the data.

        Yields the same fetched batch dicts as :meth:`iter`; only the timing
        of onloads differs.
        """
        num_batches = len(self.batch_intermediates)
        if num_batches == 0:
            return

        # The prefetch thread submits device ops concurrently with the main
        # thread. Only CPU and CUDA ops are safe to submit that way; backends
        # without thread-safe op submission (MPS) can crash the process, so
        # batches targeting them are fetched synchronously instead.
        onload_types = _onload_device_types(
            intermediate
            for intermediates in self.batch_intermediates
            for intermediate in intermediates.values()
        )
        if not onload_types <= {"cpu", "cuda"}:
            yield from self.iter(input_names)
            return

        # Create a dedicated CUDA stream for H2D transfers so they run on a
        # separate stream from the main thread's compute stream. Without this,
        # both threads default to the null stream (stream 0) which serializes
        # all operations and prevents any overlap.
        if (
            torch.accelerator.is_available()
            and torch.accelerator.current_accelerator().type == "cuda"
        ):
            if self._prefetch_stream is None:
                self._prefetch_stream = torch.Stream()
            h2d_stream = self._prefetch_stream
        else:
            h2d_stream = None

        def _fetch_and_record(batch_index):
            event = None
            if h2d_stream is not None:
                with h2d_stream:
                    data = self.fetch(batch_index, input_names)
                event = torch.Event()
                event.record(h2d_stream)
            else:
                data = self.fetch(batch_index, input_names)
            return data, event

        with ThreadPoolExecutor(max_workers=1) as executor:
            future = None
            for batch_index in range(num_batches):
                if future is not None:
                    current, event = future.result()
                else:
                    current, event = _fetch_and_record(batch_index)
                if batch_index + 1 < num_batches:
                    future = executor.submit(_fetch_and_record, batch_index + 1)
                else:
                    future = None
                # Make the main CUDA stream wait for the background H2D copy
                # before any GPU kernel consumes the prefetched tensors
                if event is not None:
                    compute_stream = torch.accelerator.current_stream()
                    compute_stream.wait_event(event)
                    self._record_stream(current, compute_stream)
                yield current

    def __iter__(self) -> Generator[Any, None, None]:
        yield from self.iter()

    def __len__(self) -> int:
        return len(self.batch_intermediates)

    @classmethod
    def _record_stream(cls, value: Any, stream: torch.Stream) -> None:
        """Keep prefetched tensors alive until their compute-stream work completes."""
        match value:
            case torch.Tensor():
                if value.device == stream.device and _supports_record_stream(
                    stream.device
                ):
                    value.record_stream(stream)
            case list() | tuple():
                for item in value:
                    cls._record_stream(item, stream)
            case dict():
                for item in value.values():
                    cls._record_stream(item, stream)
            case _ if is_dataclass(value):
                for field in fields(value):
                    cls._record_stream(getattr(value, field.name), stream)

    @classmethod
    def _onload_value(cls, intermediate: IntermediateValue) -> Any:
        """
        Onload a value's tensors to the onload device

        :param intermediate: intermediates value representation to onload
        :return: original value with tensors onloaded to the onload device
        """
        value = intermediate.value
        device = intermediate.device

        match value:
            case torch.Tensor():
                # use non_blocking when source is pinned and target is an accelerator
                # so the H2D DMA can overlap with compute on a separate stream
                non_blocking = (
                    device is not None
                    and torch.accelerator.is_available()
                    and torch.device(device).type
                    == torch.accelerator.current_accelerator().type
                )
                return value.to(device=device, non_blocking=non_blocking)
            case list():
                return [cls._onload_value(v) for v in value]
            case tuple():
                return tuple(cls._onload_value(v) for v in value)
            case dict():
                return {k: cls._onload_value(v) for k, v in value.items()}
            case _ if is_dataclass(value):
                return type(value)(
                    **{
                        f.name: cls._onload_value(getattr(value, f.name))
                        for f in fields(value)
                    }
                )
            case _:
                # handles primitive values that should be returned as is.
                # without this, a MatchError would be raised for unhandled types.
                return value

    @classmethod
    def _offload_value(
        cls,
        value: Any,
        offload_device: torch.device | str | None,
        onload_device: torch.device | None = None,
    ) -> IntermediateValue:
        """
        Offload a value's tensors to the offload device

        :param value: value to offload
        :param offload_device: device to offload `torch.Tensor` values to
        :param onload_device: device used when onloading `torch.Tensor` values.
            If None is provided, use the tensor's current device
        :return: Instance of IntermediateValue representing the offloaded value
        """
        kwargs = {"offload_device": offload_device, "onload_device": onload_device}
        match value:
            case torch.Tensor():
                device = offload_device
                if device is not None:
                    if not isinstance(device, torch.device):
                        device = torch.device(device)
                    # An unindexed accelerator target follows the current device.
                    if (
                        device.index is None
                        and device.type not in ("cpu", "meta")
                        and device == torch.accelerator.current_accelerator()
                    ):
                        device = torch.device(
                            device.type, torch.accelerator.current_device_index()
                        )
                key = (id(value), device)
                offload_values = cls.offload_values
                entry = offload_values.get(key)
                # An id can be reused once its original tensor is gone.
                if entry is not None and entry[0]() is value:
                    offloaded = entry[1]
                else:
                    offloaded = value.to(device=device)
                    if offloaded is not value:  # avoid retaining the source tensor

                        def remove(dead_ref: ref[torch.Tensor]) -> None:
                            current = offload_values.get(key)
                            if current is not None and current[0] is dead_ref:
                                del offload_values[key]

                        offload_values[key] = (ref(value, remove), offloaded)

                return IntermediateValue(
                    value=offloaded,
                    device=(onload_device if onload_device else value.device),
                )
            case list():
                return IntermediateValue(
                    value=[cls._offload_value(v, **kwargs) for v in value],
                    device=None,
                )
            case tuple():
                return IntermediateValue(
                    value=tuple(cls._offload_value(v, **kwargs) for v in value),
                    device=None,
                )
            case UserDict():
                # kept by reference: Gemma4 decoder layers share kv states by writing
                # into this dict in place, so later subgraphs must get the same object
                return IntermediateValue(value=value, device=None)
            case dict():
                return IntermediateValue(
                    value={
                        k: cls._offload_value(v, **kwargs) for k, v in value.items()
                    },
                    device=None,
                )
            case _ if is_dataclass(value):
                return IntermediateValue(
                    value=type(value)(
                        **{
                            f.name: cls._offload_value(getattr(value, f.name), **kwargs)
                            for f in fields(value)
                        }
                    ),
                    device=None,
                )
            case _:
                # handles primitive values and provides a warning for unsupported types.
                # without this, values trigger a MatchError exception.
                if not isinstance(
                    value,
                    (int, str, float, bool, torch.dtype, torch.device, type(None)),
                ):
                    warnings.warn(f"Offloading not implemented for type {type(value)}.")
                return IntermediateValue(value=value, device=None)


class OverrideEqMode(TorchDispatchMode):
    """
    When using a torch.Tensor as a key in a dictionary, the equality
    check must return a single value instead of a torch.Tensor
    of bool values.
    Use this override context for such cases, to swap out the torch.eq
    equality check for a check on id
    >>> a = torch.tensor([1,2,3])
    >>> b = torch.tensor([1,2,3])
    >>> a == b
    tensor([True, True, True])
    >>> with OverrideEqMode():
    ...     a == b
    tensor(True)
    """

    def __torch_dispatch__(self, func, _types, args=(), kwargs=None):
        kwargs = kwargs or {}

        # Check if the operation is equality
        if func is torch.ops.aten.eq.Tensor:
            # Override to use torch.equal
            assert len(args) == 2, "Exactly 2 args must be provided"

            # NOTE: Errors out without cast to torch.tensor
            return torch.tensor(id(args[0]) == id(args[1]))

        # For all other operations, just run them normally
        return func(*args, **kwargs)
